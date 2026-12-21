import errno
import gc
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import warnings
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

from datasets import (
    Dataset,
    Features,
    Sequence,
    Value,
    concatenate_datasets,
    load_from_disk,
)
from swift.arguments import SftArguments
from swift.pipelines.train.sft import SwiftSft
from swift.trainers import TrainerFactory
from transformers import AutoTokenizer

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.prompts import PROMPT_VERSION
from src.dataloader.utils.funcs_load_data import make_speaker_sample
from src.dataloader.windows import dialogue_windows
from src.train.concatenation_trainer import (
    ConcatenationSettings,
    DialogueReference,
    conversation_plan_digest,
    encoded_conversation_groups,
    plan_conversations,
)


@dataclass
class DuplexArguments(SftArguments):
    duplex_loss_weights: list[float] = field(default_factory=lambda: [1.0] * 4)
    duplex_generation_samples: int = 4
    duplex_generation_max_new_tokens: int = 64


class DuplexSft(SwiftSft):
    args_class = DuplexArguments

    def __init__(self, args: list[str] | DuplexArguments | None = None) -> None:
        TrainerFactory.TRAINER_MAPPING = {
            **TrainerFactory.TRAINER_MAPPING,
            "causal_lm": "src.train.objective.DuplexTrainer",
        }
        super().__init__(args)

    def _get_trainer_kwargs(self) -> dict[str, list[float] | int]:
        return {
            "loss_weights": self.args.duplex_loss_weights,
            "generation_samples": self.args.duplex_generation_samples,
            "generation_max_new_tokens": self.args.duplex_generation_max_new_tokens,
        }

    def _post_process_datasets(
        self, datasets: list[Dataset | None]
    ) -> list[Dataset | None]:
        if self.args.dataset or self.args.val_dataset or self.args.packing:
            raise ValueError(
                "Duplex training requires encoded cached datasets with packing disabled."
            )
        return datasets


def encoded_samples(
    paths: list[str],
    validation_ids: tuple[str, ...],
    split: str,
    model_path: str,
    max_tokens: int,
    overlap_tokens: int,
    source_ids: dict[str, int] | None = None,
) -> Iterator[dict[str, list[int] | int]]:
    validation = set(validation_ids)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    serializer = InterLLMDataset([], tokenizer=tokenizer, max_tokens=max_tokens)
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if not record["ready"] or (
                    (record["id"] in validation) != (split == "validation")
                ):
                    continue
                for person in record["people"]:
                    if not person["trained"]:
                        continue
                    sample = make_speaker_sample(
                        record, person, record.get("audio_path", [])
                    )
                    for window in dialogue_windows(
                        serializer, sample["prompt"], sample["chunks"], overlap_tokens
                    ):
                        if source_ids is not None:
                            window["source_id"] = source_ids[str(Path(path).resolve())]
                        yield window


def prepare_training_data(
    source: Path,
    output: Path,
    model: Path,
    max_tokens: int = 2048,
    seed: int = 1205,
    overlap_tokens: int = 512,
    workers: int = 8,
    concatenation: ConcatenationSettings | None = None,
    balance_sources: bool = False,
) -> None:
    paths = sorted(source.glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No standard JSONL files found in {source}")
    if (
        balance_sources
        and concatenation is not None
        and not concatenation.within_source
    ):
        raise ValueError(
            "Balanced JSONL sampling requires within-source concatenation."
        )
    source_ids = {str(path.resolve()): index for index, path in enumerate(paths)}
    group_sources: dict[str, str] = {}
    references: list[DialogueReference] = []
    dialogue_groups: dict[str, list[str]] = {}
    seen: set[str] = set()
    input_digest = hashlib.sha256()
    for path in paths:
        input_digest.update(path.name.encode())
        with path.open("rb") as stream:
            offset = 0
            for line in stream:
                record_offset = offset
                offset += len(line)
                input_digest.update(line)
                record = json.loads(line)
                dialogue_id = record["id"]
                if dialogue_id in seen:
                    raise ValueError(f"Duplicate dialogue ID {dialogue_id}")
                seen.add(dialogue_id)
                if record["ready"] and any(
                    person["trained"] for person in record["people"]
                ):
                    group_id = record.get("split_group_id", dialogue_id)
                    if not isinstance(group_id, str) or not group_id.strip():
                        raise ValueError("split_group_id must be a nonempty string")
                    if (
                        balance_sources
                        and group_id in group_sources
                        and group_sources[group_id] != str(path.resolve())
                    ):
                        raise ValueError(
                            "A dialogue split group spans multiple source JSONL files."
                        )
                    group_sources[group_id] = str(path.resolve())
                    dialogue_groups.setdefault(group_id, []).append(dialogue_id)
                    if concatenation is not None:
                        category = record["class"].strip().casefold()
                        signature = json.dumps(
                            [
                                (
                                    person["people_id"],
                                    person["trained"],
                                    person["prompt"],
                                )
                                for person in record["people"]
                            ],
                            ensure_ascii=False,
                        )
                        references.append(
                            DialogueReference(
                                dialogue_id,
                                group_id,
                                str(path.resolve()),
                                record_offset,
                                category,
                                signature,
                            )
                        )
    if len(dialogue_groups) < 2:
        raise ValueError(
            "At least two eligible dialogue groups are required for train/validation splitting."
        )
    if workers < 1:
        raise ValueError("workers must be at least 1")
    shuffled = sorted(dialogue_groups)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, math.ceil(len(shuffled) * 0.02))
    if balance_sources:
        validation_groups = set()
        for source_path in source_ids:
            source_groups = sorted(
                group
                for group, source_file in group_sources.items()
                if source_file == source_path
            )
            if len(source_groups) < 2:
                raise ValueError(
                    "Each balanced source needs two eligible dialogue groups."
                )
            random.Random(f"{seed}/{Path(source_path).name}").shuffle(source_groups)
            validation_groups.update(
                source_groups[: max(1, math.ceil(len(source_groups) * 0.02))]
            )
        shuffled = sorted(validation_groups) + sorted(
            set(dialogue_groups) - validation_groups
        )
        validation_count = len(validation_groups)
    validation_ids = sorted(
        dialogue_id
        for group_id in shuffled[:validation_count]
        for dialogue_id in dialogue_groups[group_id]
    )
    manifest = {
        "input_sha256": input_digest.hexdigest(),
        "seed": seed,
        "validation_fraction": 0.02,
        "train_ids": sorted(
            dialogue_id
            for group_id in shuffled[validation_count:]
            for dialogue_id in dialogue_groups[group_id]
        ),
        "validation_ids": validation_ids,
        "max_tokens": max_tokens,
        "model": str(model.resolve()),
        "serialization_version": f"3-{PROMPT_VERSION}-windows-overlap-{overlap_tokens}",
    }
    if balance_sources:
        manifest["source_files"] = [path.name for path in paths]
        manifest["sampling_version"] = "balanced-jsonl-windows-v1"
        manifest["split_version"] = "per-source-dialogue-groups-v1"
    if any(len(members) > 1 for members in dialogue_groups.values()):
        manifest.update(
            split_group_field="split_group_id",
            train_group_count=len(shuffled) - validation_count,
            validation_group_count=validation_count,
        )
    plan = {}
    if concatenation is not None:
        validation_set = set(validation_ids)
        plan = {
            "train": plan_conversations(
                [
                    reference
                    for reference in references
                    if reference.dialogue_id not in validation_set
                ],
                seed,
                concatenation,
            ),
            "validation_recovery": plan_conversations(
                [
                    reference
                    for reference in references
                    if reference.dialogue_id in validation_set
                    and reference.category != "roleplay"
                ],
                seed + 1,
                concatenation,
            ),
        }
        concatenation_values = asdict(concatenation)
        if not concatenation.within_source:
            concatenation_values.pop("within_source")
        manifest["concatenation"] = {
            **concatenation_values,
            "group_ratio": [1, 1, 1],
            "plan_sha256": conversation_plan_digest(plan),
        }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "split_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_bytes()) != manifest:
            raise ValueError(
                "Existing split manifest differs. Use a new output directory for changed inputs."
            )
        if _encoded_cache_is_complete(output):
            print(f"Reusing completed encoded cache: {output}", flush=True)
            return
    else:
        with tempfile.NamedTemporaryFile(
            dir=output, mode="w", encoding="utf-8", delete=False
        ) as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
        os.replace(stream.name, manifest_path)
    plan_path = output / "concatenation_plan.json"
    if concatenation is not None:
        temporary_plan = plan_path.with_suffix(".json.tmp")
        temporary_plan.write_text(
            json.dumps(plan, ensure_ascii=False), encoding="utf-8"
        )
        temporary_plan.replace(plan_path)
    features = Features(
        {
            "input_ids": Sequence(Value("int64")),
            "labels": Sequence(Value("int64")),
            "lengths": Value("int64"),
        }
    )
    if balance_sources:
        features["source_id"] = Value("int64")
    shard_root = output / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    worker_count = min(workers, len(paths))
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(
                encode_source_shards,
                str(path.resolve()),
                tuple(validation_ids),
                str(shard_root),
                str(model.resolve()),
                max_tokens,
                overlap_tokens,
                features,
                str(plan_path) if concatenation is not None else None,
                shard_index,
                len(paths),
                source_ids if balance_sources else None,
            ): path
            for shard_index, path in enumerate(paths)
        }
        for future in as_completed(futures):
            source_path = futures[future]
            train_count, validation_count = future.result()
            print(
                f"Saved shards for {source_path.name}: "
                f"train={train_count}, validation={validation_count}",
                flush=True,
            )

    splits = ["train", "validation"]
    if concatenation is not None and plan["validation_recovery"]:
        splits.append("validation_recovery")
    for split in splits:
        merge_encoded_shards(output, split, features)
    if concatenation is not None:
        statistics: dict[str, dict[str, int]] = {}
        for split in ("train", "validation_recovery"):
            totals: dict[str, int] = {}
            for report in sorted(
                (output / "concatenation_reports" / split).glob("*.json")
            ):
                for name, value in json.loads(report.read_text()).items():
                    totals[name] = totals.get(name, 0) + value
            statistics[split] = totals
        temporary_report = output / "concatenation_report.json.tmp"
        temporary_report.write_text(json.dumps(statistics, indent=2) + "\n")
        temporary_report.replace(output / "concatenation_report.json")


def _encoded_cache_is_complete(output: Path) -> bool:
    required_files = (
        output / "train" / "dataset_info.json",
        output / "train" / "_COMPLETE.json",
        output / "validation" / "dataset_info.json",
        output / "validation" / "_COMPLETE.json",
    )
    if not all(path.is_file() for path in required_files):
        return False
    manifest_path = output / "split_manifest.json"
    if manifest_path.is_file() and "concatenation" in json.loads(
        manifest_path.read_text()
    ):
        plan_path = output / "concatenation_plan.json"
        if (
            not plan_path.is_file()
            or not (output / "concatenation_report.json").is_file()
        ):
            return False
        plan = json.loads(plan_path.read_text())
        manifest = json.loads(manifest_path.read_text())
        if conversation_plan_digest(plan) != manifest["concatenation"]["plan_sha256"]:
            raise ValueError(
                "Cached concatenation plan digest differs from its manifest."
            )
        if (
            plan["validation_recovery"]
            and not (output / "validation_recovery" / "_COMPLETE.json").is_file()
        ):
            return False
    try:
        train_count = json.loads(
            (output / "train" / "_COMPLETE.json").read_text(encoding="utf-8")
        )["count"]
        validation_count = json.loads(
            (output / "validation" / "_COMPLETE.json").read_text(encoding="utf-8")
        )["count"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return False
    return (
        isinstance(train_count, int)
        and train_count > 0
        and isinstance(validation_count, int)
        and validation_count > 0
    )


def encode_source_shards(
    source_path: str,
    validation_ids: tuple[str, ...],
    shard_root: str,
    model_path: str,
    max_tokens: int,
    overlap_tokens: int,
    features: Features,
    concatenation_plan: str | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    source_ids: dict[str, int] | None = None,
) -> tuple[int, int]:
    source = Path(source_path)
    counts: dict[str, int] = {}
    splits = ["train", "validation"]
    if concatenation_plan is not None:
        splits.append("validation_recovery")
    for split in splits:
        shard = Path(shard_root) / split / source.stem
        complete = shard / "_COMPLETE.json"
        if complete.exists():
            counts[split] = int(
                json.loads(complete.read_text(encoding="utf-8"))["count"]
            )
            continue
        shard.parent.mkdir(parents=True, exist_ok=True)
        cache_dir = Path(
            tempfile.mkdtemp(
                dir=shard.parent, prefix=f".arrow_cache_{source.stem}_{split}_"
            )
        )
        if concatenation_plan is not None and split != "validation":
            generator = encoded_conversation_groups
            generator_arguments = {
                "plan_path": concatenation_plan,
                "split": split,
                "shard_index": shard_index,
                "shard_count": shard_count,
                "model_path": model_path,
                "max_tokens": max_tokens,
                "overlap_tokens": overlap_tokens,
                "report_path": str(
                    Path(shard_root).parent
                    / "concatenation_reports"
                    / split
                    / f"{source.stem}.json"
                ),
            }
        else:
            generator = encoded_samples
            generator_arguments = {
                "paths": [str(source)],
                "validation_ids": validation_ids,
                "split": split,
                "model_path": model_path,
                "max_tokens": max_tokens,
                "overlap_tokens": overlap_tokens,
            }
        if source_ids is not None:
            generator_arguments["source_ids"] = source_ids
        first_window = next(generator(**generator_arguments), None)
        if first_window is None:
            dataset = Dataset.from_dict(
                {name: [] for name in features}, features=features
            )
        else:
            dataset = Dataset.from_generator(
                generator,
                features=features,
                gen_kwargs=generator_arguments,
                cache_dir=str(cache_dir),
            )
        count = len(dataset)
        staging = Path(tempfile.mkdtemp(dir=shard.parent, prefix=f".{source.stem}-"))
        dataset.save_to_disk(str(staging), num_shards=1 if count == 0 else None)
        (staging / "_COMPLETE.json").write_text(
            json.dumps({"count": count}, indent=2), encoding="utf-8"
        )
        if shard.exists():
            shutil.rmtree(shard)
        os.replace(staging, shard)
        # Release Arrow memory maps before deleting their backing cache files.
        del dataset
        gc.collect()
        try:
            shutil.rmtree(cache_dir)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EBUSY):
                raise
            warnings.warn(
                f"Saved {shard}, but temporary cache cleanup failed: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
        counts[split] = count
    return counts["train"], counts["validation"]


def merge_encoded_shards(output: Path, split: str, features: Features) -> None:
    destination = output / split
    complete = destination / "_COMPLETE.json"
    if complete.exists():
        count = json.loads(complete.read_text(encoding="utf-8"))["count"]
        print(f"Reusing {destination} ({count} windows)", flush=True)
        return
    if destination.exists():
        if not (destination / "dataset_info.json").exists():
            shutil.rmtree(destination)
            return merge_encoded_shards(output, split, features)
        legacy_dataset = load_from_disk(str(destination))
        count = len(legacy_dataset)
        complete.write_text(json.dumps({"count": count}, indent=2), encoding="utf-8")
        print(f"Reusing {destination} ({count} windows)", flush=True)
        return
    shard_paths = sorted(
        path
        for path in (output / "shards" / split).iterdir()
        if path.is_dir() and (path / "_COMPLETE.json").exists()
    )
    if not shard_paths:
        raise ValueError(
            f"No completed {split} shards found in {output / 'shards' / split}"
        )
    datasets = [load_from_disk(str(path)) for path in shard_paths]
    dataset = concatenate_datasets(datasets) if len(datasets) > 1 else datasets[0]
    if dataset.features != features:
        raise ValueError(f"Unexpected features in {split} shards")
    if len(dataset) == 0:
        raise ValueError(f"No encoded {split} windows found in completed shards")
    staging = Path(tempfile.mkdtemp(dir=output, prefix=f".{split}-"))
    dataset.save_to_disk(str(staging))
    (staging / "_COMPLETE.json").write_text(
        json.dumps({"count": len(dataset)}, indent=2), encoding="utf-8"
    )
    os.replace(staging, destination)
    print(f"Saved {len(dataset)} {split} windows to {destination}", flush=True)
