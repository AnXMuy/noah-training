import argparse
import hashlib
import math
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import orjson
from transformers import AutoTokenizer

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.prompts import PROMPT_VERSION
from src.dataloader.utils.funcs_load_data import make_speaker_sample
from src.dataloader.windows import dialogue_windows

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[
    str, JsonValue
]
type Record = dict[str, JsonValue]


@dataclass(frozen=True)
class SamplingPlan:
    source: str
    source_sha256: str
    category: str
    subcategory: str
    available: int
    selected: int
    seed: int
    output: str


def proportional_quotas(counts: dict[str, int], target: int) -> dict[str, int]:
    if (
        not counts
        or min(counts.values()) < 0
        or not 0 <= target <= sum(counts.values())
    ):
        raise ValueError("Invalid sampling counts or target")
    total = sum(counts.values())
    if total == 0:
        return dict.fromkeys(counts, 0)
    quotas = {name: count * target // total for name, count in counts.items()}
    remainder_order = sorted(
        counts, key=lambda name: (-(counts[name] * target % total), name)
    )
    for name in remainder_order[: target - sum(quotas.values())]:
        quotas[name] += 1
    return quotas


def validate_record(record: Record) -> None:
    if not isinstance(record["id"], str) or not record["id"]:
        raise ValueError("Missing stable dialogue ID")
    if record["ready"] is not True or record["ready_reasons"] != []:
        raise ValueError("Record is not ready")
    if record["quality"] not in (
        "normal",
        "short_no_exchange",
        "unintelligible",
        "degenerate",
    ):
        raise ValueError("Invalid quality")
    people = record["people"]
    if not people or len(people) != record["num_person"]:
        raise ValueError("Speaker count mismatch")
    tracks = {f"person_{index}" for index in range(len(people))}
    trained = []
    for index, person in enumerate(people):
        if type(person["people_id"]) is not int or person["people_id"] != index:
            raise ValueError("Speaker IDs must be contiguous integers")
        if type(person["trained"]) is not bool or type(person["proactive"]) is not bool:
            raise ValueError("Invalid speaker flags")
        if not isinstance(person["description"], str) or not isinstance(
            person["prompt"], str
        ):
            raise ValueError("Invalid speaker descriptions")
        if person["trained"]:
            trained.append(f"person_{index}")
    if not trained:
        raise ValueError("No trained speaker")
    previous_end = -1.0
    previous_id = -1
    spoken = dict.fromkeys(trained, False)
    chunks = record["chunkwised_content"]
    if not chunks:
        raise ValueError("Empty conversation")
    for chunk in chunks:
        begin = chunk["time"]["time_begin"]
        end = chunk["time"]["time_end"]
        if not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in (begin, end)
        ):
            raise ValueError("Non-finite chunk time")
        if begin < -1e-6 or begin < previous_end - 1e-5 or end <= begin:
            raise ValueError("Invalid chunk timeline")
        if type(chunk["chunk_id"]) is not int or chunk["chunk_id"] <= previous_id:
            raise ValueError("Invalid chunk order")
        if set(chunk["content"]) != tracks or not all(
            isinstance(text, str) for text in chunk["content"].values()
        ):
            raise ValueError("Invalid speaker tracks")
        for name in trained:
            spoken[name] |= bool(chunk["content"][name].strip())
        previous_end = end
        previous_id = chunk["chunk_id"]
    if not all(spoken.values()):
        raise ValueError("Trained speaker has no speech")
    for turn in record["complete_content"]:
        if (
            type(turn["people_id"]) is not int
            or not 0 <= turn["people_id"] < len(people)
            or not isinstance(turn["text"], str)
        ):
            raise ValueError("Invalid full transcript")
    if not isinstance(record["audio_path"], list) or not all(
        isinstance(path, str) for path in record["audio_path"]
    ):
        raise ValueError("Invalid audio metadata")
    for name in ("data_path", "class", "sub_class", "language"):
        if not isinstance(record[name], str) or not record[name]:
            raise ValueError(f"Invalid {name}")
    if (
        type(record["time_len"]) not in (int, float)
        or not math.isfinite(record["time_len"])
        or record["time_len"] < 0
    ):
        raise ValueError("Invalid duration")
    if not isinstance(record["key_word"], list) or not all(
        isinstance(word, str) for word in record["key_word"]
    ):
        raise ValueError("Invalid keywords")


def extract_subcategory(plan: SamplingPlan) -> Record:
    source = Path(plan.source)
    output = Path(plan.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sample_path = (
        output.parents[1] / "samples" / plan.category / f"{plan.subcategory}.jsonl"
    )
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path = (
        output.parents[1] / "provenance" / f"{plan.category}__{plan.subcategory}.jsonl"
    )
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    generator = random.Random(f"{plan.seed}/{plan.category}/{plan.subcategory}")
    selected_indices = set(generator.sample(range(plan.available), plan.selected))
    preview_indices = set(
        generator.sample(sorted(selected_indices), min(5, plan.selected))
    )
    source_digest = hashlib.sha256()
    output_digest = hashlib.sha256()
    counts = Counter()
    with (
        source.open("rb") as stream,
        output.open("xb") as destination,
        sample_path.open("xb") as previews,
        provenance_path.open("xb") as provenance,
    ):
        for index, line in enumerate(stream):
            source_digest.update(line)
            counts["source_lines"] += 1
            if index not in selected_indices:
                continue
            record = orjson.loads(line)
            validate_record(record)
            record["balance_provenance"] = {
                "source_file": str(source),
                "source_line": index + 1,
                "source_record_sha256": hashlib.sha256(line).hexdigest(),
                "source_class": record["class"],
                "source_sub_class": record["sub_class"],
                "source_annotation_version": record["annotation_version"],
                "conversion_version": "balanced_standard_v1",
            }
            record["class"] = plan.category
            record["sub_class"] = plan.subcategory
            if not isinstance(record["annotation_version"], int):
                record["annotation_version"] = 1
                counts["normalized_annotation_version"] += 1
            for person in record["people"]:
                person_chunks = [
                    chunk["content"][f"person_{person['people_id']}"]
                    for chunk in record["chunkwised_content"]
                ]
                if "words" not in person:
                    person["words"] = len(
                        re.findall(r"[\u3400-\u9fff]|[^\W_]+", "".join(person_chunks))
                    )
                    person["words_count_method"] = (
                        "unicode_lexical_units_without_timestamps_v1"
                    )
                    counts["derived_word_counts"] += 1
                if "chunk_participation_pct" not in person:
                    person["chunk_participation_pct"] = (
                        100
                        * sum(bool(text) for text in person_chunks)
                        / len(person_chunks)
                    )
                    counts["derived_participation"] += 1
            encoded = orjson.dumps(record) + b"\n"
            destination.write(encoded)
            output_digest.update(encoded)
            provenance.write(
                orjson.dumps({"id": record["id"], **record["balance_provenance"]})
                + b"\n"
            )
            if index in preview_indices:
                previews.write(encoded)
                counts["previews"] += 1
            counts["selected"] += 1
            counts[f"language_{record['language']}"] += 1
    if (
        counts["source_lines"] != plan.available
        or source_digest.hexdigest() != plan.source_sha256
    ):
        raise ValueError(f"Source changed during extraction: {source}")
    if counts["selected"] != plan.selected:
        raise ValueError(f"Sampling quota mismatch: {source}")
    return {
        "category": plan.category,
        "subcategory": plan.subcategory,
        "source": plan.source,
        "available": plan.available,
        "quota": plan.selected,
        "output": str(output),
        "sha256": output_digest.hexdigest(),
        **counts,
    }


def verify_training_file(arguments: tuple[str, str]) -> Record:
    filename, model = arguments
    tokenizer = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=True
    )
    serializer = InterLLMDataset([], tokenizer=tokenizer, max_tokens=2048)
    reserved = set(tokenizer.all_special_tokens)
    reserved.update(
        tokenizer.convert_ids_to_tokens(list(serializer.special_tokens.values()))
    )
    pattern = re.compile(
        "|".join(re.escape(token) for token in sorted(reserved) if token)
    )
    counts = Counter()
    seen = set()
    digest = hashlib.sha256()
    with Path(filename).open("rb") as stream:
        for line in stream:
            digest.update(line)
            record = orjson.loads(line)
            validate_record(record)
            if record["id"] in seen:
                raise ValueError(f"Duplicate dialogue ID: {record['id']}")
            seen.add(record["id"])
            if type(record["annotation_version"]) is not int:
                raise ValueError("Invalid normalized annotation version")
            for chunk in record["chunkwised_content"]:
                for text in chunk["content"].values():
                    if "\x00" in text or pattern.search(text):
                        raise ValueError(
                            f"Reserved token or NUL in text: {record['id']}"
                        )
            for person in record["people"]:
                if not person["trained"]:
                    continue
                sample = make_speaker_sample(record, person, record["audio_path"])
                counts["speaker_samples"] += 1
                for window in dialogue_windows(
                    serializer, sample["prompt"], sample["chunks"], 512
                ):
                    inputs = window["input_ids"]
                    labels = window["labels"]
                    if len(inputs) != len(labels) or not 0 < len(inputs) <= 2048:
                        raise ValueError("Invalid encoded window length")
                    if not all(0 <= token < len(tokenizer) for token in inputs):
                        raise ValueError("Token outside vocabulary")
                    if not any(label != -100 for label in labels[1:]):
                        raise ValueError("Window has no causal supervision")
                    if not all(
                        label == -100 or label == token
                        for token, label in zip(inputs, labels)
                    ):
                        raise ValueError("Invalid causal labels")
                    counts["windows"] += 1
                    counts["input_tokens"] += len(inputs)
                    counts["supervised_tokens"] += sum(
                        label != -100 for label in labels[1:]
                    )
            counts["records"] += 1
    return {"file": filename, "sha256": digest.hexdigest(), **counts}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Balance source categories and verify training serialization."
    )
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1205)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        audit = orjson.loads(args.source_audit.read_bytes())
        category_totals = Counter()
        for entry in audit:
            if (
                entry["duplicate_id"]
                or entry["no_trained"]
                or entry.get("ready_True", 0) != entry["records"]
            ):
                raise ValueError("Source eligibility audit failed")
            category_totals[Path(entry["path"]).parts[-4]] += entry["records"]
        target = min(category_totals.values())
        plans = []
        for category, total in sorted(category_totals.items()):
            entries = [
                entry for entry in audit if Path(entry["path"]).parts[-4] == category
            ]
            counts = {
                Path(entry["path"]).parts[-3]: entry["records"] for entry in entries
            }
            if len(counts) != len(entries):
                raise ValueError("Expected one source file per subcategory")
            quotas = proportional_quotas(counts, target)
            for entry in entries:
                subcategory = Path(entry["path"]).parts[-3]
                plans.append(
                    SamplingPlan(
                        entry["path"],
                        entry["sha256"],
                        category,
                        subcategory,
                        entry["records"],
                        quotas[subcategory],
                        args.seed,
                        str(
                            args.output
                            / "standard"
                            / f"{category}__{subcategory}.jsonl"
                        ),
                    )
                )
        summaries = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for summary in pool.map(extract_subcategory, plans):
                summaries.append(summary)
                print(orjson.dumps({"extracted": summary}).decode(), flush=True)
        manifest = {
            "seed": args.seed,
            "method": "uniform_without_replacement_largest_remainders",
            "source_totals": dict(category_totals),
            "target_per_category": target,
            "subcategories": summaries,
        }
        (args.output / "manifest.json").write_bytes(
            orjson.dumps(manifest, option=orjson.OPT_INDENT_2)
        )
        (args.output / "source_audit.json").write_bytes(args.source_audit.read_bytes())
    verification = []
    files = sorted((args.output / "standard").glob("*.jsonl"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for summary in pool.map(
            verify_training_file, [(str(path), str(args.model)) for path in files]
        ):
            verification.append(summary)
            print(orjson.dumps({"verified": summary}).decode(), flush=True)
    seen = set()
    for path in files:
        for line in path.open("rb"):
            record = orjson.loads(line)
            if record["id"] in seen:
                raise ValueError(f"Cross-file duplicate dialogue ID: {record['id']}")
            seen.add(record["id"])
    (args.output / "verification.json").write_bytes(
        orjson.dumps(
            {
                "status": "passed",
                "prompt_version": PROMPT_VERSION,
                "max_tokens": 2048,
                "overlap_tokens": 512,
                "cross_file_unique_ids": len(seen),
                "files": verification,
            },
            option=orjson.OPT_INDENT_2,
        )
    )


if __name__ == "__main__":
    main()
