import errno
import json
import math
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from datasets import Dataset, Features, Sequence, Value, load_from_disk
from swift.trainers.mixin import SwiftMixin
from torch import nn
from transformers.trainer_utils import rotate_checkpoints
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeCausalLMOutputWithPast,
)

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.special_tokens import ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END
from src.dataloader.test_supervision import CharacterTokenizer
from src.dataloader.windows import dialogue_windows
from src.data_processing.waits import augment_record
from src.train.objective import DuplexMetrics, DuplexTrainer, decision_scores
from src.train.snapshot import capture_snapshot, verify_snapshot
from src.train.streaming import evaluate_streaming
from src.train.train import main as train_main
from src.train.train_parallel import main as train_parallel_main
from src.train.trainer import (
    _encoded_cache_is_complete,
    encoded_samples,
    encode_source_shards,
    merge_encoded_shards,
    prepare_training_data,
)


class LauncherTests(unittest.TestCase):
    def test_prepare_cli_defaults_to_long_silence(self) -> None:
        arguments = [
            "train",
            "prepare",
            "--source",
            "source",
            "--output",
            "encoded",
            "--model",
            "model",
            "--concatenate-conversations",
            "--balance-sources",
        ]
        with (
            patch("sys.argv", arguments),
            patch("src.train.train.prepare_training_data") as prepare,
        ):
            train_main()
        settings = prepare.call_args.args[7]
        self.assertEqual(
            (settings.silence_min, settings.silence_max, settings.within_source),
            (50, 100, True),
        )

    def test_cli_defaults_to_four_accumulation_steps(self) -> None:
        arguments = [
            "train_parallel",
            "--model",
            "model",
            "--encoded-data",
            "encoded",
            "--output-dir",
            "output",
        ]
        with (
            patch("sys.argv", arguments),
            patch("src.train.train_parallel.ParallelTrainer") as trainer,
        ):
            train_parallel_main()
        self.assertEqual(trainer.call_args.args[0].accumulation_steps, 4)

    def test_named_run_defaults_use_current_data_and_isolated_cache(self) -> None:
        project = Path(__file__).resolve().parents[2]
        launcher = project / "scripts/train_duplex.sh"
        configuration = launcher.read_text().split('encode_workers="', 1)[0]
        configuration = configuration.replace("${BASH_SOURCE[0]}", "$0")
        configuration += '\nprintf "%s\\n" "$model_name" "$training_data" "$run_dir" "$encoded_data"\n'
        environment = {
            name: value
            for name, value in os.environ.items()
            if name
            not in {
                "MODEL_NAME",
                "TRAINING_DATA",
                "DATASET_NAME",
                "RUN_DIR",
                "RUN_ID",
                "SNAPSHOT_ID",
                "DATA_SNAPSHOT",
                "ENCODED_DATA",
                "MAX_TOKENS",
                "OVERLAP_TOKENS",
                "SILENCE_MIN",
                "SILENCE_MAX",
                "BALANCE_SOURCES",
                "CONCATENATE_CONVERSATIONS",
            }
        }
        completed = subprocess.run(
            ["bash", "-c", configuration, str(launcher)],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertEqual(
            completed.stdout.splitlines(),
            [
                "datav2_run2",
                str(project / "data/datav2_1219"),
                str(project / "runs/datav2_run2"),
                str(
                    project
                    / "runs/datav2_1219_window_2048_overlap_512_prompt_v4_balanced_v1_concat_v2_s50_100"
                ),
            ],
        )

    def test_default_loader_avoids_filesystem_socket_ipc(self) -> None:
        project = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project / ".cache/tmp") as directory:
            root = Path(directory)
            python_stub = root / "python-stub"
            python_stub.write_text(
                '#!/bin/sh\ncase "$*" in *src.train.snapshot*) exit 91 ;; *src.train.console*) cat ;; *) printf "%s\\n" "$@" ;; esac\n'
            )
            python_stub.chmod(0o700)
            environment = {
                **os.environ,
                "TRAINING_PYTHON": str(python_stub),
                "TRAINING_MODEL": str(project / "checkpoints/qwen4_35b_a3b_modified"),
                "RUN_DIR": str(root / "run"),
                "TRAINING_OUTPUT": str(root / "run/checkpoints"),
                "ENCODE_WORKERS": "8",
                "SNAPSHOT_ID": "test-snapshot",
                "DATA_SNAPSHOT": str(root / "unused-snapshot"),
                "TRAINING_DATA": str(root / "custom-dataset"),
            }
            for name in (
                "DATALOADER_NUM_WORKERS",
                "MAX_STEPS",
                "NPROC_PER_NODE",
                "CUDA_VISIBLE_DEVICES",
                "GENERATION_SAMPLES",
                "GENERATION_MAX_NEW_TOKENS",
                "GPUS_PER_PROCESS",
                "OPTIMIZER_GPU_BUDGET_GIB",
                "MICRO_BATCH_SIZE",
                "ACCUMULATION_STEPS",
                "EVAL_STEPS",
                "SAVE_STEPS",
                "VALIDATION_LIMIT",
                "MODEL_NAME",
                "DATASET_NAME",
                "ENCODED_DATA",
                "NODE_COUNT",
                "NODE_RANK",
                "MASTER_ADDR",
                "RESUME_FROM_CHECKPOINT",
                "SILENCE_MIN",
                "SILENCE_MAX",
                "BALANCE_SOURCES",
                "CONCATENATE_CONVERSATIONS",
                "PREPARE_ONLY",
            ):
                environment.pop(name, None)
            environment["MASTER_ADDR"] = "127.0.0.1"
            completed = subprocess.run(
                ["bash", str(project / "scripts/train_duplex.sh")],
                env=environment,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            arguments = (
                completed.stdout.splitlines()
                + (root / "run/prepare.log").read_text().splitlines()
            )
            self.assertEqual(arguments[arguments.index("--workers") + 1], "8")
            self.assertFalse((root / "run/snapshot.log").exists())
            self.assertFalse((root / "unused-snapshot").exists())
            self.assertFalse((root / "custom-dataset").exists())
            for option, value in {
                "--max-steps": "20000",
                "--nnodes": "1",
                "--node_rank": "0",
                "--master_addr": "127.0.0.1",
                "--nproc_per_node": "4",
                "--gpus-per-process": "2",
                "--optimizer-gpu-budget-gib": "-1",
                "--micro-batch-size": "2",
                "--accumulation-steps": "4",
                "--eval-steps": "200",
                "--save-steps": "200",
                "--validation-limit": "0",
                "--silence-min": "50",
                "--silence-max": "100",
            }.items():
                self.assertEqual(arguments[arguments.index(option) + 1], value)
            global_batch_size = (
                int(arguments[arguments.index("--nproc_per_node") + 1])
                * int(arguments[arguments.index("--micro-batch-size") + 1])
                * int(arguments[arguments.index("--accumulation-steps") + 1])
            )
            self.assertEqual(global_batch_size, 32)
            self.assertIn("src.train.train_parallel", arguments)
            self.assertIn("Model name: datav2_run2", arguments)
            self.assertIn(
                "GPU layout: 8 devices, 4 processes per node, 2 GPUs per process, 1 nodes",
                arguments,
            )
            self.assertNotIn("--resume-from-checkpoint", arguments)
            self.assertEqual(
                arguments[arguments.index("--source") + 1],
                str(root / "custom-dataset/standard"),
            )
            self.assertEqual(
                arguments[arguments.index("--output") + 1],
                str(
                    project
                    / "runs/custom-dataset_window_2048_overlap_512_prompt_v4_balanced_v1_concat_v2_s50_100"
                ),
            )
            self.assertEqual(
                arguments[arguments.index("--encoded-data") + 1],
                str(
                    project
                    / "runs/custom-dataset_window_2048_overlap_512_prompt_v4_balanced_v1_concat_v2_s50_100"
                ),
            )
            self.assertEqual(
                arguments[arguments.index("--output-dir") + 1], str(root / "run")
            )


class SnapshotTests(unittest.TestCase):
    def test_snapshot_excludes_later_appends_and_incomplete_tail(self) -> None:
        project = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project / ".cache/tmp") as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            source_file = source / "dialogs.jsonl"
            original_record = {
                "id": "captured",
                "ready": True,
                "people": [],
                "chunkwised_content": [],
            }
            source_file.write_bytes(json.dumps(original_record).encode() + b"\n{")
            snapshot = root / "data/distilledQA_1217/snapshot_test"

            capture_snapshot(source, snapshot)
            with source_file.open("ab") as stream:
                stream.write(b'"id":"later"}\n')

            snapshot_file = snapshot / "standard/dialogs.jsonl"
            records = [
                json.loads(line) for line in snapshot_file.read_text().splitlines()
            ]
            self.assertEqual([record["id"] for record in records], ["captured"])
            manifest = json.loads((snapshot / "snapshot_manifest.json").read_text())
            self.assertEqual(manifest["record_count"], 1)
            self.assertEqual(manifest["files"][0]["discarded_incomplete_tail_bytes"], 1)
            verify_snapshot(snapshot)


class CheckpointTests(unittest.TestCase):
    def test_rotation_keeps_best_within_five_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            for step in range(200, 1400, 200):
                (root / f"checkpoint-{step}").mkdir()
            rotate_checkpoints(
                str(root),
                save_total_limit=5,
                best_model_checkpoint=str(root / "checkpoint-200"),
            )
            self.assertEqual(len(list(root.iterdir())), 5)
            self.assertTrue((root / "checkpoint-200").exists())
            self.assertTrue((root / "checkpoint-1200").exists())
            self.assertFalse((root / "checkpoint-400").exists())


class SplitGroupTests(unittest.TestCase):
    def test_copies_share_a_split_and_all_records_are_retained(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            source = root / "standard"
            source.mkdir()
            records = [
                {
                    "id": f"dialogue-{group}-replica-{replica}",
                    "split_group_id": f"dialogue-{group}",
                    "ready": True,
                    "people": [{"trained": True}],
                }
                for group in range(100)
                for replica in range(3)
            ]
            for replica in range(3):
                (source / f"replica-{replica}.jsonl").write_text(
                    "".join(
                        json.dumps(record) + "\n"
                        for record in records
                        if record["id"].endswith(f"-replica-{replica}")
                    )
                )
            with (
                patch("src.train.trainer.ProcessPoolExecutor") as executor,
                patch("src.train.trainer.as_completed", return_value=()),
                patch("src.train.trainer.merge_encoded_shards"),
            ):
                prepare_training_data(source, root / "encoded", root / "model")
            manifest = json.loads((root / "encoded/split_manifest.json").read_text())
            train = set(manifest["train_ids"])
            validation = set(manifest["validation_ids"])
            expected_validation = {
                f"{dialogue_id.rsplit('-replica-', 1)[0]}-replica-{replica}"
                for dialogue_id in validation
                for replica in range(3)
            }
            self.assertEqual(validation, expected_validation)
            self.assertEqual((len(train), len(validation)), (294, 6))
            self.assertEqual(train | validation, {record["id"] for record in records})
            self.assertFalse(train & validation)
            submitted_ids = (
                executor.return_value.__enter__.return_value.submit.call_args.args[2]
            )
            self.assertEqual(set(submitted_ids), validation)

    def test_one_source_group_cannot_form_train_and_validation_splits(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            source = root / "standard"
            source.mkdir()
            (source / "copies.jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            "id": f"copy-{index}",
                            "split_group_id": "one-source",
                            "ready": True,
                            "people": [{"trained": True}],
                        }
                    )
                    + "\n"
                    for index in range(3)
                )
            )
            with self.assertRaisesRegex(ValueError, "two eligible dialogue groups"):
                prepare_training_data(source, root / "encoded", root / "model")

    def test_invalid_split_group_fails_before_cache_creation(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            source = root / "standard"
            source.mkdir()
            for group in ("", "   ", 42, None, []):
                with self.subTest(group=group):
                    (source / "invalid.jsonl").write_text(
                        json.dumps(
                            {
                                "id": "invalid",
                                "split_group_id": group,
                                "ready": True,
                                "people": [{"trained": True}],
                            }
                        )
                        + "\n"
                    )
                    with self.assertRaisesRegex(ValueError, "split_group_id"):
                        prepare_training_data(source, root / "encoded", root / "model")
            self.assertFalse((root / "encoded").exists())

    def test_ordinary_dialogue_split_preserves_previous_seed_behavior(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            source = root / "standard"
            source.mkdir()
            dialogue_ids = [f"dialogue-{index}" for index in range(100)]
            (source / "ordinary.jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            "id": dialogue_id,
                            "ready": True,
                            "people": [{"trained": True}],
                        }
                    )
                    + "\n"
                    for dialogue_id in dialogue_ids
                )
            )
            with (
                patch("src.train.trainer.ProcessPoolExecutor"),
                patch("src.train.trainer.as_completed", return_value=()),
                patch("src.train.trainer.merge_encoded_shards"),
            ):
                prepare_training_data(source, root / "encoded", root / "model")
            manifest = json.loads((root / "encoded/split_manifest.json").read_text())
            shuffled = sorted(dialogue_ids)
            random.Random(1205).shuffle(shuffled)
            self.assertEqual(manifest["validation_ids"], sorted(shuffled[:2]))
            self.assertEqual(manifest["train_ids"], sorted(shuffled[2:]))
            self.assertNotIn("split_group_field", manifest)


class EncodingTests(unittest.TestCase):
    def test_materialized_waits_are_encoded_once(self) -> None:
        record = augment_record(
            {
                "id": "materialized",
                "data_path": "/unused",
                "ready": True,
                "chunk_ms": 320,
                "people": [
                    {"people_id": 0, "trained": True, "prompt": "User"},
                    {"people_id": 1, "trained": False, "prompt": "Assistant"},
                ],
                "chunkwised_content": [
                    {
                        "chunk_id": 0,
                        "time": {"time_begin": 0.0, "time_end": 0.32},
                        "content": {"person_0": "", "person_1": "question"},
                    },
                    {
                        "chunk_id": 1,
                        "time": {"time_begin": 0.32, "time_end": 0.64},
                        "content": {"person_0": "answer", "person_1": ""},
                    },
                ],
            },
            1205,
        )
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text(json.dumps(record) + "\n")
            with patch(
                "src.train.trainer.AutoTokenizer.from_pretrained",
                return_value=CharacterTokenizer(),
            ):
                samples = list(
                    encoded_samples([str(source)], (), "train", "unused", 512, 0)
                )
        self.assertEqual(len(samples), 1)
        self.assertEqual(
            samples[0]["labels"].count(CHUNK_END), len(record["chunkwised_content"])
        )

    def test_busy_cache_cleanup_preserves_completed_shards(self) -> None:
        features = Features(
            {
                "input_ids": Sequence(Value("int64")),
                "labels": Sequence(Value("int64")),
                "lengths": Value("int64"),
            }
        )
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            with (
                patch("src.train.trainer.encoded_samples", return_value=iter(())),
                patch(
                    "src.train.trainer.shutil.rmtree",
                    side_effect=OSError(errno.ENOTEMPTY, "Directory not empty"),
                ),
                self.assertWarnsRegex(RuntimeWarning, "temporary cache cleanup failed"),
            ):
                counts = encode_source_shards(
                    str(root / "source.jsonl"),
                    (),
                    str(root / "shards"),
                    "unused",
                    20,
                    8,
                    features,
                )
            self.assertEqual(counts, (0, 0))
            with patch("src.train.trainer.encoded_samples") as generate:
                self.assertEqual(
                    encode_source_shards(
                        str(root / "source.jsonl"),
                        (),
                        str(root / "shards"),
                        "unused",
                        20,
                        8,
                        features,
                    ),
                    counts,
                )
                generate.assert_not_called()

    def test_encoding_accepts_missing_audio_with_explicit_identities(self) -> None:
        record = {
            "id": "without_audio",
            "data_path": "/unused",
            "ready": True,
            "people": [
                {"people_id": 0, "trained": True, "prompt": "User"},
                {"people_id": 1, "trained": False, "prompt": "Assistant"},
            ],
            "chunkwised_content": [{"content": {"person_0": "Hi", "person_1": ""}}],
        }
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text(json.dumps(record) + "\n")
            with patch(
                "src.train.trainer.AutoTokenizer.from_pretrained",
                return_value=CharacterTokenizer(),
            ):
                samples = list(
                    encoded_samples([str(source)], (), "train", "unused", 256, 0)
                )
        self.assertEqual(len(samples), 1)
        self.assertIn(ASSISTANT_BEGIN, samples[0]["labels"])

    def test_empty_source_split_is_saved_reused_and_merged(self) -> None:
        features = Features(
            {
                "input_ids": Sequence(Value("int64")),
                "labels": Sequence(Value("int64")),
                "lengths": Value("int64"),
            }
        )
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            with patch(
                "src.train.trainer.encoded_samples",
                new=lambda *args, **kwargs: iter(()),
            ):
                counts = encode_source_shards(
                    str(root / "empty.jsonl"),
                    (),
                    str(root / "shards"),
                    "unused",
                    20,
                    8,
                    features,
                )
            self.assertEqual(counts, (0, 0))
            empty = load_from_disk(
                str(root / "shards/validation/empty"), keep_in_memory=True
            )
            self.assertEqual(empty.features, features)
            self.assertEqual(len(empty), 0)
            self.assertEqual(
                json.loads(
                    (root / "shards/validation/empty/_COMPLETE.json").read_text()
                ),
                {"count": 0},
            )
            with patch("src.train.trainer.encoded_samples") as generate:
                self.assertEqual(
                    encode_source_shards(
                        str(root / "empty.jsonl"),
                        (),
                        str(root / "shards"),
                        "unused",
                        20,
                        8,
                        features,
                    ),
                    (0, 0),
                )
                generate.assert_not_called()
            with self.assertRaisesRegex(ValueError, "No encoded validation windows"):
                merge_encoded_shards(root, "validation", features)
            nonempty = root / "shards/validation/nonempty"
            Dataset.from_dict(
                {"input_ids": [[1, 2]], "labels": [[-100, 2]], "lengths": [2]},
                features=features,
            ).save_to_disk(str(nonempty))
            (nonempty / "_COMPLETE.json").write_text(json.dumps({"count": 1}))
            merge_encoded_shards(root, "validation", features)
            merged = load_from_disk(str(root / "validation"), keep_in_memory=True)
            self.assertEqual(merged["input_ids"], [[1, 2]])

    def test_completed_encoded_cache_is_reused(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            for split in ("train", "validation"):
                destination = root / split
                destination.mkdir(parents=True)
                (destination / "dataset_info.json").write_text("{}")
                (destination / "_COMPLETE.json").write_text(json.dumps({"count": 1}))
            self.assertTrue(_encoded_cache_is_complete(root))


class WindowTests(unittest.TestCase):
    def test_full_coverage_and_masked_overlap(self) -> None:
        serializer = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P", max_tokens=20
        )
        chunks = [{"listen": "L", "talk": str(index)} for index in range(7)]
        windows = list(dialogue_windows(serializer, "P", chunks, 8))
        expected = [
            label
            for chunk in chunks
            for label in serializer.encode_chunk(chunk)[1]
            if label != -100
        ]
        actual = [
            label for window in windows for label in window["labels"] if label != -100
        ]
        self.assertEqual(actual, expected)
        self.assertTrue(all(window["lengths"] <= 20 for window in windows))
        self.assertEqual(windows[1]["labels"][:10], [-100] * 10)
        self.assertTrue(all(window["input_ids"][-1] == CHUNK_END for window in windows))

    def test_short_dialogue_matches_original(self) -> None:
        serializer = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P", max_tokens=20
        )
        chunks = [{"listen": "L", "talk": "T"}]
        original = serializer.build_input_ids_and_lables({"chunks": chunks})
        window = next(dialogue_windows(serializer, "P", chunks, 0))
        self.assertEqual(
            (window["input_ids"], window["labels"]),
            tuple(item.tolist() for item in original),
        )

    def test_long_prompt_reduces_history_budget(self) -> None:
        serializer = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P", max_tokens=20
        )
        windows = list(
            dialogue_windows(serializer, "P" * 15, [{"listen": "", "talk": ""}] * 3, 10)
        )
        self.assertEqual(
            sum(label == CHUNK_END for window in windows for label in window["labels"]),
            3,
        )

    def test_oversized_chunk_fails(self) -> None:
        serializer = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P", max_tokens=10
        )
        with self.assertRaisesRegex(ValueError, "Chunk 0"):
            list(
                dialogue_windows(serializer, "P", [{"listen": "", "talk": "T" * 10}], 0)
            )


class LossModel(nn.Module):
    def __init__(self, length: int, auxiliary: float | None = None) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(1, length, CHUNK_END + 1))
        self.auxiliary = None if auxiliary is None else torch.tensor(auxiliary)

    def forward(self, attention_mask: torch.Tensor) -> Qwen4MoeCausalLMOutputWithPast:
        return Qwen4MoeCausalLMOutputWithPast(
            logits=self.logits, aux_loss=self.auxiliary
        )


class LossHarness:
    compute_loss = DuplexTrainer.compute_loss

    def __init__(self, model: LossModel, weights: tuple[float, ...]) -> None:
        self.model = model
        self.loss_weights = weights
        self.num_experts_per_token = 1
        self.args = SimpleNamespace(
            router_aux_loss_coef=0.001, average_tokens_across_devices=True
        )
        self.accelerator = SimpleNamespace(num_processes=1)
        self.custom_metrics = {
            "train": {"duplex": DuplexMetrics(torch.device("cpu"), 2)}
        }


class ObjectiveTests(unittest.TestCase):
    def test_weighted_loss_and_masked_gradient(self) -> None:
        labels = torch.tensor(
            [[-100, ASSISTANT_BEGIN, 65, -100, ASSISTANT_END, CHUNK_END]]
        )
        model = LossModel(labels.shape[1])
        trainer = LossHarness(model, (2.0, 3.0, 4.0, 5.0))
        loss = trainer.compute_loss(
            model,
            {
                "labels": labels,
                "attention_mask": torch.ones_like(labels),
                "text_position_ids": torch.arange(labels.shape[1]).unsqueeze(0),
                "channel": torch.zeros(1),
            },
        )
        self.assertAlmostEqual(loss.item(), math.log(CHUNK_END + 1) * 3.5, places=4)
        loss.backward()
        self.assertEqual(model.logits.grad[0, 2].abs().sum().item(), 0)

    def test_accumulation_normalization_and_auxiliary_once(self) -> None:
        labels = torch.tensor([[-100, ASSISTANT_BEGIN, 65, ASSISTANT_END, CHUNK_END]])
        model = LossModel(labels.shape[1], auxiliary=2.0)
        trainer = LossHarness(model, (1.0,) * 4)
        loss = trainer.compute_loss(
            model,
            {"labels": labels, "attention_mask": torch.ones_like(labels)},
            num_items_in_batch=8,
        )
        self.assertAlmostEqual(
            loss.item(), (math.log(CHUNK_END + 1) + 0.002) / 2, places=5
        )

    def test_logits_selection_preserves_loss(self) -> None:
        labels = torch.tensor(
            [[-100, -100, ASSISTANT_BEGIN, 65, -100, ASSISTANT_END, CHUNK_END]]
        )
        original_model = LossModel(labels.shape[1])
        trainer = LossHarness(original_model, (1.0,) * 4)
        original = trainer.compute_loss(
            original_model,
            {"labels": labels, "attention_mask": torch.ones_like(labels)},
        )
        prepared = {"labels": labels.clone()}
        trainer.template = SimpleNamespace(sequence_parallel_size=1)
        trainer.args.tuner_backend = "peft"
        SwiftMixin.prepare_logits_to_keep(trainer, prepared)
        selected_model = LossModel(prepared["labels"].shape[1])
        selected = trainer.compute_loss(
            selected_model,
            {"labels": prepared["labels"], "attention_mask": torch.ones_like(labels)},
        )
        self.assertAlmostEqual(original.item(), selected.item(), places=6)

    def test_decisions_exclude_spoken_chunk_ends(self) -> None:
        labels = torch.tensor(
            [[ASSISTANT_BEGIN, 65, ASSISTANT_END, CHUNK_END, -100, CHUNK_END]]
        )
        masks = [
            labels == value for value in (65, ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END)
        ]
        metric = DuplexMetrics(torch.device("cpu"), 2)
        metric.update(
            torch.ones_like(labels).float(),
            labels,
            labels,
            masks,
            None,
            torch.ones_like(labels),
            None,
            1,
        )
        scores = metric.compute()
        self.assertEqual(
            (
                scores["speak_count"],
                scores["silence_count"],
                scores["decision_accuracy"],
            ),
            (1, 1, 1),
        )

    def test_text_positions_partition_supervised_text(self) -> None:
        labels = torch.tensor(
            [[ASSISTANT_BEGIN, 65, 66, ASSISTANT_END, CHUNK_END, -100]]
        )
        losses = torch.tensor([[1.0, 5.0, 2.0, 1.0, 1.0, 0.0]])
        predictions = labels.clone()
        predictions[0, 1] = 67
        masks = [
            labels == token for token in (ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END)
        ]
        masks.insert(0, (labels != -100) & ~(masks[0] | masks[1] | masks[2]))
        metric = DuplexMetrics(torch.device("cpu"), 2)
        metric.update(
            losses, labels, predictions, masks, None, torch.ones_like(labels), None, 1
        )
        scores = metric.compute()
        self.assertEqual(
            (
                scores["text_loss"],
                scores["text_first_loss"],
                scores["text_continuation_loss"],
                scores["text_first_accuracy"],
                scores["text_continuation_accuracy"],
            ),
            (3.5, 5.0, 2.0, 0.0, 1.0),
        )
        metric.reset()
        self.assertEqual(metric.compute()["text_first_tokens"], 0)

    def test_invalid_decisions_reduce_recall(self) -> None:
        self.assertEqual(decision_scores([[1, 0, 1], [0, 2, 0]])["silence_recall"], 0.5)

    def test_silence_only_predictions_have_balanced_accuracy_of_half(self) -> None:
        scores = decision_scores([[900, 0, 0], [100, 0, 0]])
        self.assertEqual(scores["decision_balanced_accuracy"], 0.5)
        self.assertEqual(scores["speak_recall"], 0.0)
        self.assertLess(scores["decision_macro_f1"], 0.5)

    def test_perfect_speech_and_silence_predictions_have_full_macro_f1(self) -> None:
        scores = decision_scores([[900, 0, 0], [0, 100, 0]])
        self.assertEqual(scores["decision_macro_f1"], 1.0)
        self.assertEqual(scores["decision_balanced_accuracy"], 1.0)

    def test_padding_excluded_from_router_statistics(self) -> None:
        labels = torch.tensor([[CHUNK_END, -100]])
        metric = DuplexMetrics(torch.device("cpu"), 2)
        metric.update(
            torch.zeros(1, 2),
            labels,
            labels,
            [labels == 0, labels == 1, labels == 2, labels == CHUNK_END],
            (torch.tensor([[4.0, 0.0], [0.0, 4.0]]),),
            torch.tensor([[1, 0]]),
            torch.tensor(1.0),
            1,
        )
        self.assertEqual(metric.compute()["expert_0_fraction"], 1.0)


class GenerationModel:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.prefixes: list[list[int]] = []

    def eval(self) -> None:
        pass

    def generate(self, input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
        self.prefixes.append(input_ids[0].tolist())
        generated = torch.tensor([[ASSISTANT_BEGIN, 71, ASSISTANT_END, CHUNK_END]])
        return torch.cat((input_ids, generated), dim=1)


class ValidationGenerationModel(nn.Module):
    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        tokens = [ASSISTANT_BEGIN, 71, ASSISTANT_END, CHUNK_END]
        logits = torch.zeros(1, 1, CHUNK_END + 1)
        logits[0, 0, tokens[input_ids.shape[1] - 2]] = 1
        return SimpleNamespace(logits=logits)


class EvaluationTests(unittest.TestCase):
    def test_periodic_generation_uses_only_validation_prefix(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            trainer = object.__new__(DuplexTrainer)
            trainer.args = SimpleNamespace(
                device=torch.device("cpu"),
                output_dir=str(Path(directory) / "checkpoints"),
            )
            trainer.generation_samples = 1
            trainer.generation_max_new_tokens = 8
            trainer.model_wrapped = ValidationGenerationModel()
            trainer.model_wrapped.train()
            trainer.state = SimpleNamespace(global_step=200)
            trainer.template = SimpleNamespace(
                max_length=20,
                tokenizer=SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens)),
            )
            trainer.eval_dataset = Dataset.from_dict(
                {
                    "input_ids": [
                        [80, 81, ASSISTANT_BEGIN, 82, ASSISTANT_END, CHUNK_END]
                    ],
                    "labels": [
                        [-100, -100, ASSISTANT_BEGIN, 82, ASSISTANT_END, CHUNK_END]
                    ],
                }
            )
            trainer.compute_loss_context_manager = nullcontext
            trainer.is_world_process_zero = lambda: True
            with patch(
                "src.train.objective.Seq2SeqTrainer.evaluate",
                return_value={"eval_loss": 2.0},
            ):
                metrics = trainer.evaluate()
            report = json.loads(
                (Path(directory) / "validation_inference/step-200.json").read_text()
            )
            self.assertEqual(report["samples"][0]["prompt_ids"], [80, 81])
            self.assertEqual(
                report["samples"][0]["generated_ids"],
                [ASSISTANT_BEGIN, 71, ASSISTANT_END, CHUNK_END],
            )
            self.assertEqual(metrics["eval_loss"], 2.0)
            self.assertTrue(trainer.model_wrapped.training)

    def test_generated_history_used_in_next_chunk(self) -> None:
        model = GenerationModel()
        tokenizer = SimpleNamespace(
            encode=CharacterTokenizer().encode,
            all_special_ids=[],
            pad_token_id=0,
            eos_token_id=1,
            decode=lambda tokens, skip_special_tokens: str(tokens),
        )
        record = {
            "id": "test",
            "ready": True,
            "data_path": "unused",
            "audio_path": [],
            "people": [
                {"people_id": 0, "trained": True, "prompt": "P"},
                {"people_id": 1, "trained": False, "prompt": "Q"},
            ],
            "chunkwised_content": [{"content": {"person_0": "R", "person_1": "L"}}] * 2,
        }
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            (root / "standard").mkdir()
            (root / "pytorch_model_fsdp_0").mkdir()
            (root / "pytorch_model_fsdp_0/.metadata").touch()
            (root / "tiktoken.model").write_text("vocabulary")
            (root / "processing_qwen4.py").write_text("processor")
            (root / "standard/data.jsonl").write_text(json.dumps(record) + "\n")
            (root / "split.json").write_text(json.dumps({"validation_ids": ["test"]}))
            with (
                patch(
                    "src.train.streaming.get_model_processor",
                    return_value=(model, SimpleNamespace(tokenizer=tokenizer)),
                ),
                patch("torch.cuda.synchronize"),
                patch(
                    "src.train.streaming.merge_fsdp_weights",
                    side_effect=lambda source, output: Path(output).mkdir(),
                ),
            ):
                evaluate_streaming(
                    root,
                    root,
                    root / "standard",
                    root / "split.json",
                    root / "output",
                    1,
                    2,
                    512,
                    8,
                )
            self.assertIn(71, model.prefixes[1])
            self.assertNotIn(82, model.prefixes[1])
            self.assertEqual(
                (root / "output/merged_model/tiktoken.model").read_text(), "vocabulary"
            )
            self.assertEqual(
                (root / "output/merged_model/processing_qwen4.py").read_text(),
                "processor",
            )


if __name__ == "__main__":
    unittest.main()
