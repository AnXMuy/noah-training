import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import orjson

from src.data_processing.silence import inspect_chunks
from src.data_processing.test_silence import make_chunks
from src.data_processing.waits import augment_record, main, process_file


class MaterializedWaitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record: dict[str, object] = {
            "id": "dialogue",
            "chunk_ms": 320,
            "time_len": 1.92,
            "audio_duration": 1.92,
            "audio_path": ["/source/audio.wav"],
            "ready": True,
            "people": [
                {"people_id": 0, "trained": False},
                {"people_id": 1, "trained": True, "chunk_participation_pct": 50.0},
            ],
            "complete_content": [{"people_id": 0, "text": "first question"}],
            "chunkwised_content": make_chunks(
                [
                    ("first", ""),
                    ("question", ""),
                    ("", "answer"),
                    ("", "continued"),
                    ("second", ""),
                    ("", "last"),
                ]
            ),
            "silence_processing": {"training_time_end": 1.92},
        }

    def test_only_one_augmented_record_and_no_input_mutation(self) -> None:
        original = copy.deepcopy(self.record)
        augmented = augment_record(self.record, 1205)
        self.assertEqual(self.record, original)
        self.assertEqual(augmented["id"], self.record["id"])
        self.assertGreater(augmented["wait_augmentation"]["inserted_chunks"], 0)

    def test_waits_only_at_speaker_changes(self) -> None:
        chunks = augment_record(self.record, 1205)["chunkwised_content"]
        groups = []
        count = 0
        for chunk in chunks:
            if chunk.get("synthetic_wait", False):
                count += 1
            else:
                if count:
                    groups.append((chunk["content"]["person_0"], count))
                    count = 0
        self.assertEqual(count, 0)
        self.assertEqual([name for name, _ in groups], ["", "second", ""])
        self.assertTrue(all(1 <= count <= 3 for _, count in groups))

    def test_shifted_timeline_is_contiguous_and_original_audio_is_preserved(
        self,
    ) -> None:
        augmented = augment_record(self.record, 1205)
        counts = inspect_chunks(augmented["chunkwised_content"], 320)
        self.assertEqual(counts["voiced_chunks"], 6)
        self.assertEqual(augmented["audio_path"], self.record["audio_path"])
        self.assertEqual(augmented["complete_content"], self.record["complete_content"])
        self.assertEqual(augmented["time_len"], self.record["time_len"])
        self.assertEqual(
            augmented["silence_processing"]["training_time_end"],
            augmented["chunkwised_content"][-1]["time"]["time_end"],
        )

    def test_lengths_are_deterministic_and_cover_one_to_three(self) -> None:
        self.record["chunkwised_content"] = make_chunks(
            [("question", ""), ("", "answer")]
        )
        lengths = set()
        for index in range(100):
            self.record["id"] = str(index)
            augmented = augment_record(self.record, 1205)
            self.assertEqual(augmented, augment_record(self.record, 1205))
            lengths.add(augmented["wait_augmentation"]["inserted_chunks"])
        self.assertEqual(lengths, {1, 2, 3})

    def test_overlap_is_preserved(self) -> None:
        self.record["chunkwised_content"] = make_chunks(
            [("", "answer"), ("interrupt", "continued"), ("question", "")]
        )
        augmented = augment_record(self.record, 1205)
        self.assertEqual(
            augmented["chunkwised_content"], self.record["chunkwised_content"]
        )

    def test_already_augmented_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "already contains"):
            augment_record(augment_record(self.record, 1205), 1205)

    def test_same_speaker_pauses_never_trigger_waits(self) -> None:
        self.record["chunkwised_content"] = make_chunks(
            [("first", ""), ("", ""), ("second", ""), ("", ""), ("third", "")]
        )
        self.assertEqual(
            augment_record(self.record, 1205)["chunkwised_content"],
            self.record["chunkwised_content"],
        )

    def test_single_turn_has_no_opening_or_trailing_waits(self) -> None:
        self.record["chunkwised_content"] = make_chunks([("hello", "")])
        self.assertEqual(
            augment_record(self.record, 1205)["wait_augmentation"]["inserted_chunks"], 0
        )

    def test_existing_empty_run_triggers_one_wait_only_on_speaker_change(self) -> None:
        self.record["chunkwised_content"] = make_chunks(
            [("first", ""), ("", ""), ("second", "")]
            + [("", "")] * 8
            + [("", "answer"), ("", ""), ("", "continued")]
        )
        metadata = augment_record(self.record, 1205)["wait_augmentation"]
        self.assertEqual(metadata["boundaries"], 1)
        self.assertTrue(1 <= metadata["inserted_chunks"] <= 3)

    def test_both_speaker_change_directions_receive_one_wait(self) -> None:
        self.record["chunkwised_content"] = make_chunks(
            [("question", ""), ("", "answer"), ("next", "")]
        )
        self.assertEqual(
            augment_record(self.record, 1205)["wait_augmentation"]["boundaries"], 2
        )

    def test_empty_dialogue_receives_no_waits(self) -> None:
        self.record["chunkwised_content"] = []
        self.assertEqual(augment_record(self.record, 1205)["chunkwised_content"], [])

    def test_existing_compressed_silence_keeps_its_grid_span(self) -> None:
        chunks = make_chunks([("question", ""), ("", ""), ("", ""), ("", "answer")])
        chunks[1]["time"]["time_end"] = 0.96
        self.record["chunkwised_content"] = [chunks[0], chunks[1], chunks[3]]
        augmented = augment_record(self.record, 1205)
        inspect_chunks(augmented["chunkwised_content"], 320)
        self.assertTrue(
            any(
                round(chunk["time"]["time_end"] - chunk["time"]["time_begin"], 2)
                == 0.64
                for chunk in augmented["chunkwised_content"]
            )
        )

    def test_file_processing_preserves_count_and_independently_verifies(self) -> None:
        project = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project / ".cache/tmp") as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_bytes(orjson.dumps(self.record) + b"\n")
            report = process_file(source, root / "output.jsonl", 1205)
            records = (root / "output.jsonl").read_bytes().splitlines()
        self.assertEqual(len(records), 1)
        self.assertEqual(report["counts"]["verified_records"], 1)
        self.assertEqual(report["counts"]["records"], 1)

    def test_category_selection_preserves_unselected_previously_augmented_records(
        self,
    ) -> None:
        project = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project / ".cache/tmp") as directory:
            root = Path(directory)
            (root / "standard").mkdir()
            original = orjson.dumps(self.record) + b"\n"
            knowledge = (
                orjson.dumps(augment_record({**self.record, "id": "knowledge"}, 1205))
                + b"\n"
            )
            (root / "standard/chitchat__chat.jsonl").write_bytes(original)
            (root / "standard/roleplay__chat.jsonl").write_bytes(original)
            (root / "standard/knowledge__facts.jsonl").write_bytes(knowledge)
            arguments = [
                "waits",
                "--data-root",
                str(root),
                "--workers",
                "1",
                "--category",
                "chitchat",
                "--category",
                "roleplay",
            ]
            with patch("sys.argv", arguments):
                main()
            for category in ("chitchat", "roleplay"):
                converted = orjson.loads(
                    (root / f"standard/{category}__chat.jsonl").read_bytes()
                )
                self.assertGreater(converted["wait_augmentation"]["inserted_chunks"], 0)
                self.assertEqual(
                    (
                        root / f"standard_before_wait_v2/{category}__chat.jsonl"
                    ).read_bytes(),
                    original,
                )
            self.assertEqual(
                (root / "standard/knowledge__facts.jsonl").read_bytes(), knowledge
            )
            audit = orjson.loads((root / "wait_augmentation_audit.json").read_bytes())
            self.assertEqual(audit["counts"]["verified_records"], 2)
            self.assertEqual(len(audit["preserved_files"]), 1)

    def test_unknown_category_fails_before_changing_data(self) -> None:
        project = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project / ".cache/tmp") as directory:
            root = Path(directory)
            (root / "standard").mkdir()
            original = orjson.dumps(self.record) + b"\n"
            (root / "standard/chitchat__chat.jsonl").write_bytes(original)
            with patch(
                "sys.argv", ["waits", "--data-root", str(root), "--category", "unknown"]
            ), self.assertRaisesRegex(ValueError, "No standard JSONL"):
                main()
            self.assertEqual(
                (root / "standard/chitchat__chat.jsonl").read_bytes(), original
            )
            self.assertFalse((root / ".standard_wait_v2_staging").exists())

    def test_cli_replaces_active_data_and_keeps_backup_separate(self) -> None:
        project = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project / ".cache/tmp") as directory:
            root = Path(directory)
            (root / "standard").mkdir()
            original = orjson.dumps(self.record) + b"\n"
            (root / "standard/dialogue.jsonl").write_bytes(original)
            arguments = ["waits", "--data-root", str(root), "--workers", "1"]
            with patch("sys.argv", arguments):
                main()
            self.assertEqual(
                (root / "standard_before_wait_v2/dialogue.jsonl").read_bytes(), original
            )
            self.assertEqual(
                len((root / "standard/dialogue.jsonl").read_bytes().splitlines()), 1
            )
            self.assertTrue(
                orjson.loads((root / "wait_augmentation_audit.json").read_bytes())[
                    "verified"
                ]
            )
            with patch("sys.argv", arguments), self.assertRaises(FileExistsError):
                main()


if __name__ == "__main__":
    unittest.main()
