import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import orjson

from src.data_processing.balance import (
    SamplingPlan,
    extract_subcategory,
    proportional_quotas,
    validate_record,
    verify_training_file,
)


class BalanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {
            "id": "example",
            "data_path": "/source/metadata",
            "audio_path": [],
            "ready": True,
            "ready_reasons": [],
            "annotation_version": "upstream-v1",
            "num_person": 2,
            "class": "original",
            "sub_class": "original-small",
            "language": "CN",
            "time_len": 0.64,
            "quality": "normal",
            "key_word": ["问候"],
            "people": [
                {
                    "people_id": 0,
                    "trained": False,
                    "proactive": True,
                    "description": "User",
                    "prompt": "",
                },
                {
                    "people_id": 1,
                    "trained": True,
                    "proactive": False,
                    "description": "Assistant",
                    "prompt": "",
                },
            ],
            "complete_content": [
                {"people_id": 0, "text": "你好"},
                {"people_id": 1, "text": "你好"},
            ],
            "chunkwised_content": [
                {
                    "chunk_id": 0,
                    "time": {"time_begin": 0.0, "time_end": 0.32},
                    "content": {"person_0": "你好", "person_1": ""},
                },
                {
                    "chunk_id": 1,
                    "time": {"time_begin": 0.32, "time_end": 0.64},
                    "content": {"person_0": "", "person_1": "你好"},
                },
            ],
        }

    def test_quotas_preserve_total_and_rounding_bound(self) -> None:
        counts = {"a": 17, "b": 13, "c": 2}
        for target in range(sum(counts.values()) + 1):
            quotas = proportional_quotas(counts, target)
            with self.subTest(target=target):
                self.assertEqual(sum(quotas.values()), target)
                for name, quota in quotas.items():
                    self.assertLessEqual(quota, counts[name])
                    self.assertLess(
                        abs(quota - target * counts[name] / sum(counts.values())), 1.0
                    )

    def test_quota_ties_are_deterministic(self) -> None:
        self.assertEqual(proportional_quotas({"b": 1, "a": 1}, 1), {"b": 0, "a": 1})

    def test_invalid_quotas_fail(self) -> None:
        for counts, target in (({}, 0), ({"a": -1}, 0), ({"a": 1}, 2)):
            with self.subTest(counts=counts, target=target), self.assertRaises(
                ValueError
            ):
                proportional_quotas(counts, target)

    def test_invalid_training_records_fail(self) -> None:
        for field, value in (
            ("ready", False),
            ("num_person", 3),
            ("quality", "unknown"),
            ("chunkwised_content", []),
        ):
            record = {**self.record, field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_record(record)

    def test_invalid_tracks_and_times_fail(self) -> None:
        for mutation in ("tracks", "time", "speaker", "trained"):
            record = copy.deepcopy(self.record)
            if mutation == "tracks":
                del record["chunkwised_content"][0]["content"]["person_0"]
            elif mutation == "time":
                record["chunkwised_content"][1]["time"]["time_begin"] = 0.1
            elif mutation == "speaker":
                record["people"][0]["people_id"] = 1
            else:
                record["people"][1]["trained"] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_record(record)

    def test_sampling_preserves_text_and_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory(dir=".cache/tmp") as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            lines = [
                orjson.dumps({**self.record, "id": f"example-{index}"}) + b"\n"
                for index in range(12)
            ]
            source.write_bytes(b"".join(lines))
            outputs = []
            for name in ("first", "second"):
                output = root / name / "standard/category__small.jsonl"
                plan = SamplingPlan(
                    str(source),
                    hashlib.sha256(source.read_bytes()).hexdigest(),
                    "category",
                    "small",
                    12,
                    7,
                    1205,
                    str(output),
                )
                summary = extract_subcategory(plan)
                outputs.append(output.read_bytes())
                self.assertEqual((summary["selected"], summary["previews"]), (7, 5))
                for line in output.read_bytes().splitlines():
                    record = orjson.loads(line)
                    self.assertEqual(
                        record["chunkwised_content"], self.record["chunkwised_content"]
                    )
                    self.assertEqual(record["people"][1]["trained"], True)
                    self.assertEqual(
                        record["balance_provenance"]["source_annotation_version"],
                        "upstream-v1",
                    )
                    self.assertEqual(record["people"][1]["words"], 2)
            self.assertEqual(outputs[0], outputs[1])
            verification = verify_training_file(
                (
                    str(root / "first/standard/category__small.jsonl"),
                    "checkpoints/qwen4_35b_a3b_modified",
                )
            )
            self.assertEqual(verification["records"], 7)
            self.assertEqual(verification["speaker_samples"], 7)
            self.assertEqual(verification["windows"], 7)


if __name__ == "__main__":
    unittest.main()
