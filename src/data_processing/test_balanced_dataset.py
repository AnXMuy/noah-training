import copy
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import orjson

from src.data_processing.balanced_dataset import extract_category, scan_source
from src.data_processing import test_balance


class BalancedDatasetTests(unittest.TestCase):
    def test_exact_duplicates_and_proportional_replication(self) -> None:
        fixture = test_balance.BalanceTests()
        fixture.setUp()
        for category in ("collaboration", "roleplay"):
            with self.subTest(category=category), tempfile.TemporaryDirectory(
                dir=Path(".cache/tmp")
            ) as directory:
                root = Path(directory)
                entries = []
                originals = {}
                for subcategory, count in (("large", 3), ("small", 1)):
                    submit = root / category / subcategory / "submit"
                    submit.mkdir(parents=True)
                    rows = []
                    for index in range(count):
                        record = copy.deepcopy(fixture.record)
                        record["id"] = f"{subcategory}-{index}"
                        originals[record["id"]] = record
                        rows.append(orjson.dumps(record) + b"\n")
                    for version in (1, 2):
                        path = submit / f"v{version}.jsonl"
                        path.write_bytes(b"".join(rows))
                        entries.append(scan_source(str(path))[0])
                output = root / "output"
                (output / "standard").mkdir(parents=True)
                report = extract_category((category, entries, 12, 1205, str(output)))
                rows = [
                    orjson.loads(line)
                    for line in (output / "standard" / f"{category}.jsonl")
                    .read_bytes()
                    .splitlines()
                ]
                self.assertEqual(
                    Counter(row["sub_class"] for row in rows), {"large": 9, "small": 3}
                )
                self.assertEqual(len({row["id"] for row in rows}), 12)
                self.assertEqual(
                    Counter(row["split_group_id"] for row in rows),
                    dict.fromkeys(originals, 3),
                )
                self.assertEqual(report["source_duplicates_removed"], 4)
                for row in rows:
                    original = originals[row["replication"]["original_id"]]
                    self.assertEqual(
                        row["chunkwised_content"], original["chunkwised_content"]
                    )
                    if category == "roleplay":
                        self.assertEqual(
                            [p["prompt"] for p in row["people"]],
                            [p["prompt"] for p in original["people"]],
                        )

    def test_conflicting_ids_fail(self) -> None:
        fixture = test_balance.BalanceTests()
        fixture.setUp()
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            submit = root / "category/subcategory/submit"
            submit.mkdir(parents=True)
            path = submit / "v1.jsonl"
            record = copy.deepcopy(fixture.record)
            changed = copy.deepcopy(record)
            changed["people"][1]["prompt"] = "different"
            path.write_bytes(
                orjson.dumps(record) + b"\n" + orjson.dumps(changed) + b"\n"
            )
            entry = scan_source(str(path))[0]
            with self.assertRaisesRegex(ValueError, "Conflicting source ID"):
                extract_category(("category", [entry], 2, 1205, str(root)))


if __name__ == "__main__":
    unittest.main()
