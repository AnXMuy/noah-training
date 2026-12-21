import gc
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from datasets import load_from_disk

from src.dataloader.prompts import ASSISTANT_PROMPT, USER_PROMPT
from src.train.concatenation_trainer import ConcatenationSettings
from src.train.sampling_trainer import BalancedSourceSampler
from src.train.trainer import prepare_training_data


class BalancedSamplingTests(unittest.TestCase):
    def test_global_batches_and_epoch_coverage(self) -> None:
        sources = [
            source
            for source, count in enumerate((23, 38, 71, 11, 55))
            for _ in range(count)
        ]
        for replicas in (4, 8):
            with self.subTest(replicas=replicas):
                global_batch = replicas * 2 * 4
                samplers = [
                    BalancedSourceSampler(sources, replicas, rank, 2, 4, 1205)
                    for rank in range(replicas)
                ]
                rank_samples = [list(sampler) for sampler in samplers]
                sequence = [
                    index
                    for offset in range(0, len(rank_samples[0]), 2)
                    for rank in range(replicas)
                    for index in rank_samples[rank][offset : offset + 2]
                ]
                self.assertEqual(set(sequence), set(range(len(sources))))
                self.assertEqual(
                    len(set(Counter(sources[index] for index in sequence).values())), 1
                )
                minimum, remainder = divmod(global_batch, 5)
                for offset in range(0, len(sequence), global_batch):
                    counts = Counter(
                        sources[index]
                        for index in sequence[offset : offset + global_batch]
                    )
                    self.assertEqual(
                        sorted(counts.values()),
                        [minimum] * (5 - remainder) + [minimum + 1] * remainder,
                    )
                for offset in range(0, len(sequence), global_batch * 5):
                    self.assertEqual(
                        set(
                            Counter(
                                sources[index]
                                for index in sequence[
                                    offset : offset + global_batch * 5
                                ]
                            ).values()
                        ),
                        {global_batch},
                    )
                self.assertTrue(all(len(sampler) % 8 == 0 for sampler in samplers))

    def test_epoch_and_resume_are_deterministic(self) -> None:
        sampler = BalancedSourceSampler(
            [index % 5 for index in range(100)], 8, 0, 2, 4, 1205
        )
        first = list(sampler)
        self.assertEqual(first[8:], list(sampler)[8:])
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        sampler.set_epoch(0)
        self.assertEqual(first, list(sampler))

    def test_prepared_sources_and_replica_splits(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            source = root / "standard"
            source.mkdir()
            for category in range(5):
                rows = []
                for index in range(60):
                    record = {
                        "id": f"{category}-{index}",
                        "split_group_id": f"{category}-{index // 2}",
                        "class": "roleplay" if category == 4 else "knowledge",
                        "ready": True,
                        "data_path": "unused",
                        "people": [
                            {"people_id": 0, "trained": False, "prompt": USER_PROMPT},
                            {
                                "people_id": 1,
                                "trained": True,
                                "prompt": ASSISTANT_PROMPT,
                            },
                        ],
                        "chunkwised_content": [
                            {
                                "content": {
                                    "person_0": f"Question {index}",
                                    "person_1": "",
                                }
                            },
                            {
                                "content": {
                                    "person_0": "",
                                    "person_1": f"Answer {index}",
                                }
                            },
                        ],
                    }
                    rows.append(json.dumps(record) + "\n")
                (source / f"{category}.jsonl").write_text("".join(rows))
            encoded = root / "encoded"
            prepare_training_data(
                source,
                encoded,
                Path("checkpoints/qwen4_35b_a3b_modified"),
                512,
                1205,
                128,
                2,
                ConcatenationSettings(within_source=True),
                True,
            )
            manifest = json.loads((encoded / "split_manifest.json").read_text())
            groups = lambda ids: {
                tuple(map(int, dialogue.split("-")))[0:1]
                + (int(dialogue.split("-")[1]) // 2,)
                for dialogue in ids
            }
            self.assertFalse(
                groups(manifest["train_ids"]) & groups(manifest["validation_ids"])
            )
            dataset = load_from_disk(str(encoded / "train"))
            self.assertEqual(set(dataset["source_id"]), set(range(5)))
            del dataset
            gc.collect()
            plan = json.loads((encoded / "concatenation_plan.json").read_text())
            for group in plan["train"]:
                self.assertEqual(
                    len({member["source"] for member in group["members"]}), 1
                )
                if group["roleplay"]:
                    self.assertEqual(len(group["members"]), 1)
                self.assertEqual(
                    len({member["split_group_id"] for member in group["members"]}),
                    len(group["members"]),
                )


if __name__ == "__main__":
    unittest.main()
