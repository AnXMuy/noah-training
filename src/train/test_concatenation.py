import gc
import json
import random
import tempfile
import unittest
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from datasets import load_from_disk
from transformers import AutoTokenizer

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.prompts import ASSISTANT_PROMPT, USER_PROMPT
from src.dataloader.test_supervision import CharacterTokenizer
from src.dataloader.windows import dialogue_windows
from src.train.concatenation_trainer import (
    ConcatenationSettings,
    DialogueReference,
    encoded_conversation_groups,
    join_speaker_chunks,
    plan_conversations,
)
from src.train.trainer import prepare_training_data, _encoded_cache_is_complete
from src.train.recovery_trainer import run_recovery_trial
from src.dataloader.special_tokens import ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END


class ConcatenationTests(unittest.TestCase):
    def test_group_ratio_preserves_every_record_and_roleplay(self) -> None:
        references = [
            DialogueReference(
                str(index), str(index), "unused", index, "knowledge", "identity"
            )
            for index in range(60)
        ]
        references.extend(
            DialogueReference(
                f"role-{index}",
                f"role-{index}",
                "unused",
                index,
                "roleplay",
                "identity",
            )
            for index in range(7)
        )
        groups = plan_conversations(references, 1205, ConcatenationSettings())
        actual = Counter(
            len(group["members"]) for group in groups if not group["roleplay"]
        )
        self.assertEqual(actual, {1: 10, 2: 10, 3: 10})
        self.assertEqual(
            sorted(
                member["dialogue_id"] for group in groups for member in group["members"]
            ),
            sorted(reference.dialogue_id for reference in references),
        )
        self.assertTrue(
            all(
                len(group["members"]) == 1 and not group["silence_chunks"]
                for group in groups
                if group["roleplay"]
            )
        )

    def test_small_remainders_keep_ratio_close_without_dropping(self) -> None:
        for count in range(1, 37):
            with self.subTest(count=count):
                references = [
                    DialogueReference(
                        str(index), str(index), "unused", index, "knowledge", "identity"
                    )
                    for index in range(count)
                ]
                groups = plan_conversations(references, 1205, ConcatenationSettings())
                counts = Counter(len(group["members"]) for group in groups)
                self.assertLessEqual(
                    max(counts.get(size, 0) for size in (1, 2, 3))
                    - min(counts.get(size, 0) for size in (1, 2, 3)),
                    1,
                )
                self.assertEqual(sum(len(group["members"]) for group in groups), count)

    def test_groups_keep_replicas_and_identities_separate(self) -> None:
        references = [
            DialogueReference(
                f"{family}-{copy}",
                str(family),
                "unused",
                copy,
                "knowledge",
                f"identity-{family % 2}",
            )
            for family in range(12)
            for copy in range(3)
        ]
        groups = plan_conversations(references, 1205, ConcatenationSettings())
        self.assertTrue(
            all(
                len({member["split_group_id"] for member in group["members"]})
                == len(group["members"])
                and len({member["signature"] for member in group["members"]}) == 1
                for group in groups
            )
        )
        self.assertEqual(
            len(
                {
                    member["dialogue_id"]
                    for group in groups
                    for member in group["members"]
                }
            ),
            len(references),
        )

    def test_plan_is_reproducible_and_gap_bounds_are_inclusive(self) -> None:
        references = [
            DialogueReference(
                str(index), str(index), "unused", index, "knowledge", "identity"
            )
            for index in range(600)
        ]
        first = plan_conversations(references, 1205, ConcatenationSettings())
        second = plan_conversations(
            list(reversed(references)), 1205, ConcatenationSettings()
        )
        self.assertEqual(first, second)
        lengths = [length for group in first for length in group["silence_chunks"]]
        self.assertEqual((min(lengths), max(lengths)), (50, 100))

    def test_invalid_silence_bounds_fail(self) -> None:
        for bounds in ((0, 30), (30, 10), (-1, 2)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                ConcatenationSettings(*bounds)

    def test_windowing_keeps_boundary_and_supervises_each_token_once(self) -> None:
        serializer = InterLLMDataset([], tokenizer=CharacterTokenizer(), max_tokens=70)
        chunks = [{"listen": "q", "talk": "a"}] * 9
        gap_start = len(chunks)
        chunks += [{"listen": "", "talk": ""}] * 10
        next_start = len(chunks)
        chunks += [
            {"listen": "new question", "talk": ""},
            {"listen": "", "talk": "answer"},
        ]
        windows = list(
            dialogue_windows(
                serializer,
                "P",
                chunks,
                12,
                boundaries=[(gap_start, next_start)],
                include_chunk_range=True,
            )
        )
        self.assertTrue(
            any(
                window["start_chunk"] <= gap_start
                and window["new_start_chunk"] <= next_start + 1 < window["stop_chunk"]
                for window in windows
            )
        )
        self.assertEqual(
            [
                label
                for window in windows
                for label in window["labels"]
                if label != -100
            ],
            [
                label
                for chunk in chunks
                for label in serializer.encode_chunk(chunk)[1]
                if label != -100
            ],
        )
        self.assertTrue(all(len(window["input_ids"]) <= 70 for window in windows))

    def test_hundred_chunk_gap_keeps_response_in_same_window(self) -> None:
        serializer = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), max_tokens=2048
        )
        chunks = [{"listen": "q", "talk": "a"}] * 600
        gap_start = len(chunks)
        chunks += [{"listen": "", "talk": ""}] * 100
        next_start = len(chunks)
        chunks += [
            {"listen": "new question", "talk": ""},
            {"listen": "", "talk": "answer"},
        ]
        windows = list(
            dialogue_windows(
                serializer,
                "P",
                chunks,
                512,
                boundaries=[(gap_start, next_start)],
                include_chunk_range=True,
            )
        )
        self.assertTrue(
            any(
                window["start_chunk"] <= gap_start
                and window["new_start_chunk"] <= next_start + 1 < window["stop_chunk"]
                for window in windows
            )
        )

    def test_boundary_windowing_preserves_labels_across_random_layouts(self) -> None:
        generator = random.Random(1205)
        serializer = InterLLMDataset([], tokenizer=CharacterTokenizer(), max_tokens=90)
        for iteration in range(100):
            with self.subTest(iteration=iteration):
                chunks = []
                boundaries = []
                for segment in range(3):
                    if segment:
                        start = len(chunks)
                        chunks += [{"listen": "", "talk": ""}] * generator.randint(
                            50, 100
                        )
                        boundaries.append((start, len(chunks)))
                    chunks += [
                        {
                            "listen": "q" * generator.randint(0, 25),
                            "talk": "a" * generator.randint(0, 15),
                        }
                        for _ in range(generator.randint(1, 10))
                    ]
                windows = list(
                    dialogue_windows(
                        serializer,
                        "P",
                        chunks,
                        generator.randint(0, 50),
                        boundaries=boundaries,
                    )
                )
                self.assertEqual(
                    [
                        label
                        for window in windows
                        for label in window["labels"]
                        if label != -100
                    ],
                    [
                        label
                        for chunk in chunks
                        for label in serializer.encode_chunk(chunk)[1]
                        if label != -100
                    ],
                )
                self.assertTrue(
                    all(len(window["input_ids"]) <= 90 for window in windows)
                )

    def test_real_tokenizer_prepare_and_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            source = root / "standard"
            source.mkdir()
            model = Path("checkpoints/qwen4_35b_a3b_modified").resolve()
            records = [
                {
                    "id": f"dialogue-{index:03d}",
                    "class": "roleplay" if index % 5 == 0 else "knowledge",
                    "ready": True,
                    "data_path": "unused",
                    "people": [
                        {"people_id": 0, "trained": False, "prompt": USER_PROMPT},
                        {"people_id": 1, "trained": True, "prompt": ASSISTANT_PROMPT},
                    ],
                    "chunkwised_content": [
                        {"content": {"person_0": f"Question {index}", "person_1": ""}},
                        {"content": {"person_0": "", "person_1": f"Answer {index}"}},
                    ],
                }
                for index in range(60)
            ]
            for shard in range(2):
                (source / f"part-{shard}.jsonl").write_text(
                    "".join(
                        json.dumps(record, ensure_ascii=False) + "\n"
                        for record in records[shard::2]
                    )
                )
            prepare_training_data(
                source,
                root / "encoded",
                model,
                512,
                1205,
                128,
                2,
                ConcatenationSettings(),
            )
            report = json.loads(
                (root / "encoded/concatenation_report.json").read_text()
            )
            self.assertEqual(
                report["train"]["expected_supervised_tokens"],
                report["train"]["supervised_tokens"],
            )
            self.assertGreater(
                report["train"]["boundaries_with_supervised_response"], 0
            )
            dataset = load_from_disk(str(root / "encoded/train"))
            self.assertTrue(
                len(dataset) > 0
                and all(len(row["input_ids"]) <= 512 for row in dataset)
            )
            del dataset
            gc.collect()
            with patch("src.train.trainer.ProcessPoolExecutor") as executor:
                prepare_training_data(
                    source,
                    root / "encoded",
                    model,
                    512,
                    1205,
                    128,
                    2,
                    ConcatenationSettings(),
                )
                executor.assert_not_called()
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                prepare_training_data(
                    source,
                    root / "encoded",
                    model,
                    512,
                    1205,
                    128,
                    2,
                    ConcatenationSettings(12, 30),
                )

            plan_path = root / "encoded/concatenation_plan.json"
            plan = json.loads(plan_path.read_text())
            plan["train"].reverse()
            plan_path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "digest differs"):
                _encoded_cache_is_complete(root / "encoded")


class RecoveryTokenizer(CharacterTokenizer):
    all_special_ids: list[int] = []

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


class RecoveryModel:
    def __init__(self, responses: list[list[int]]) -> None:
        self.responses = iter(responses)
        tokenizer = RecoveryTokenizer()
        self.serializer = InterLLMDataset([], tokenizer=tokenizer, max_tokens=2048)
        self.prefixes: list[list[int]] = []

    def generate(
        self, prefix: list[int], budget: int, on_text: Callable[[str], None]
    ) -> list[int]:
        self.prefixes.append(prefix)
        return next(self.responses)


class RecoveryTests(unittest.TestCase):
    def test_recovery_rollout_uses_generated_history(self) -> None:
        speech = [ASSISTANT_BEGIN, ord("a"), ASSISTANT_END, CHUNK_END]
        model = RecoveryModel([[CHUNK_END]] * 4 + [speech])
        trial = run_recovery_trial(
            model,
            [{"listen": "prior", "talk": "old"}],
            [{"listen": "question", "talk": ""}, {"listen": "", "talk": "answer"}],
            2,
            USER_PROMPT,
            ASSISTANT_PROMPT,
            16,
            0,
            lambda chunk: None,
        )
        self.assertTrue(trial["recovered"])
        self.assertEqual(trial["onset_delay_chunks"], 0)
        self.assertNotIn(
            [ord(c) for c in "old"],
            [model.prefixes[-1][i : i + 3] for i in range(len(model.prefixes[-1]) - 2)],
        )
        self.assertNotIn(ASSISTANT_BEGIN, model.prefixes[-1])

    def test_trial_requires_user_input_and_reference_response(self) -> None:
        for following in (
            [{"listen": "", "talk": "answer"}],
            [{"listen": "question", "talk": ""}],
        ):
            with self.subTest(following=following), self.assertRaisesRegex(
                ValueError, "reference response"
            ):
                run_recovery_trial(
                    RecoveryModel([]),
                    [],
                    following,
                    0,
                    USER_PROMPT,
                    ASSISTANT_PROMPT,
                    16,
                    0,
                    lambda chunk: None,
                )

    def test_invalid_generation_cannot_count_as_recovery(self) -> None:
        model = RecoveryModel([[CHUNK_END], [ord("x")]])
        trial = run_recovery_trial(
            model,
            [],
            [{"listen": "question", "talk": ""}, {"listen": "", "talk": "answer"}],
            0,
            USER_PROMPT,
            ASSISTANT_PROMPT,
            16,
            0,
            lambda chunk: None,
        )
        self.assertFalse(trial["recovered"])
        self.assertEqual(trial["invalid_chunks"], 1)

    def test_continuous_silence_is_reported_as_failure(self) -> None:
        model = RecoveryModel([[CHUNK_END]] * 5)
        trial = run_recovery_trial(
            model,
            [{"listen": "prior", "talk": "old"}],
            [{"listen": "question", "talk": ""}, {"listen": "", "talk": "answer"}],
            2,
            USER_PROMPT,
            ASSISTANT_PROMPT,
            16,
            0,
            lambda chunk: None,
        )
        self.assertFalse(trial["recovered"])
        self.assertIsNone(trial["first_text_chunk"])

    def test_premature_speech_and_gap_speech_are_measured(self) -> None:
        speech = [ASSISTANT_BEGIN, ord("a"), ASSISTANT_END, CHUNK_END]
        model = RecoveryModel([[CHUNK_END], speech, [CHUNK_END], speech, [CHUNK_END]])
        trial = run_recovery_trial(
            model,
            [{"listen": "prior", "talk": "old"}],
            [{"listen": "question", "talk": ""}, {"listen": "", "talk": "answer"}],
            2,
            USER_PROMPT,
            ASSISTANT_PROMPT,
            16,
            0,
            lambda chunk: None,
        )
        self.assertEqual(
            (trial["gap_speaking_chunks"], trial["premature_chunks"]), (1, 1)
        )


if __name__ == "__main__":
    unittest.main()
