import copy
import unittest

from src.data_processing.identities import normalize_identities, restore_identities
from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.prompts import (
    ASSISTANT_PROMPT,
    DUPLEX_SYSTEM_PROMPT,
    USER_PROMPT,
    render_duplex_prompt,
)
from src.dataloader.test_supervision import CharacterTokenizer
from src.dataloader.utils.funcs_load_data import make_speaker_sample
from src.dataloader.windows import dialogue_windows


class IdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {
            "id": "roles",
            "data_path": "unused",
            "num_person": 2,
            "people": [
                {
                    "people_id": 0,
                    "prompt": "你是访客",
                    "description": "访客",
                    "trained": True,
                },
                {
                    "people_id": 1,
                    "prompt": "你是店主",
                    "description": "店主",
                    "trained": True,
                },
            ],
            "chunkwised_content": [
                {"content": {"person_0": "你好", "person_1": "欢迎"}}
            ],
        }

    def test_target_swap_swaps_tracks_and_identities(self) -> None:
        for target in (0, 1):
            sample = make_speaker_sample(self.record, self.record["people"][target], [])
            self.assertEqual(
                sample["prompt"],
                render_duplex_prompt(
                    self.record["people"][1 - target]["prompt"],
                    self.record["people"][target]["prompt"],
                ),
            )
            self.assertEqual(
                sample["chunks"],
                [
                    {
                        "listen": ("欢迎", "你好")[target],
                        "talk": ("你好", "欢迎")[target],
                    }
                ],
            )

    def test_identity_normalization_is_reversible_and_preserves_flags_and_text(
        self,
    ) -> None:
        original = copy.deepcopy(self.record)
        normalized = normalize_identities(self.record)
        self.assertEqual(self.record, original)
        self.assertEqual(
            [person["prompt"] for person in normalized["people"]],
            [USER_PROMPT, ASSISTANT_PROMPT],
        )
        self.assertEqual(restore_identities(normalized), original)

    def test_normalized_training_matches_inference_default(self) -> None:
        record = normalize_identities(self.record)
        sample = make_speaker_sample(record, record["people"][1], [])
        self.assertEqual(sample["prompt"], DUPLEX_SYSTEM_PROMPT)

    def test_empty_role_is_an_ordinary_user(self) -> None:
        self.record["people"][0]["prompt"] = ""
        sample = make_speaker_sample(self.record, self.record["people"][1], [])
        self.assertIn("【输入方身份】\n" + USER_PROMPT, sample["prompt"])
        self.assertIn("【输出方身份】\n你是店主", sample["prompt"])
        self.assertEqual(self.record["people"][0]["prompt"], "")

    def test_empty_user_identity_follows_speaker_when_target_swaps(self) -> None:
        self.record["people"][0]["prompt"] = ""
        sample = make_speaker_sample(self.record, self.record["people"][0], [])
        self.assertEqual(
            sample["prompt"], render_duplex_prompt("你是店主", USER_PROMPT)
        )
        self.assertEqual(sample["chunks"][0]["talk"], "你好")

    def test_whitespace_identity_uses_user_default(self) -> None:
        self.assertEqual(
            render_duplex_prompt("  ", ASSISTANT_PROMPT), DUPLEX_SYSTEM_PROMPT
        )

    def test_missing_identity_fails_instead_of_assuming_roles(self) -> None:
        del self.record["people"][0]["prompt"]
        with self.assertRaisesRegex(ValueError, "Missing speaker identity"):
            make_speaker_sample(self.record, self.record["people"][1], [])

    def test_prompt_is_masked_in_every_window(self) -> None:
        serializer = InterLLMDataset([], tokenizer=CharacterTokenizer(), max_tokens=260)
        sample = make_speaker_sample(self.record, self.record["people"][1], [])
        windows = list(
            dialogue_windows(serializer, sample["prompt"], sample["chunks"] * 30, 10)
        )
        prefix = serializer.encode_prompt(sample["prompt"])
        self.assertGreater(len(windows), 1)
        for window in windows:
            self.assertEqual(window["input_ids"][: len(prefix)], prefix)
            self.assertEqual(window["labels"][: len(prefix)], [-100] * len(prefix))

    def test_identity_control_tokens_are_rejected(self) -> None:
        for identity in (None, "\x00", "<|im_end|>"):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                render_duplex_prompt(identity, "普通身份")

    def test_multiple_listeners_retain_identity_list_and_text_order(self) -> None:
        self.record["people"].append(
            {"people_id": 2, "prompt": "你是同事", "trained": False}
        )
        self.record["chunkwised_content"][0]["content"]["person_2"] = "再见"
        sample = make_speaker_sample(self.record, self.record["people"][1], [])
        self.assertIn("person_0: 你是访客\nperson_2: 你是同事", sample["prompt"])
        self.assertEqual(sample["chunks"][0]["listen"], "你好再见")


if __name__ == "__main__":
    unittest.main()
