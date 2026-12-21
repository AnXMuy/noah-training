import unittest

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset


class CharacterTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(character) for character in text]


class SupervisionTests(unittest.TestCase):
    def test_silence_supervises_chunk_end(self) -> None:
        dataset = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P"
        )
        _, labels = dataset.build_input_ids_and_lables(
            {"chunks": [{"listen": "L", "talk": ""}]}
        )
        self.assertEqual(labels.tolist(), [-100] * 6 + [248109])

    def test_overlap_masks_context_and_supervises_all_output(self) -> None:
        dataset = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P"
        )
        input_ids, labels = dataset.build_input_ids_and_lables(
            {"chunks": [{"listen": "L", "talk": "T"}]}
        )
        self.assertEqual(
            (input_ids.tolist(), labels.tolist()),
            (
                [80, 248099, 248108, 248077, 76, 248099, 248100, 84, 248101, 248109],
                [-100] * 6 + [248100, 84, 248101, 248109],
            ),
        )

    def test_prefix_truncation_preserves_label_alignment(self) -> None:
        dataset = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P", max_tokens=8
        )
        input_ids, labels = dataset.build_input_ids_and_lables(
            {"chunks": [{"listen": "L", "talk": "TX"}]}
        )
        self.assertEqual(
            (len(input_ids), labels.tolist()),
            (8, [-100] * 6 + [248100, 84]),
        )

    def test_sample_prompt_overrides_default(self) -> None:
        dataset = InterLLMDataset(
            [], tokenizer=CharacterTokenizer(), systemprompt_default="P"
        )
        first, _ = dataset.build_input_ids_and_lables({"chunks": []})
        second, _ = dataset.build_input_ids_and_lables(
            {"prompt": "A different speaker description", "chunks": []}
        )
        self.assertNotEqual(first.tolist(), second.tolist())


if __name__ == "__main__":
    unittest.main()
