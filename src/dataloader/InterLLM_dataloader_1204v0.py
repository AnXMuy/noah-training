"""PyTorch loader for Interactive LLM training JSONLs."""

from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from src.dataloader.prompts import DUPLEX_SYSTEM_PROMPT

if __package__:
    from .utils.funcs_load_data import get_source_data_item
    from .special_tokens import (
        ASSISTANT_BEGIN,
        ASSISTANT_END,
        CHUNK_BEGIN,
        CHUNK_END,
        IMAGE_BEGIN,
        IMAGE_END,
        PERSON_0_BEGIN,
        PERSON_1_BEGIN,
        PERSON_2_BEGIN,
        PERSON_3_BEGIN,
        TEXT_END,
        TOOL_BEGIN,
        TOOL_END,
        TOOL_RES_BEGIN,
        TOOL_RES_END,
    )
else:
    from utils.funcs_load_data import get_source_data_item
    from special_tokens import (
        ASSISTANT_BEGIN,
        ASSISTANT_END,
        CHUNK_BEGIN,
        CHUNK_END,
        IMAGE_BEGIN,
        IMAGE_END,
        PERSON_0_BEGIN,
        PERSON_1_BEGIN,
        PERSON_2_BEGIN,
        PERSON_3_BEGIN,
        TEXT_END,
        TOOL_BEGIN,
        TOOL_END,
        TOOL_RES_BEGIN,
        TOOL_RES_END,
    )

QWEN4_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "checkpoints/qwen4_35b_a3b_modified"
)
DEFAULT_SYSTEM_PROMPT = DUPLEX_SYSTEM_PROMPT

DEFAULT_SPECIAL_TOKENS = {
    "PERSON_0_BEGIN": PERSON_0_BEGIN,
    "PERSON_1_BEGIN": PERSON_1_BEGIN,
    "PERSON_2_BEGIN": PERSON_2_BEGIN,
    "PERSON_3_BEGIN": PERSON_3_BEGIN,
    "TEXT_END": TEXT_END,
    "CHUNK_BEGIN": CHUNK_BEGIN,
    "CHUNK_END": CHUNK_END,
    "ASSISTANT_BEGIN": ASSISTANT_BEGIN,
    "ASSISTANT_END": ASSISTANT_END,
    "IMAGE_BEGIN": IMAGE_BEGIN,
    "IMAGE_END": IMAGE_END,
    "TOOL_BEGIN": TOOL_BEGIN,
    "TOOL_END": TOOL_END,
    "TOOL_RES_BEGIN": TOOL_RES_BEGIN,
    "TOOL_RES_END": TOOL_RES_END,
}


class InterLLMDataset(Dataset):
    def __init__(
        self,
        file_list,
        tokenizer=None,
        special_tokens=None,
        systemprompt_default=DEFAULT_SYSTEM_PROMPT,
        max_tokens=2048,
    ):
        self.data = self.load_data(file_list)
        self.index = []
        for file_index, file_samples in enumerate(self.data):
            for sample_index in range(len(file_samples)):
                self.index.append((file_index, sample_index))
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(
                str(QWEN4_CHECKPOINT), local_files_only=True, trust_remote_code=True
            )
        )
        self.special_tokens = {**DEFAULT_SPECIAL_TOKENS, **(special_tokens or {})}
        self.systemprompt_default = systemprompt_default
        self.max_tokens = max_tokens

    def load_data(self, file_list):
        return get_source_data_item(file_list)

    def build_input_ids_and_lables(self, item):
        """Serialize a conversation in chunk order. Labels align with input_ids (causal LM)."""
        ids = self.encode_prompt(item.get("prompt", self.systemprompt_default))
        labels = [-100] * len(ids)
        for chunk in item["chunks"]:
            if len(ids) >= self.max_tokens:
                break
            chunk_ids, chunk_labels = self.encode_chunk(chunk)
            ids.extend(chunk_ids)
            labels.extend(chunk_labels)

        return (
            torch.tensor(ids[: self.max_tokens], dtype=torch.long),
            torch.tensor(labels[: self.max_tokens], dtype=torch.long),
        )

    def encode_prompt(self, prompt: str) -> list[int]:
        prompt_ids = self.tokenizer.encode(
            prompt or self.systemprompt_default, add_special_tokens=False
        )
        if prompt_ids:
            prompt_ids.append(self.special_tokens["TEXT_END"])
        return prompt_ids

    def encode_chunk(self, chunk: dict[str, str]) -> tuple[list[int], list[int]]:
        special = self.special_tokens
        chunk_ids = [special["CHUNK_BEGIN"]]
        chunk_labels = [-100]
        if chunk["listen"]:
            context = self.tokenizer.encode(chunk["listen"], add_special_tokens=False)
            context = [special["PERSON_0_BEGIN"], *context, special["TEXT_END"]]
            chunk_ids.extend(context)
            chunk_labels.extend([-100] * len(context))
        if chunk["talk"]:
            words = self.tokenizer.encode(chunk["talk"], add_special_tokens=False)
            output = [special["ASSISTANT_BEGIN"], *words, special["ASSISTANT_END"]]
            chunk_ids.extend(output)
            chunk_labels.extend(output)
        chunk_ids.append(special["CHUNK_END"])
        chunk_labels.append(special["CHUNK_END"])
        return chunk_ids, chunk_labels

    def build_token_mask(self, labels):
        """True where the token contributes to the training loss."""
        return labels.ne(-100)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        file_index, sample_index = self.index[index]
        item = self.data[file_index][sample_index]
        ids, labels = self.build_input_ids_and_lables(item)
        return {
            "input_ids": ids,
            "labels": labels,
            "token_mask": self.build_token_mask(labels),
            "meta": {
                "id": item["id"],
                "data_path": item["data_path"],
                "audio_path": item.get("audio_path", []),
            },
        }

    def collate_fn(self, samples):
        ids = [s["input_ids"] for s in samples]
        return {
            "input_ids": pad_sequence(
                ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
            ),
            "labels": pad_sequence(
                [s["labels"] for s in samples], batch_first=True, padding_value=-100
            ),
            "token_mask": pad_sequence(
                [s["token_mask"] for s in samples], batch_first=True
            ),
            "attention_mask": pad_sequence(
                [torch.ones_like(x) for x in ids], batch_first=True
            ),
            "meta": [s["meta"] for s in samples],
        }


def build_dataloader(
    file_list,
    tokenizer=None,
    special_tokens=None,
    systemprompt_default=DEFAULT_SYSTEM_PROMPT,
    max_tokens=2048,
    num_workers=0,
    batch_size=1,
    shuffle=False,
):
    dataset = InterLLMDataset(
        file_list, tokenizer, special_tokens, systemprompt_default, max_tokens
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=dataset.collate_fn,
    )
