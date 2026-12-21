from pathlib import Path
from typing import Callable

import torch
from transformers import PreTrainedTokenizerBase
from transformers.generation.streamers import TextStreamer

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.special_tokens import CHUNK_END
from src.train.streaming import load_streaming_model


class CallbackTextStreamer(TextStreamer):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        on_text: Callable[[str], None],
    ) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.on_text = on_text

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if text:
            self.on_text(text)


class DuplexModel:
    def __init__(
        self, checkpoint: Path, base: Path, merged: Path, context: int
    ) -> None:
        self.model, processor = load_streaming_model(checkpoint, base, merged)
        self.serializer = InterLLMDataset(
            [], tokenizer=processor.tokenizer, max_tokens=context
        )

    @torch.inference_mode()
    def generate(
        self, prefix: list[int], budget: int, on_text: Callable[[str], None]
    ) -> list[int]:
        ids = torch.tensor([prefix], device=self.model.device)
        tokenizer = self.serializer.tokenizer
        pad = tokenizer.pad_token_id
        generated = self.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=budget,
            do_sample=False,
            num_beams=1,
            eos_token_id=CHUNK_END,
            pad_token_id=tokenizer.eos_token_id if pad is None else pad,
            use_cache=True,
            output_router_logits=False,
            streamer=CallbackTextStreamer(tokenizer, on_text),
        )
        return generated[0, len(prefix) :].tolist()
