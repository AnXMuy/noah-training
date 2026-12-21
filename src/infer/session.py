from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Protocol

from src.dataloader.InterLLM_dataloader_1204v0 import (
    DEFAULT_SPECIAL_TOKENS,
    InterLLMDataset,
)
from src.dataloader.prompts import USER_PROMPT, ASSISTANT_PROMPT, render_duplex_prompt
from src.dataloader.special_tokens import ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END


class Generator(Protocol):
    serializer: InterLLMDataset

    def generate(
        self, prefix: list[int], budget: int, on_text: Callable[[str], None]
    ) -> list[int]: ...


@dataclass
class Slice:
    index: int
    listen: str
    talk: str
    state: str
    ids: list[int]
    elapsed_ms: int
    prefix_tokens: int


class Session:
    def __init__(
        self,
        model: Generator,
        budget: int,
        listen_prompt: str = USER_PROMPT,
        talk_prompt: str = ASSISTANT_PROMPT,
    ) -> None:
        self.model = model
        self.prompt = model.serializer.encode_prompt(
            render_duplex_prompt(listen_prompt, talk_prompt)
        )
        if budget <= 0 or len(self.prompt) + budget + 1 > model.serializer.max_tokens:
            raise ValueError(
                "Identity prompts and generation budget exceed the context budget."
            )
        self.budget = budget
        self.history: deque[list[int]] = deque()
        self.history_length = 0
        self.has_dialogue_content = False
        self.index = 0
        self.controls = set(DEFAULT_SPECIAL_TOKENS.values()) | set(
            model.serializer.tokenizer.all_special_ids
        )

    def step(
        self,
        listen: str,
        on_text: Callable[[str], None],
        on_generation_start: Callable[[int], None],
    ) -> Slice:
        started = perf_counter()
        if listen and not self.has_dialogue_content:
            self.history.clear()
            self.history_length = 0
        serializer = self.model.serializer
        chunk, _ = serializer.encode_chunk({"listen": listen, "talk": ""})
        current = chunk[:-1]
        available = (
            serializer.max_tokens - len(self.prompt) - len(current) - self.budget
        )
        if available < 0:
            raise ValueError("Prompt and input exceed the context budget.")
        while self.history_length > available:
            self.history_length -= len(self.history.popleft())
        prefix = (
            self.prompt
            + [token for previous in self.history for token in previous]
            + current
        )
        on_generation_start(len(prefix))
        output = self.model.generate(prefix, self.budget, on_text)
        state = "invalid"
        if output == [CHUNK_END]:
            state = "silent"
        elif (
            output[:1] == [ASSISTANT_BEGIN]
            and output[-2:] == [ASSISTANT_END, CHUNK_END]
            and not self.controls.intersection(output[1:-2])
        ):
            state = "speaking"
        text = serializer.tokenizer.decode(
            [token for token in output if token not in self.controls]
        )
        completed = current + output
        if output[-1:] != [CHUNK_END]:
            completed.append(CHUNK_END)
        self.history.append(completed)
        self.history_length += len(completed)
        self.has_dialogue_content = (
            self.has_dialogue_content or bool(listen) or output != [CHUNK_END]
        )
        self.index += 1
        return Slice(
            self.index,
            listen,
            text,
            state,
            output,
            round((perf_counter() - started) * 1000),
            len(prefix),
        )
