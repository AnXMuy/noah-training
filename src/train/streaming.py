import json
import shutil
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from accelerate.utils import merge_fsdp_weights
from swift.model import get_model_processor

from src.dataloader.InterLLM_dataloader_1204v0 import (
    DEFAULT_SPECIAL_TOKENS,
    InterLLMDataset,
)
from src.dataloader.special_tokens import ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END
from src.dataloader.utils.funcs_load_data import make_speaker_sample
from src.train.objective import decision_scores

if TYPE_CHECKING:
    from swift.utils import Processor
    from transformers import PreTrainedModel


@dataclass
class StreamingCase:
    dialogue_id: str
    people_id: int
    chunks: list[dict[str, str]]
    prompt: str


def load_streaming_model(
    model_path: Path, base_model: Path, merged_model: Path
) -> tuple["PreTrainedModel", "Processor"]:
    sharded_weights = model_path / "pytorch_model_fsdp_0"
    if (sharded_weights / ".metadata").exists():
        merge_fsdp_weights(str(sharded_weights), str(merged_model))
        for directory in (base_model, model_path):
            for path in directory.iterdir():
                if path.is_file() and (
                    path.name
                    in {
                        "config.json",
                        "generation_config.json",
                        "vocab.json",
                        "tiktoken.model",
                        "merges.txt",
                        "added_tokens.json",
                        "special_tokens_map.json",
                        "preprocessor_config.json",
                        "processor_config.json",
                        "video_preprocessor_config.json",
                    }
                    or path.name.startswith(("tokenizer", "chat_template"))
                    or path.suffix == ".py"
                ):
                    shutil.copy2(path, merged_model / path.name)
        model_path = merged_model
    model, processor = get_model_processor(
        str(model_path),
        model_type="qwen4_moe",
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_impl="sdpa",
        download_model=False,
    )
    model.eval()
    return model, processor


def evaluate_streaming(
    model_path: Path,
    base_model: Path,
    source: Path,
    split_manifest: Path,
    output: Path,
    sample_limit: int,
    chunk_limit: int,
    max_tokens: int,
    max_new_tokens: int,
) -> None:
    if min(sample_limit, chunk_limit, max_tokens, max_new_tokens) <= 0:
        raise ValueError("Evaluation limits must be positive.")
    validation_ids = json.loads(split_manifest.read_text())["validation_ids"]
    selected_ids = set(sorted(validation_ids)[:sample_limit])
    cases = []
    for path in sorted(source.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record["id"] not in selected_ids or not record["ready"]:
                    continue
                for person in record["people"]:
                    if person["trained"]:
                        sample = make_speaker_sample(
                            record, person, record.get("audio_path", [])
                        )
                        cases.append(
                            StreamingCase(
                                record["id"],
                                person["people_id"],
                                sample["chunks"][:chunk_limit],
                                sample["prompt"],
                            )
                        )
    cases = sorted(cases, key=lambda case: (case.dialogue_id, case.people_id))[
        :sample_limit
    ]
    if not cases or not any(case.chunks for case in cases):
        raise ValueError("No eligible validation speakers found.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "selection.json").write_text(
        json.dumps(
            {
                "model": str(model_path.resolve()),
                "split_manifest": str(split_manifest.resolve()),
                "max_tokens": max_tokens,
                "max_new_tokens": max_new_tokens,
                "chunk_limit": chunk_limit,
                "samples": [
                    {"id": case.dialogue_id, "people_id": case.people_id}
                    for case in cases
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    model, processor = load_streaming_model(
        model_path, base_model, output / "merged_model"
    )
    serializer = InterLLMDataset(
        [], tokenizer=processor.tokenizer, max_tokens=max_tokens
    )
    control_ids = set(DEFAULT_SPECIAL_TOKENS.values()) | set(
        processor.tokenizer.all_special_ids
    )
    counts = {
        name: [[0.0] * 3 for _ in range(2)]
        for name in ("all", "overlap", "listening", "silence", "speech_onset")
    }
    generated_token_count = 0
    generation_seconds = 0.0
    latencies = []
    invalid_chunks = 0
    total_chunks = 0
    with (output / "chunks.jsonl").open(
        "w", encoding="utf-8"
    ) as stream, torch.inference_mode():
        for case in cases:
            prompt_ids = serializer.encode_prompt(case.prompt)
            history: deque[list[int]] = deque()
            history_tokens = 0
            was_speaking = False
            for chunk_index, chunk in enumerate(case.chunks):
                encoded_input, _ = serializer.encode_chunk(
                    {"listen": chunk["listen"], "talk": ""}
                )
                current_input = encoded_input[:-1]
                required = len(prompt_ids) + len(current_input) + max_new_tokens
                if required > max_tokens:
                    raise ValueError(
                        f"{case.dialogue_id}/{chunk_index}: input and output budget exceed context."
                    )
                while history_tokens + required > max_tokens:
                    history_tokens -= len(history.popleft())
                prefix = [
                    *prompt_ids,
                    *(token for previous in history for token in previous),
                    *current_input,
                ]
                input_ids = torch.tensor([prefix], device=model.device)
                torch.cuda.synchronize()
                started = time.perf_counter()
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    eos_token_id=CHUNK_END,
                    pad_token_id=processor.tokenizer.pad_token_id
                    or processor.tokenizer.eos_token_id,
                    use_cache=True,
                    output_router_logits=False,
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                output_ids = generated[0, len(prefix) :].tolist()
                is_speaking = bool(chunk["talk"])
                if output_ids[0] == CHUNK_END:
                    predicted = 0
                elif output_ids[0] == ASSISTANT_BEGIN:
                    predicted = 1
                else:
                    predicted = 2
                valid_silence = output_ids == [CHUNK_END]
                valid_speech = (
                    len(output_ids) >= 3
                    and output_ids[0] == ASSISTANT_BEGIN
                    and output_ids[-2:] == [ASSISTANT_END, CHUNK_END]
                    and not any(token in control_ids for token in output_ids[1:-2])
                )
                scenarios = ["all"]
                if chunk["listen"] and is_speaking:
                    scenarios.append("overlap")
                elif chunk["listen"]:
                    scenarios.append("listening")
                elif not is_speaking:
                    scenarios.append("silence")
                if is_speaking and not was_speaking:
                    scenarios.append("speech_onset")
                for scenario in scenarios:
                    counts[scenario][int(is_speaking)][predicted] += 1
                was_speaking = is_speaking
                invalid_chunks += int(not (valid_silence or valid_speech))
                total_chunks += 1
                generated_token_count += len(output_ids)
                generation_seconds += elapsed
                latencies.append(elapsed)
                stream.write(
                    json.dumps(
                        {
                            "id": case.dialogue_id,
                            "people_id": case.people_id,
                            "chunk_index": chunk_index,
                            "listen": chunk["listen"],
                            "reference": chunk["talk"],
                            "output_ids": output_ids,
                            "output_text": processor.tokenizer.decode(
                                output_ids, skip_special_tokens=False
                            ),
                            "valid_structure": valid_silence or valid_speech,
                            "forced_chunk_end": output_ids[-1] != CHUNK_END,
                            "generation_seconds": elapsed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if output_ids[-1] != CHUNK_END:
                    output_ids.append(CHUNK_END)
                history.append(current_input + output_ids)
                history_tokens += len(history[-1])
    latencies.sort()
    report = {
        "samples": len(cases),
        "chunks": total_chunks,
        "invalid_structure_rate": invalid_chunks / max(total_chunks, 1),
        "generated_tokens": generated_token_count,
        "generation_seconds": generation_seconds,
        "generated_tokens_per_second": generated_token_count
        / max(generation_seconds, 1e-12),
        "chunk_latency_mean_seconds": generation_seconds / max(total_chunks, 1),
        "chunk_latency_p95_seconds": latencies[
            min(int(len(latencies) * 0.95), len(latencies) - 1)
        ],
        "decisions": {name: decision_scores(matrix) for name, matrix in counts.items()},
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
