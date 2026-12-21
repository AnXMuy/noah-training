from collections.abc import Iterator

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset


def dialogue_windows(
    serializer: InterLLMDataset,
    prompt: str,
    chunks: list[dict[str, str]],
    overlap_tokens: int,
    boundaries: list[tuple[int, int]] | None = None,
    include_chunk_range: bool = False,
    encoded_chunks: list[tuple[list[int], list[int]]] | None = None,
) -> Iterator[dict[str, list[int] | int]]:
    prompt_ids = serializer.encode_prompt(prompt)
    capacity = serializer.max_tokens - len(prompt_ids)
    if capacity < 2 or not 0 <= overlap_tokens < serializer.max_tokens:
        raise ValueError(
            "Prompt leaves insufficient space for the window/overlap budget."
        )
    if encoded_chunks is None:
        encoded_chunks = [serializer.encode_chunk(chunk) for chunk in chunks]
    for chunk_index, (chunk_ids, _) in enumerate(encoded_chunks):
        if len(chunk_ids) > capacity:
            raise ValueError(
                f"Chunk {chunk_index} exceeds the available window capacity."
            )
    protected_ranges = []
    for gap_start, next_start in boundaries or []:
        next_end = next(
            (start for start, _ in boundaries if start > next_start), len(chunks)
        )
        response = next(
            (index for index in range(next_start, next_end) if chunks[index]["talk"]),
            None,
        )
        if response is not None:
            protected_tokens = sum(
                len(tokens) for tokens, _ in encoded_chunks[gap_start : response + 1]
            )
            if protected_tokens <= capacity:
                protected_ranges.append((gap_start, response + 1))
    next_chunk = 0
    while next_chunk < len(encoded_chunks):
        new_start_chunk = next_chunk
        start_chunk = next_chunk
        history_tokens = 0
        new_chunk_tokens = len(encoded_chunks[next_chunk][0])
        while start_chunk > 0:
            previous_tokens = len(encoded_chunks[start_chunk - 1][0])
            if (
                history_tokens + previous_tokens > overlap_tokens
                or history_tokens + previous_tokens + new_chunk_tokens > capacity
            ):
                break
            start_chunk -= 1
            history_tokens += previous_tokens
        input_ids = prompt_ids.copy()
        labels = [-100] * len(prompt_ids)
        for chunk_index in range(start_chunk, next_chunk):
            chunk_ids, _ = encoded_chunks[chunk_index]
            input_ids.extend(chunk_ids)
            labels.extend([-100] * len(chunk_ids))
        while next_chunk < len(encoded_chunks):
            protected_stop = next(
                (stop for start, stop in protected_ranges if start == next_chunk), None
            )
            if protected_stop is not None:
                required = sum(
                    len(tokens)
                    for tokens, _ in encoded_chunks[next_chunk:protected_stop]
                )
                if len(input_ids) + required > serializer.max_tokens:
                    if next_chunk > new_start_chunk:
                        break
                    input_ids = prompt_ids.copy()
                    labels = [-100] * len(prompt_ids)
                    start_chunk = next_chunk
            chunk_ids, chunk_labels = encoded_chunks[next_chunk]
            if len(input_ids) + len(chunk_ids) > serializer.max_tokens:
                break
            input_ids.extend(chunk_ids)
            labels.extend(chunk_labels)
            next_chunk += 1
        window = {"input_ids": input_ids, "labels": labels, "lengths": len(input_ids)}
        if include_chunk_range:
            window.update(
                start_chunk=start_chunk,
                new_start_chunk=new_start_chunk,
                stop_chunk=next_chunk,
            )
        yield window
