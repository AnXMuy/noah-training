"""Trim trailing silence and compress retained silence on the original time grid."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import orjson


class ChunkTime(TypedDict):
    time_begin: float
    time_end: float


class Chunk(TypedDict):
    chunk_id: int
    time: ChunkTime
    content: dict[str, str]
    synthetic_wait: NotRequired[bool]


def inspect_chunks(chunks: list[Chunk], chunk_ms: int) -> dict[str, int]:
    counts: Counter[str] = Counter(chunks=len(chunks))
    previous_stop = 0
    empty_run = 0
    for chunk in chunks:
        start = chunk["chunk_id"]
        stop = round(chunk["time"]["time_end"] * 1000 / chunk_ms)
        if (
            start != previous_stop
            or stop <= start
            or not math.isclose(
                chunk["time"]["time_begin"], start * chunk_ms / 1000, abs_tol=1e-6
            )
            or not math.isclose(
                chunk["time"]["time_end"], stop * chunk_ms / 1000, abs_tol=1e-6
            )
        ):
            raise ValueError("Chunk intervals must form a continuous original grid")
        if any(chunk["content"].values()):
            if stop != start + 1:
                raise ValueError("A voiced chunk must cover exactly one grid interval")
            counts["voiced_chunks"] += 1
            empty_run = 0
        else:
            counts["empty_chunks"] += 1
            empty_run += 1
            counts["maximum_empty_run"] = max(counts["maximum_empty_run"], empty_run)
        previous_stop = stop
    counts["trailing_empty_chunks"] = empty_run
    return dict(counts)


def normalize_chunks(chunks: list[Chunk], chunk_ms: int) -> list[Chunk]:
    retained_stop = len(chunks)
    while retained_stop and not any(chunks[retained_stop - 1]["content"].values()):
        retained_stop -= 1
    normalized = []
    index = 0
    while index < retained_stop:
        chunk = chunks[index]
        if any(chunk["content"].values()):
            normalized.append(chunk)
            index += 1
            continue
        run_stop = index + 1
        while run_stop < retained_stop and not any(
            chunks[run_stop]["content"].values()
        ):
            run_stop += 1
        grid_start = chunk["chunk_id"]
        grid_stop = round(chunks[run_stop - 1]["time"]["time_end"] * 1000 / chunk_ms)
        grid_count = grid_stop - grid_start
        compressed_count = grid_count.bit_length()
        for interval in range(compressed_count):
            start = grid_start + grid_count * interval // compressed_count
            stop = grid_start + grid_count * (interval + 1) // compressed_count
            normalized.append(
                {
                    "chunk_id": start,
                    "time": {
                        "time_begin": round(start * chunk_ms / 1000, 6),
                        "time_end": round(stop * chunk_ms / 1000, 6),
                    },
                    "content": chunk["content"].copy(),
                }
            )
        index = run_stop
    return normalized


def clean_record(
    record: dict[str, object], audio_root: Path
) -> tuple[dict[str, object], dict[str, int]]:
    chunks = cast(list[Chunk], record["chunkwised_content"])
    chunk_ms = cast(int, record["chunk_ms"])
    before = inspect_chunks(chunks, chunk_ms)
    cleaned = normalize_chunks(chunks, chunk_ms)
    after = inspect_chunks(cleaned, chunk_ms)
    if [chunk for chunk in chunks if any(chunk["content"].values())] != [
        chunk for chunk in cleaned if any(chunk["content"].values())
    ]:
        raise ValueError("Silence normalization changed voiced chunks")
    normalized_record = record.copy()
    normalized_record["chunkwised_content"] = cleaned
    blocks = []
    for chunk in cleaned:
        voices = "".join(
            f"<S{int(speaker.removeprefix('person_')) + 1}>{text}"
            for speaker, text in chunk["content"].items()
            if text
        )
        if voices:
            blocks.append(voices)
        else:
            grid_count = round(
                (chunk["time"]["time_end"] - chunk["time"]["time_begin"])
                * 1000
                / chunk_ms
            )
            blocks.append(f"<silence>{grid_count}")
    normalized_record["duplex_text"] = "<chunk>".join(blocks)
    normalized_record["audio_path"] = [
        str((audio_root / path).resolve())
        for path in cast(list[str], record.get("audio_path", []))
    ]
    people = cast(list[dict[str, object]], record["people"])
    normalized_people = []
    for person in people:
        normalized_person = person.copy()
        if "chunk_participation_pct" in person:
            speaker = f"person_{person['people_id']}"
            speaking = sum(bool(chunk["content"][speaker]) for chunk in cleaned)
            normalized_person["chunk_participation_pct"] = (
                100 * speaking / len(cleaned) if cleaned else 0.0
            )
        normalized_people.append(normalized_person)
    normalized_record["people"] = normalized_people
    if not cleaned:
        normalized_record["ready"] = False
        reasons = cast(list[dict[str, object]], record["ready_reasons"])
        normalized_record["ready_reasons"] = reasons + [
            {"code": "empty_after_silence_cleanup"}
        ]
    counts = {
        "records": 1,
        "input_chunks": len(chunks),
        "output_chunks": len(cleaned),
        "voiced_chunks": after.get("voiced_chunks", 0),
        "input_empty_chunks": before.get("empty_chunks", 0),
        "output_empty_chunks": after.get("empty_chunks", 0),
        "trailing_empty_chunks_removed": before["trailing_empty_chunks"],
        "records_with_trailing_silence": int(before["trailing_empty_chunks"] > 0),
        "records_without_voiced_chunks": int(not cleaned),
        "records_changed_chunks": int(chunks != cleaned),
        "maximum_input_empty_run": before.get("maximum_empty_run", 0),
        "maximum_output_empty_run": after.get("maximum_empty_run", 0),
    }
    normalized_record["silence_processing"] = {
        "version": "log2_trim_tail_v1",
        "compression": "floor(log2(original_grid_count)) + 1",
        "trailing_silence": "removed",
        "original_time_len": record["time_len"],
        "training_time_end": cleaned[-1]["time"]["time_end"] if cleaned else 0.0,
        "input_chunks": len(chunks),
        "output_chunks": len(cleaned),
        "trailing_empty_chunks_removed": before["trailing_empty_chunks"],
    }
    return normalized_record, counts


def process_file(source: Path, staging: Path, audio_root: Path) -> dict[str, object]:
    totals: Counter[str] = Counter()
    input_digest = hashlib.sha256()
    output_digest = hashlib.sha256()
    output_path = staging / source.name
    audit_path = staging / f"{source.stem}.audit.jsonl"
    with (
        source.open("rb") as source_stream,
        output_path.open("xb") as output_stream,
        audit_path.open("xb") as audit_stream,
    ):
        for line_number, line in enumerate(source_stream, 1):
            record = cast(dict[str, object], orjson.loads(line))
            normalized, counts = clean_record(record, audio_root)
            encoded = orjson.dumps(normalized, option=orjson.OPT_APPEND_NEWLINE)
            output_stream.write(encoded)
            input_digest.update(line)
            output_digest.update(encoded)
            audit_stream.write(
                orjson.dumps(
                    {"id": record["id"], "source_line": line_number, **counts},
                    option=orjson.OPT_APPEND_NEWLINE,
                )
            )
            for key, value in counts.items():
                if key.startswith("maximum_"):
                    totals[key] = max(totals[key], value)
                else:
                    totals[key] += value
    return {
        "name": source.name,
        "source_bytes": source.stat().st_size,
        "output_bytes": output_path.stat().st_size,
        "source_sha256": input_digest.hexdigest(),
        "output_sha256": output_digest.hexdigest(),
        "counts": dict(totals),
    }


def clean_dataset(source: Path, output: Path, audio_root: Path, workers: int) -> None:
    files = sorted(source.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL files in {source}")
    if (output / "standard").exists():
        raise FileExistsError(output / "standard")
    staging = output / ".silence-cleaning"
    staging.mkdir(parents=True)
    summaries = []
    totals: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(process_file, path, staging, audio_root) for path in files
        ]
        for future in as_completed(futures):
            summary = future.result()
            summaries.append(summary)
            for key, value in cast(dict[str, int], summary["counts"]).items():
                if key.startswith("maximum_"):
                    totals[key] = max(totals[key], value)
                else:
                    totals[key] += value
            print(json.dumps(summary), flush=True)
    audit_directory = output / "silence_audit"
    audit_directory.mkdir()
    for path in staging.glob("*.audit.jsonl"):
        path.rename(audit_directory / path.name)
    report = {
        "version": "log2_trim_tail_v1",
        "source": str(source.resolve()),
        "audio_root": str(audio_root.resolve()),
        "rules": {
            "retained_silence": "floor(log2(original_grid_count)) + 1",
            "trailing_silence": "remove all trailing all-speaker-empty chunks",
            "time_len_and_audio_duration": "preserved original duration",
        },
        "counts": dict(totals),
        "files": sorted(summaries, key=lambda item: str(item["name"])),
    }
    (output / "silence_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(staging, output / "standard")
    print(json.dumps({"total": dict(totals)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    clean_dataset(
        arguments.source,
        arguments.output,
        arguments.audio_root,
        arguments.workers,
    )


if __name__ == "__main__":
    main()
