"""Materialize bounded random waits on a synthetic text training timeline."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import zip_longest
from pathlib import Path
from typing import cast

import orjson

from src.data_processing.silence import Chunk, inspect_chunks


def augment_record(record: dict[str, object], seed: int) -> dict[str, object]:
    if "wait_augmentation" in record:
        raise ValueError("The record already contains materialized random waits")
    chunks = cast(list[Chunk], record["chunkwised_content"])
    chunk_ms = cast(int, record["chunk_ms"])
    inspect_chunks(chunks, chunk_ms)
    people = cast(list[dict[str, object]], record["people"])
    previous_speakers: tuple[str, ...] = ()
    generator = random.Random(
        int.from_bytes(
            hashlib.sha256(f"wait-turn-v2/{seed}/{record['id']}".encode()).digest(),
            "big",
        )
    )
    augmented: list[Chunk] = []
    inserted = 0
    boundaries = 0
    for chunk in chunks:
        voices = chunk["content"]
        current_speakers = tuple(name for name, text in voices.items() if text)
        should_wait = (
            len(previous_speakers) == 1
            and len(current_speakers) == 1
            and previous_speakers != current_speakers
        )
        grid_start = chunk["chunk_id"]
        if should_wait:
            boundaries += 1
            for _ in range(generator.randint(1, 3)):
                start = grid_start + inserted
                augmented.append(
                    {
                        "chunk_id": start,
                        "time": {
                            "time_begin": round(start * chunk_ms / 1000, 6),
                            "time_end": round((start + 1) * chunk_ms / 1000, 6),
                        },
                        "content": {speaker: "" for speaker in chunks[0]["content"]},
                        "synthetic_wait": True,
                    }
                )
                inserted += 1
        shifted = chunk.copy()
        shifted["chunk_id"] = chunk["chunk_id"] + inserted
        shifted["time"] = {
            name: round(value + inserted * chunk_ms / 1000, 6)
            for name, value in chunk["time"].items()
        }
        augmented.append(shifted)
        if current_speakers:
            previous_speakers = current_speakers
    output = record.copy()
    output["chunkwised_content"] = augmented
    output_people = []
    for person in people:
        updated_person = person.copy()
        if "chunk_participation_pct" in person:
            speaking = sum(
                bool(chunk["content"][f"person_{person['people_id']}"])
                for chunk in chunks
            )
            updated_person["chunk_participation_pct"] = (
                100 * speaking / len(augmented) if augmented else 0.0
            )
        output_people.append(updated_person)
    output["people"] = output_people
    blocks = []
    for chunk in augmented:
        voices_text = "".join(
            f"<S{int(speaker.removeprefix('person_')) + 1}>{text}"
            for speaker, text in chunk["content"].items()
            if text
        )
        if voices_text:
            blocks.append(voices_text)
        else:
            count = round(
                (chunk["time"]["time_end"] - chunk["time"]["time_begin"])
                * 1000
                / chunk_ms
            )
            blocks.append(f"<silence>{count}")
    output["duplex_text"] = "<chunk>".join(blocks)
    training_end = augmented[-1]["time"]["time_end"] if augmented else 0.0
    if "silence_processing" in record:
        cleanup = cast(dict[str, object], record["silence_processing"]).copy()
        cleanup["training_time_end"] = training_end
        output["silence_processing"] = cleanup
    output["wait_augmentation"] = {
        "version": "speaker_turn_wait_1_3_v2",
        "seed": seed,
        "minimum_chunks": 1,
        "maximum_chunks": 3,
        "inserted_chunks": inserted,
        "boundaries": boundaries,
        "timeline": "synthetic_text",
        "source_training_time_end": chunks[-1]["time"]["time_end"] if chunks else 0.0,
        "training_time_end": training_end,
    }
    return output


def process_file(source: Path, destination: Path, seed: int) -> dict[str, object]:
    totals: Counter[str] = Counter()
    input_digest = hashlib.sha256()
    output_digest = hashlib.sha256()
    with source.open("rb") as original, destination.open("xb") as output:
        for line in original:
            record = orjson.loads(line)
            augmented = augment_record(record, seed)
            encoded = orjson.dumps(augmented, option=orjson.OPT_APPEND_NEWLINE)
            output.write(encoded)
            input_digest.update(line)
            output_digest.update(encoded)
            metadata = augmented["wait_augmentation"]
            totals.update(
                records=1,
                input_chunks=len(record["chunkwised_content"]),
                output_chunks=len(augmented["chunkwised_content"]),
                inserted_chunks=metadata["inserted_chunks"],
                boundaries=metadata["boundaries"],
                changed_records=int(metadata["inserted_chunks"] > 0),
            )
            totals[
                f"records_with_{sum(bool(person['trained']) for person in record['people'])}_trained_people"
            ] += 1
    with source.open("rb") as original, destination.open("rb") as output:
        for source_line, output_line in zip_longest(original, output):
            if source_line is None or output_line is None:
                raise ValueError("Random wait processing changed the record count")
            record = orjson.loads(source_line)
            augmented = orjson.loads(output_line)
            chunk_ms = record["chunk_ms"]
            inspect_chunks(augmented["chunkwised_content"], chunk_ms)
            restored = []
            inserted = 0
            pending_wait = 0
            previous_speakers: tuple[str, ...] = ()
            verified_boundaries = 0
            for chunk in augmented["chunkwised_content"]:
                if chunk.get("synthetic_wait", False):
                    if any(chunk["content"].values()):
                        raise ValueError("A synthetic wait contains speech")
                    inserted += 1
                    pending_wait += 1
                    continue
                current_speakers = tuple(
                    name for name, text in chunk["content"].items() if text
                )
                is_switch = (
                    len(previous_speakers) == 1
                    and len(current_speakers) == 1
                    and previous_speakers != current_speakers
                )
                if is_switch:
                    if not 1 <= pending_wait <= 3:
                        raise ValueError(
                            "A speaker change must have one wait of 1 to 3 chunks"
                        )
                    verified_boundaries += 1
                elif pending_wait:
                    raise ValueError("Synthetic waits occur outside a speaker change")
                pending_wait = 0
                if current_speakers:
                    previous_speakers = current_speakers
                recovered = chunk.copy()
                recovered["chunk_id"] -= inserted
                recovered["time"] = {
                    name: round(value - inserted * chunk_ms / 1000, 6)
                    for name, value in chunk["time"].items()
                }
                restored.append(recovered)
            if pending_wait:
                raise ValueError("Synthetic waits occur after the final turn")
            if verified_boundaries != augmented["wait_augmentation"]["boundaries"]:
                raise ValueError("Speaker change count differs from the metadata")
            if restored != record["chunkwised_content"]:
                raise ValueError(
                    "Random waits changed existing chunks or their source timeline"
                )
            for name, value in record.items():
                if name in (
                    "chunkwised_content",
                    "duplex_text",
                    "people",
                    "silence_processing",
                ):
                    continue
                if augmented[name] != value:
                    raise ValueError(f"Random waits changed preserved field {name}")
            for before, after in zip(
                record["people"], augmented["people"], strict=True
            ):
                if {
                    key: value
                    for key, value in before.items()
                    if key != "chunk_participation_pct"
                } != {
                    key: value
                    for key, value in after.items()
                    if key != "chunk_participation_pct"
                }:
                    raise ValueError("Random waits changed speaker annotations")
            if inserted != augmented["wait_augmentation"]["inserted_chunks"]:
                raise ValueError("Inserted wait count differs from the record metadata")
            totals["verified_records"] += 1
    return {
        "file": source.name,
        "source_sha256": input_digest.hexdigest(),
        "output_sha256": output_digest.hexdigest(),
        "counts": dict(totals),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace standard JSONL with random-wait augmented records."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1205)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--category",
        action="append",
        help="Augment only category__*.jsonl files. Repeat for multiple categories.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    root = args.data_root.resolve()
    source = root / "standard"
    backup = root / "standard_before_wait_v2"
    staging = root / ".standard_wait_v2_staging"
    report_path = root / "wait_augmentation_audit.json"
    if backup.exists() or staging.exists() or report_path.exists():
        raise FileExistsError(
            "Random wait output or backup already exists. Inspect it before rerunning."
        )
    paths = sorted(source.glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No standard JSONL found in {source}")
    selected = [
        path
        for path in paths
        if not args.category or path.stem.split("__", 1)[0] in args.category
    ]
    if args.category:
        missing = set(args.category) - {
            path.stem.split("__", 1)[0] for path in selected
        }
        if missing:
            raise ValueError(
                f"No standard JSONL files for categories {sorted(missing)}"
            )
    staging.mkdir()
    preserved = []
    for path in paths:
        if path in selected:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        os.link(path, staging / path.name)
        preserved.append({"file": path.name, "sha256": digest.hexdigest()})
    reports = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(selected))) as executor:
        futures = {
            executor.submit(process_file, path, staging / path.name, args.seed): path
            for path in selected
        }
        for future in as_completed(futures):
            report = future.result()
            reports.append(report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
    totals: Counter[str] = Counter()
    for report in reports:
        totals.update(report["counts"])
    report = {
        "version": "speaker_turn_wait_1_3_v2",
        "seed": args.seed,
        "categories": sorted(args.category) if args.category else None,
        "preserved_files": preserved,
        "source_backup": str(backup),
        "output": str(source),
        "verified": True,
        "counts": dict(totals),
        "files": sorted(reports, key=lambda item: item["file"]),
    }
    (staging / "wait_augmentation_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    os.rename(source, backup)
    os.rename(staging, source)
    os.replace(source / "wait_augmentation_audit.json", report_path)
    print(json.dumps({"verified": True, "counts": dict(totals)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
