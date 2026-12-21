import argparse
import hashlib
import importlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import TypedDict, cast

preprocessing = importlib.import_module("data_process.1204_zhifei.process_item")


class AudioTrack(TypedDict):
    audio: str


class AlignedRecord(TypedDict):
    id: str
    record_id: str
    dataset: str
    data_path: str
    audio_tracks: list[AudioTrack]
    speaker_map: dict[str, str]
    num_person: int
    language: str
    time_len: float
    sub_class: str


class WordRecord(TypedDict):
    record_id: str
    timestamp_unit: str
    speakers: list[dict[str, object]]


def convert_record(
    source: AlignedRecord,
    timestamps: WordRecord,
    category: str,
    output: Path,
    endpoint: str,
    model: str,
) -> Path:
    record_id = source["id"]
    if timestamps["timestamp_unit"] != "seconds":
        raise ValueError(f"{record_id}: timestamps must use seconds")
    speaker_ids = [
        source["speaker_map"][f"person_{i}"] for i in range(source["num_person"])
    ]
    timestamp_ids = [
        cast(str, speaker["speaker_id"]) for speaker in timestamps["speakers"]
    ]
    if not set(speaker_ids).issubset(timestamp_ids) or len(set(speaker_ids)) != len(
        speaker_ids
    ):
        raise ValueError(f"{record_id}: inconsistent speaker mapping")
    if len(set(timestamp_ids)) != len(timestamp_ids):
        raise ValueError(f"{record_id}: duplicate timestamp speaker ID")
    speaker_ids = list(dict.fromkeys(speaker_ids + timestamp_ids))
    speaker_map = {
        f"person_{index}": speaker_id for index, speaker_id in enumerate(speaker_ids)
    }
    audio_paths = list(
        dict.fromkeys(track["audio"] for track in source["audio_tracks"])
    )
    for audio_path in audio_paths:
        if not Path(audio_path).is_file():
            raise FileNotFoundError(f"{record_id}: {audio_path}")
    meta = {
        "data_id": record_id,
        "word_timestamps": timestamps,
        "speaker_lanes": [{"speaker_id": speaker_id} for speaker_id in speaker_ids],
        "timeline_seconds": source["time_len"],
        "language": {"CN": "zh", "EN": "en"}.get(
            source["language"], source["language"].lower()
        ),
        "category": category,
        "subcategory": source["sub_class"],
        "source": source["dataset"],
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            [meta, audio_paths, source["data_path"], model, preprocessing.VERSION],
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    cache_path = (
        output
        / "annotations"
        / source["dataset"]
        / (hashlib.sha256(record_id.encode()).hexdigest() + ".json")
    )
    if cache_path.exists():
        cached = json.loads(cache_path.read_bytes())
        if cached.get("conversion_fingerprint") == fingerprint:
            return cache_path
    row, people = preprocessing.prepare(meta, Path(source["data_path"]).parent)
    row["audio_path"] = audio_paths
    row["source_dataset"] = source["dataset"]
    row["source_record_id"] = source["record_id"]
    row["speaker_map"] = speaker_map
    if speaker_map != source["speaker_map"]:
        row["source_speaker_map"] = source["speaker_map"]
    row["conversion_fingerprint"] = fingerprint
    preprocessing.annotate(row, people, endpoint, model)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    preprocessing.atomic_write(
        cache_path,
        [json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"],
    )
    return cache_path


def convert_dataset(
    source_root: Path,
    output: Path,
    endpoint: str,
    model: str,
    workers: int,
    limit: int,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    standard = output / ("preview" if limit else "standard")
    standard.mkdir(exist_ok=True)
    summary: dict[str, object] = {}
    for folder in sorted(source_root.iterdir()):
        source_path = folder / "duplex-320.jsonl"
        if not source_path.is_file():
            continue
        word_records: dict[str, WordRecord] = {}
        with (folder / "word_timestamps.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                timestamps = cast(WordRecord, json.loads(line))
                key = timestamps["record_id"]
                if key in word_records:
                    raise ValueError(f"{folder.name}: duplicate timestamp ID {key}")
                word_records[key] = timestamps
        counts: Counter[str] = Counter()
        seen: set[str] = set()
        pending: dict[Future[Path], str] = {}
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            source_path.open(encoding="utf-8") as stream,
            tempfile.TemporaryDirectory(dir=standard) as staging,
            (Path(staging) / "records.jsonl").open("wb") as aggregate,
        ):
            exhausted = False
            while pending or not exhausted:
                while not exhausted and len(pending) < workers:
                    line = next(stream, None)
                    if line is None or (limit and len(seen) >= limit):
                        exhausted = True
                        break
                    source = cast(AlignedRecord, json.loads(line))
                    if source["record_id"] in seen:
                        raise ValueError(
                            f"{folder.name}: duplicate dialogue ID {source['record_id']}"
                        )
                    if source["dataset"] != folder.name:
                        raise ValueError(f"{folder.name}: inconsistent source dataset")
                    seen.add(source["record_id"])
                    timestamps = word_records.pop(source["record_id"])
                    category = json.loads(line)["class"]
                    future = pool.submit(
                        convert_record,
                        source,
                        timestamps,
                        category,
                        output,
                        endpoint,
                        model,
                    )
                    pending[future] = source["id"]
                if not pending:
                    break
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    record_id = pending.pop(future)
                    try:
                        cache_path = future.result()
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        KeyError,
                        TypeError,
                    ) as exc:
                        counts["failed"] += 1
                        print(f"Failed {record_id}: {exc}", flush=True)
                        continue
                    line_bytes = cache_path.read_bytes()
                    converted = json.loads(line_bytes)
                    aggregate.write(line_bytes)
                    counts["records"] += 1
                    counts["ready"] += int(converted["ready"])
                    counts["trained_speakers"] += sum(
                        int(person["trained"] and converted["ready"])
                        for person in converted["people"]
                    )
                    counts.update(
                        reason["code"] for reason in converted["ready_reasons"]
                    )
                    if counts["records"] % 100 == 0:
                        print(f"{folder.name}: {dict(counts)}", flush=True)
            if counts["failed"] or (word_records and not limit):
                raise RuntimeError(
                    f"{folder.name}: failed={counts['failed']}, unmatched={len(word_records)}. Rerun to reuse completed annotations."
                )
            aggregate.close()
            os.replace(aggregate.name, standard / f"{folder.name}.jsonl")
        summary[folder.name] = dict(counts)
        preprocessing.atomic_write(
            output / ("preview_summary.json" if limit else "summary.json"),
            [json.dumps(summary, ensure_ascii=False, indent=2).encode() + b"\n"],
        )
        print(f"Completed {folder.name}: {dict(counts)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert aligned dialogue datasets using existing annotation rules."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="gemma4-31B-it")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Preview records per source; zero converts all records.",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0:
        parser.error("workers must be positive and limit must be nonnegative")
    convert_dataset(
        args.source,
        args.output,
        args.endpoint.rstrip("/"),
        args.model,
        args.workers,
        args.limit,
    )


if __name__ == "__main__":
    main()
