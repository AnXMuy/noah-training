import argparse
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path


def capture_snapshot(source: Path, output: Path) -> None:
    source_files = sorted(source.glob("*.jsonl"))
    if not source_files:
        raise FileNotFoundError(f"No JSONL files found in {source}")
    if output.exists():
        raise FileExistsError(f"Snapshot already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        opened_sources = [
            (path, stack.enter_context(path.open("rb"))) for path in source_files
        ]
        captured_files = [
            (path, stream, os.fstat(stream.fileno()).st_size)
            for path, stream in opened_sources
        ]
        captured_at = datetime.now(timezone.utc).isoformat()
        staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}-"))
        try:
            standard = staging / "standard"
            standard.mkdir()
            manifest_files = []
            seen_ids: set[str] = set()
            for source_path, source_stream, captured_size in captured_files:
                destination = standard / source_path.name
                remaining = captured_size
                with destination.open("wb") as target:
                    while remaining:
                        block = source_stream.read(min(8 * 1024 * 1024, remaining))
                        if not block:
                            raise RuntimeError(
                                f"Source was truncated while snapshotting {source_path}"
                            )
                        target.write(block)
                        remaining -= len(block)
                    target.flush()
                    os.fsync(target.fileno())

                with destination.open("rb+") as target:
                    target.seek(0, os.SEEK_END)
                    copied_size = target.tell()
                    if copied_size:
                        target.seek(-1, os.SEEK_END)
                        has_final_newline = target.read(1) == b"\n"
                    else:
                        has_final_newline = True
                    if not has_final_newline:
                        position = copied_size
                        while position:
                            block_size = min(1024 * 1024, position)
                            position -= block_size
                            target.seek(position)
                            block = target.read(block_size)
                            newline = block.rfind(b"\n")
                            if newline >= 0:
                                target.truncate(position + newline + 1)
                                break
                        else:
                            target.truncate(0)
                    target.flush()
                    os.fsync(target.fileno())

                digest = hashlib.sha256()
                line_count = 0
                ready_count = 0
                with destination.open("rb") as snapshot_stream:
                    for line_number, line in enumerate(snapshot_stream, start=1):
                        record = json.loads(line)
                        if not isinstance(record.get("id"), str):
                            raise ValueError(
                                f"Missing string id in {destination}:{line_number}"
                            )
                        if record["id"] in seen_ids:
                            raise ValueError(f"Duplicate dialogue ID {record['id']}")
                        seen_ids.add(record["id"])
                        if not isinstance(record.get("ready"), bool):
                            raise ValueError(
                                f"Missing boolean ready in {destination}:{line_number}"
                            )
                        if not isinstance(record.get("people"), list) or not isinstance(
                            record.get("chunkwised_content"), list
                        ):
                            raise ValueError(
                                f"Invalid chunkwise record in {destination}:{line_number}"
                            )
                        digest.update(line)
                        line_count += 1
                        ready_count += int(record["ready"])
                final_size = destination.stat().st_size
                manifest_files.append(
                    {
                        "name": source_path.name,
                        "source_size_at_capture": captured_size,
                        "snapshot_size": final_size,
                        "discarded_incomplete_tail_bytes": captured_size - final_size,
                        "records": line_count,
                        "ready_records": ready_count,
                        "sha256": digest.hexdigest(),
                    }
                )
                print(
                    f"Captured {source_path.name}: {line_count} records, "
                    f"{final_size} bytes",
                    flush=True,
                )

            manifest = {
                "dataset_name": output.parent.name,
                "snapshot_id": output.name.removeprefix("snapshot_"),
                "captured_at_utc": captured_at,
                "source": str(source.resolve()),
                "record_count": len(seen_ids),
                "files": manifest_files,
            }
            (staging / "snapshot_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            os.replace(staging, output)
        except BaseException:
            shutil.rmtree(staging)
            raise


def verify_snapshot(snapshot: Path) -> None:
    manifest_path = snapshot / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_files = {entry["name"]: entry for entry in manifest["files"]}
    actual_files = {path.name: path for path in (snapshot / "standard").glob("*.jsonl")}
    if actual_files.keys() != expected_files.keys():
        raise ValueError(f"Snapshot file list differs from manifest: {snapshot}")
    for name, path in actual_files.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        entry = expected_files[name]
        if (
            path.stat().st_size != entry["snapshot_size"]
            or digest.hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"Snapshot file differs from manifest: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture or verify a JSONL snapshot.")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("create")
    capture.add_argument("--source", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "create":
        capture_snapshot(args.source, args.output)
    else:
        verify_snapshot(args.snapshot)


if __name__ == "__main__":
    main()
