import argparse
import hashlib
import random
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import orjson

from src.data_processing.balance import Record, validate_record
from src.data_processing.identities import normalize_identities


def scan_source(filename: str) -> tuple[Record, list[str]]:
    path = Path(filename)
    digest = hashlib.sha256()
    dialogue_ids: list[str] = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            record = orjson.loads(line)
            validate_record(record)
            dialogue_ids.append(record["id"])
    return {
        "path": filename,
        "category": path.parts[-4],
        "subcategory": path.parts[-3],
        "sha256": digest.hexdigest(),
        "counts": {"records": len(dialogue_ids)},
    }, dialogue_ids


def extract_category(arguments: tuple[str, list[Record], int, int, str]) -> Record:
    category, entries, target, seed, destination = arguments
    by_subcategory: dict[str, list[Record]] = defaultdict(list)
    for entry in entries:
        by_subcategory[entry["subcategory"]].append(entry)
    seen_source: dict[str, str] = {}
    for entry in entries:
        kept_lines: list[int] = []
        source_digest = hashlib.sha256()
        source_count = 0
        with Path(entry["path"]).open("rb") as stream:
            for source_count, line in enumerate(stream, start=1):
                source_digest.update(line)
                record = orjson.loads(line)
                canonical = hashlib.sha256(
                    orjson.dumps(record, option=orjson.OPT_SORT_KEYS)
                ).hexdigest()
                dialogue_id = record["id"]
                if dialogue_id in seen_source:
                    if seen_source[dialogue_id] != canonical:
                        raise ValueError(f"Conflicting source ID: {dialogue_id}")
                    continue
                seen_source[dialogue_id] = canonical
                kept_lines.append(source_count)
        if (
            source_count != entry["counts"]["records"]
            or source_digest.hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"Source differs from audit: {entry['path']}")
        entry["kept_lines"] = kept_lines
    available = {
        name: sum(len(entry["kept_lines"]) for entry in files)
        for name, files in by_subcategory.items()
    }
    total = sum(available.values())
    if not total:
        raise ValueError(f"Empty category: {category}")
    quotas = {name: count * target // total for name, count in available.items()}
    remainder_order = sorted(
        available, key=lambda name: (-(available[name] * target % total), name)
    )
    for name in remainder_order[: target - sum(quotas.values())]:
        quotas[name] += 1
    output = Path(destination) / "standard" / f"{category}.jsonl"
    digest = hashlib.sha256()
    selected_ids: set[str] = set()
    with output.open("xb") as stream:
        for subcategory, files in sorted(by_subcategory.items()):
            generator = random.Random(f"{seed}/{category}/{subcategory}")
            full_copies, remainder = divmod(quotas[subcategory], available[subcategory])
            extra_indices = set(
                generator.sample(range(available[subcategory]), remainder)
            )
            position = 0
            for entry in files:
                source_digest = hashlib.sha256()
                source_count = 0
                kept_lines = set(entry["kept_lines"])
                with Path(entry["path"]).open("rb") as source_stream:
                    for source_line, line in enumerate(source_stream, start=1):
                        source_digest.update(line)
                        source_count += 1
                        if source_line not in kept_lines:
                            continue
                        copies = full_copies + int(position in extra_indices)
                        position += 1
                        if copies == 0:
                            continue
                        record = orjson.loads(line)
                        provenance = {
                            "source_file": entry["path"],
                            "source_line": source_line,
                            "source_record_sha256": hashlib.sha256(line).hexdigest(),
                            "source_class": record["class"],
                            "source_sub_class": record["sub_class"],
                            "source_annotation_version": record["annotation_version"],
                            "conversion_version": "balanced_category_jsonl_v2",
                        }
                        record["balance_provenance"] = provenance
                        record["class"] = category
                        record["sub_class"] = subcategory
                        if type(record["annotation_version"]) is not int:
                            record["annotation_version"] = 1
                        for person in record["people"]:
                            texts = [
                                chunk["content"][f"person_{person['people_id']}"]
                                for chunk in record["chunkwised_content"]
                            ]
                            if "words" not in person:
                                person["words"] = len(
                                    re.findall(
                                        r"[\u3400-\u9fff]|[^\W_]+", "".join(texts)
                                    )
                                )
                                person["words_count_method"] = (
                                    "unicode_lexical_units_without_timestamps_v1"
                                )
                            if "chunk_participation_pct" not in person:
                                person["chunk_participation_pct"] = (
                                    100 * sum(bool(text) for text in texts) / len(texts)
                                )
                        if category != "roleplay":
                            record = normalize_identities(record)
                        validate_record(record)
                        original_id = record["id"]
                        record["split_group_id"] = record.get(
                            "split_group_id", original_id
                        )
                        for copy_index in range(copies):
                            record["id"] = (
                                original_id
                                if copy_index == 0
                                else f"{original_id}__replica_{copy_index}"
                            )
                            record["replication"] = {
                                "original_id": original_id,
                                "copy_index": copy_index,
                                "copies": copies,
                            }
                            if record["id"] in selected_ids:
                                raise ValueError(
                                    f"Duplicate selected ID: {record['id']}"
                                )
                            selected_ids.add(record["id"])
                            encoded = orjson.dumps(record) + b"\n"
                            stream.write(encoded)
                            digest.update(encoded)
                if (
                    source_count != entry["counts"]["records"]
                    or source_digest.hexdigest() != entry["sha256"]
                ):
                    raise ValueError(
                        f"Source changed during extraction: {entry['path']}"
                    )
    if len(selected_ids) != target:
        raise ValueError(f"Category quota mismatch: {category}")
    return {
        "category": category,
        "available": sum(available.values()),
        "selected": target,
        "source_duplicates_removed": sum(
            entry["counts"]["records"] for entry in entries
        )
        - total,
        "subcategories": {
            name: {"available": count, "selected": quotas[name]}
            for name, count in available.items()
        },
        "file": f"standard/{category}.jsonl",
        "sha256": digest.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Balance categories with proportional subcategories into one JSONL each."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path)
    parser.add_argument("--target-per-category", type=int, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1205)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if args.workers < 1:
        raise ValueError("Workers must be positive.")
    if args.source_audit is None:
        paths = sorted(args.source.glob("*/*/submit/*.jsonl"))
        entries = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for entry, dialogue_ids in pool.map(scan_source, map(str, paths)):
                entries.append(entry)
    else:
        entries = orjson.loads(args.source_audit.read_bytes())["files"]
        for entry in entries:
            if any(name.startswith("invalid_") for name in entry["counts"]):
                raise ValueError("Source audit failed.")
        paths = sorted(args.source.glob("*/*/submit/*.jsonl"))
        if sorted(str(path) for path in paths) != sorted(
            entry["path"] for entry in entries
        ):
            raise ValueError("Audit files differ from the source directory.")
    by_category: dict[str, list[Record]] = defaultdict(list)
    for entry in entries:
        by_category[entry["category"]].append(entry)
    if not by_category:
        raise ValueError("No source categories found.")
    totals = {
        category: sum(entry["counts"]["records"] for entry in files)
        for category, files in by_category.items()
    }
    target = args.target_per_category
    if target <= 0:
        raise ValueError("Source categories must be nonempty.")
    with tempfile.TemporaryDirectory(
        dir=args.output.parent, prefix=f".{args.output.name}-"
    ) as temporary:
        staging = Path(temporary) / args.output.name
        (staging / "standard").mkdir(parents=True)
        jobs = [
            (category, entries, target, args.seed, str(staging))
            for category, entries in sorted(by_category.items())
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            summaries = list(pool.map(extract_category, jobs))
        seen = set()
        for path in sorted((staging / "standard").glob("*.jsonl")):
            with path.open("rb") as stream:
                for line in stream:
                    record = orjson.loads(line)
                    validate_record(record)
                    if record["id"] in seen:
                        raise ValueError("Cross-category duplicate dialogue ID.")
                    seen.add(record["id"])
        manifest = {
            "version": "balanced_category_jsonl_v2",
            "seed": args.seed,
            "source": str(args.source.resolve()),
            "source_totals": totals,
            "target_per_category": target,
            "total_records": len(seen),
            "sampling": "exact_id_dedup_proportional_quotas_balanced_replication",
            "roleplay_preserved": True,
            "ordinary_identity": "ordinary_user_assistant_v1",
            "categories": summaries,
        }
        (staging / "manifest.json").write_bytes(
            orjson.dumps(manifest, option=orjson.OPT_INDENT_2)
        )
        (staging / "source_audit.json").write_bytes(
            orjson.dumps({"files": entries}, option=orjson.OPT_INDENT_2)
        )
        staging.replace(args.output)
    print(orjson.dumps(manifest, option=orjson.OPT_INDENT_2).decode(), flush=True)


if __name__ == "__main__":
    main()
