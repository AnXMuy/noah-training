import argparse
import hashlib
import os
from collections import Counter
from pathlib import Path

import orjson

from src.data_processing.balance import Record
from src.dataloader.prompts import ASSISTANT_PROMPT, PROMPT_VERSION, USER_PROMPT


def normalize_identities(record: Record) -> Record:
    if record["num_person"] != 2 or [
        person["people_id"] for person in record["people"]
    ] != [0, 1]:
        raise ValueError(
            "Ordinary user/assistant normalization requires speakers 0 and 1."
        )
    if "identity_normalization" in record:
        raise ValueError("This dialogue already has normalized identities.")
    original_people = [
        {key: person[key] for key in ("people_id", "prompt", "description")}
        for person in record["people"]
    ]
    normalized_people = [
        {
            **person,
            "prompt": prompt,
            "description": description,
        }
        for person, prompt, description in zip(
            record["people"],
            (USER_PROMPT, ASSISTANT_PROMPT),
            ("用户", "追求自然交流的 AI 助理"),
            strict=True,
        )
    ]
    return {
        **record,
        "people": normalized_people,
        "identity_normalization": {
            "version": "ordinary_user_assistant_v1",
            "original_people": original_people,
        },
    }


def restore_identities(record: Record) -> Record:
    provenance = record["identity_normalization"]
    return {
        **{
            key: value
            for key, value in record.items()
            if key != "identity_normalization"
        },
        "people": [
            {**person, **original}
            for person, original in zip(
                record["people"], provenance["original_people"], strict=True
            )
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize ordinary dialogue identities with reversible provenance."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--preserve-category", action="append", required=True)
    args = parser.parse_args()
    root = args.data.resolve()
    backup = root / "backups" / "before_identity_v1"
    backup.mkdir(parents=True, exist_ok=False)
    files = sorted((root / "standard").glob("*.jsonl"))
    if not files:
        raise ValueError("No standard JSONL files found.")
    previews = {
        path: [orjson.loads(line)["id"] for line in path.read_bytes().splitlines()]
        for path in (root / "samples").glob("*/*.jsonl")
    }
    for path in [*files, *sorted((root / "samples").glob("*/*")), *root.glob("*.json")]:
        destination = backup / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, destination)
    (backup / "README.md").write_text(
        "# 身份规范化前的副本\n\n本目录通过硬链接保存修改前数据。正式数据以新文件原子替换，副本内容保持不变。不要原地写入这些文件。\n",
        encoding="utf-8",
    )
    manifest = orjson.loads((root / "manifest.json").read_bytes())
    summaries = []
    counts = Counter()
    for path in files:
        category, subcategory = path.stem.split("__", 1)
        preserve = category in args.preserve_category
        preview_path = root / "samples" / category / f"{subcategory}.jsonl"
        wanted_ids = previews[preview_path]
        samples = {}
        digest = hashlib.sha256()
        staged = path.with_suffix(".identity-stage")
        with path.open("rb") as source, staged.open("wb") as output:
            for line in source:
                record = orjson.loads(line)
                if preserve:
                    converted = record
                    serialized = line
                    counts["preserved_records"] += 1
                else:
                    converted = normalize_identities(record)
                    if restore_identities(converted) != record:
                        raise ValueError(
                            f"Identity conversion was not reversible: {record['id']}"
                        )
                    serialized = orjson.dumps(converted) + b"\n"
                    counts["normalized_records"] += 1
                counts[category] += 1
                counts["blank_input_prompts_rendered_as_user"] += not bool(
                    converted["people"][0]["prompt"]
                )
                if record["id"] in wanted_ids:
                    samples[record["id"]] = converted
                digest.update(serialized)
                output.write(serialized)
        if preserve:
            staged.unlink()
        else:
            staged.replace(path)
        if len(samples) != 5 or set(samples) != set(wanted_ids):
            raise ValueError(f"Preview selection mismatch: {preview_path}")
        preview_stage = preview_path.with_suffix(".identity-stage")
        preview_stage.write_bytes(
            b"".join(orjson.dumps(samples[key]) + b"\n" for key in wanted_ids)
        )
        preview_stage.replace(preview_path)
        markdown = [
            f"# {category} / {subcategory}\n",
            "本文件展示五条样例的完整轮次。对应 JSONL 包含完整时间片和其他字段。\n",
        ]
        for index, dialogue_id in enumerate(wanted_ids, start=1):
            sample = samples[dialogue_id]
            body = {key: sample[key] for key in ("people", "complete_content")}
            markdown.extend(
                [
                    f"## 样例 {index}\n",
                    f"对话 ID 为 `{dialogue_id}`，语言为 {sample['language']}。\n",
                    "```json\n"
                    + orjson.dumps(body, option=orjson.OPT_INDENT_2).decode()
                    + "\n```\n",
                ]
            )
        markdown_path = preview_path.with_suffix(".md")
        markdown_stage = markdown_path.with_suffix(".identity-stage")
        markdown_stage.write_text("\n".join(markdown), encoding="utf-8")
        markdown_stage.replace(markdown_path)
        summary = {
            "file": str(path.relative_to(root)),
            "sha256": digest.hexdigest(),
            "preserved": preserve,
        }
        summaries.append(summary)
        for entry in manifest["subcategories"]:
            if entry["category"] == category and entry["subcategory"] == subcategory:
                entry["sha256"] = summary["sha256"]
        print(orjson.dumps(summary).decode(), flush=True)
    manifest["identity_normalization"] = {
        "version": "ordinary_user_assistant_v1",
        "prompt_version": PROMPT_VERSION,
        "preserved_categories": args.preserve_category,
        "backup": str(backup.relative_to(root)),
        "counts": dict(counts),
    }
    manifest_stage = root / "manifest.identity-stage"
    manifest_stage.write_bytes(orjson.dumps(manifest, option=orjson.OPT_INDENT_2))
    manifest_stage.replace(root / "manifest.json")
    for name in (
        "verification.json",
        "fidelity_verification.json",
        "prepare_smoke_verification.json",
    ):
        (root / name).unlink(missing_ok=True)
    (root / "identity_normalization.json").write_bytes(
        orjson.dumps(
            {
                "status": "passed",
                **manifest["identity_normalization"],
                "files": summaries,
            },
            option=orjson.OPT_INDENT_2,
        )
    )


if __name__ == "__main__":
    main()
