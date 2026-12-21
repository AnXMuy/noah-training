import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, TypedDict

from transformers import AutoTokenizer

from src.dataloader.InterLLM_dataloader_1204v0 import InterLLMDataset
from src.dataloader.utils.funcs_load_data import DialogueRecord, make_speaker_sample
from src.dataloader.windows import dialogue_windows


@dataclass(frozen=True)
class ConcatenationSettings:
    silence_min: int = 50
    silence_max: int = 100
    version: str = "topic-concatenation-v1"
    within_source: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.silence_min <= self.silence_max:
            raise ValueError("Silence bounds must satisfy 1 <= min <= max.")


@dataclass(frozen=True)
class DialogueReference:
    dialogue_id: str
    split_group_id: str
    source: str
    offset: int
    category: str
    signature: str


class ConversationGroup(TypedDict):
    members: list[dict[str, str | int]]
    silence_chunks: list[int]
    roleplay: bool


def plan_conversations(
    references: list[DialogueReference],
    seed: int,
    settings: ConcatenationSettings,
) -> list[ConversationGroup]:
    generator = random.Random(seed)
    buckets: dict[tuple[str, str], list[DialogueReference]] = defaultdict(list)
    groups: list[ConversationGroup] = []
    for reference in sorted(references, key=lambda member: member.dialogue_id):
        if reference.category == "roleplay":
            groups.append(
                {"members": [asdict(reference)], "silence_chunks": [], "roleplay": True}
            )
        else:
            source = reference.source if settings.within_source else ""
            buckets[(source, reference.signature)].append(reference)
    for signature in sorted(buckets):
        members = buckets[signature]
        generator.shuffle(members)
        quotient, remainder = divmod(len(members), 6)
        sizes = [1, 2, 3] * quotient
        sizes.extend({0: [], 1: [1], 2: [2], 3: [3], 4: [1, 3], 5: [2, 3]}[remainder])
        generator.shuffle(sizes)
        position = 0
        for size in sizes:
            selected: list[DialogueReference] = []
            source_groups: set[str] = set()
            for slot in range(size):
                candidate = position + slot
                while (
                    candidate < len(members)
                    and members[candidate].split_group_id in source_groups
                ):
                    candidate += 1
                if candidate == len(members):
                    break
                members[position + slot], members[candidate] = (
                    members[candidate],
                    members[position + slot],
                )
                reference = members[position + slot]
                selected.append(reference)
                source_groups.add(reference.split_group_id)
            # Note (Codex): Replica-only remainders stay independent to avoid self-dialogues.
            if len(selected) != size:
                for reference in members[position : position + size]:
                    groups.append(
                        {
                            "members": [asdict(reference)],
                            "silence_chunks": [],
                            "roleplay": False,
                        }
                    )
            else:
                groups.append(
                    {
                        "members": [asdict(reference) for reference in selected],
                        "silence_chunks": [
                            generator.randint(
                                settings.silence_min, settings.silence_max
                            )
                            for _ in range(size - 1)
                        ],
                        "roleplay": False,
                    }
                )
            position += size
    generator.shuffle(groups)
    return groups


def join_speaker_chunks(
    records: list[DialogueRecord], people_id: int, gaps: list[int]
) -> tuple[str, list[dict[str, str]], list[tuple[int, int]]]:
    if len(gaps) != len(records) - 1:
        raise ValueError("Every conversation boundary must have one silence length.")
    chunks: list[dict[str, str]] = []
    boundaries: list[tuple[int, int]] = []
    prompts: list[str] = []
    for index, record in enumerate(records):
        person = next(
            person for person in record["people"] if person["people_id"] == people_id
        )
        if not person["trained"]:
            raise ValueError(
                "Concatenated speakers must retain their training eligibility."
            )
        sample = make_speaker_sample(record, person, [])
        prompts.append(sample["prompt"])
        if index:
            start = len(chunks)
            chunks.extend({"listen": "", "talk": ""} for _ in range(gaps[index - 1]))
            boundaries.append((start, len(chunks)))
        chunks.extend(sample["chunks"])
    if len(set(prompts)) != 1:
        raise ValueError(
            "Concatenated speakers must have identical rendered identities."
        )
    return prompts[0], chunks, boundaries


def encoded_conversation_groups(
    plan_path: str,
    split: str,
    shard_index: int,
    shard_count: int,
    model_path: str,
    max_tokens: int,
    overlap_tokens: int,
    report_path: str,
    source_ids: dict[str, int] | None = None,
) -> Iterator[dict[str, list[int] | int]]:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    serializer = InterLLMDataset([], tokenizer=tokenizer, max_tokens=max_tokens)
    statistics: Counter[str] = Counter()
    with ExitStack() as stack:
        streams: dict[str, BinaryIO] = {}
        for group_index in range(shard_index, len(plan[split]), shard_count):
            group = plan[split][group_index]
            records: list[DialogueRecord] = []
            for member in group["members"]:
                source = member["source"]
                if source not in streams:
                    streams[source] = stack.enter_context(Path(source).open("rb"))
                stream = streams[source]
                stream.seek(member["offset"])
                record = json.loads(stream.readline())
                if record["id"] != member["dialogue_id"]:
                    raise ValueError(
                        "Source offsets changed after the concatenation plan was built."
                    )
                records.append(record)
            if group["roleplay"]:
                statistics["roleplay_records"] += 1
            else:
                statistics[f"groups_of_{len(records)}"] += 1
                statistics["non_roleplay_records"] += len(records)
            for person in records[0]["people"]:
                if not person["trained"]:
                    continue
                prompt, chunks, boundaries = join_speaker_chunks(
                    records, person["people_id"], group["silence_chunks"]
                )
                statistics["speaker_samples"] += 1
                statistics["added_silence_supervision"] += sum(group["silence_chunks"])
                encoded_chunks = [serializer.encode_chunk(chunk) for chunk in chunks]
                expected_labels = [
                    label
                    for _, labels in encoded_chunks
                    for label in labels
                    if label != -100
                ]
                statistics["expected_supervised_tokens"] += len(expected_labels)
                observed_labels: list[int] = []
                coverage: dict[tuple[int, int], bool] = {
                    boundary: False for boundary in boundaries
                }
                for window in dialogue_windows(
                    serializer,
                    prompt,
                    chunks,
                    overlap_tokens,
                    boundaries=boundaries,
                    include_chunk_range=True,
                    encoded_chunks=encoded_chunks,
                ):
                    start = window.pop("start_chunk")
                    stop = window.pop("stop_chunk")
                    new_start = window.pop("new_start_chunk")
                    for boundary in boundaries:
                        gap_start, next_start = boundary
                        next_end = next(
                            (value[0] for value in boundaries if value[0] > next_start),
                            len(chunks),
                        )
                        onset = next(
                            (
                                index
                                for index in range(next_start, next_end)
                                if chunks[index]["talk"]
                            ),
                            None,
                        )
                        if (
                            onset is not None
                            and start <= gap_start
                            and new_start <= onset < stop
                        ):
                            coverage[boundary] = True
                    observed_labels.extend(
                        label for label in window["labels"] if label != -100
                    )
                    statistics["windows"] += 1
                    statistics["input_tokens"] += len(window["input_ids"])
                    if source_ids is not None:
                        sources = {member["source"] for member in group["members"]}
                        if len(sources) != 1:
                            raise ValueError(
                                "Balanced windows must belong to one source JSONL."
                            )
                        window["source_id"] = source_ids[next(iter(sources))]
                    yield window
                if observed_labels != expected_labels:
                    raise ValueError(
                        "Windowing changed or duplicated supervised conversation tokens."
                    )
                statistics["supervised_tokens"] += len(observed_labels)
                statistics["boundaries"] += len(boundaries)
                statistics["boundaries_with_supervised_response"] += sum(
                    coverage.values()
                )
                statistics["boundaries_without_full_response_context"] += len(
                    boundaries
                ) - sum(coverage.values())
    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    temporary = report.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(dict(statistics), indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(report)


def conversation_plan_digest(plan: dict[str, list[ConversationGroup]]) -> str:
    return hashlib.sha256(
        json.dumps(plan, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
