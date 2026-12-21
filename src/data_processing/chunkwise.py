import argparse
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import TypedDict, cast

from tqdm import tqdm

from src.data_processing.aligned import preprocessing


class Person(TypedDict, total=False):
    people_id: int
    description: str
    words: int
    chunk_participation_pct: float


class Turn(TypedDict):
    people_id: int
    text: str


class DialogueRecord(TypedDict, total=False):
    id: str
    record_id: str
    dataset: str
    data_path: str
    class_name: str
    sub_class: str
    language: str
    time_len: float
    topic: str
    key_word: list[str]
    people: list[Person]
    complete_content: list[Turn]
    chunkwised_content: list[dict[str, object]]
    valid_format: bool
    duplex_text: str
    num_person: int


SYSTEM_PROMPT = (
    "你会收到对话类别、子类别、主题关键词、语言、说话人编号和按轮次排列的原始对话。"
    "请保留原文和说话人，将对话转换为 320 毫秒 chunkwise 双工输出。"
    "每个有语音的 chunk 用 <S1> 到 <S5> 标记说话人，说话人标记后直接接文本；"
    "包括第一个有语音的 chunk 也必须写出说话人标记。"
    "并发说话人按 S1、S2 的顺序写在同一个 chunk 中。"
    "使用 <chunk> 分隔相邻 chunk，连续静音使用 <silence>N 表示静音 chunk。"
    "例如 <S1>你好<chunk><silence>2<chunk><S2>嗯。"
    "只输出 chunkwise 内容，不要解释或添加原文没有的对话。"
)
SPEAKER_PATTERN = re.compile(r"<S([1-5])>")
CONTROL_PATTERN = re.compile(r"<(?:S[0-9]+|chunk|silence)>")
SILENCE_PATTERN = re.compile(r"<silence>([1-9][0-9]*)")
STOP_MARKERS = ("<turn|>", "<eos>")


class GenerationError(RuntimeError):
    def __init__(self, message: str, response: str) -> None:
        super().__init__(message)
        self.response = response


class IncompleteBatchError(RuntimeError):
    pass


def read_records(path: Path) -> list[DialogueRecord]:
    records = []
    seen_ids = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = cast(DialogueRecord, json.loads(line))
            record_id = str(record.get("id") or record.get("record_id") or "")
            if not record_id or record_id in seen_ids:
                raise ValueError(
                    f"Missing or duplicate record ID at {path}:{line_number}"
                )
            people = sorted(
                record["people"], key=lambda person: int(person["people_id"])
            )
            if not 2 <= len(people) <= 5:
                raise ValueError(
                    f"{record_id}: the duplex checkpoint supports 2 to 5 speakers"
                )
            if [int(person["people_id"]) for person in people] != list(
                range(len(people))
            ):
                raise ValueError(
                    f"{record_id}: people_id values must be consecutive from zero"
                )
            if not record["complete_content"]:
                raise ValueError(
                    f"{record_id}: complete_content must contain dialogue turns"
                )
            for turn in record["complete_content"]:
                if (
                    not 0 <= int(turn["people_id"]) < len(people)
                    or not turn["text"].strip()
                ):
                    raise ValueError(f"{record_id}: invalid complete_content turn")
            record["id"] = record_id
            record["num_person"] = len(people)
            record["class"] = record.get("class") or record.get(
                "class_name", "chitchat"
            )
            record.setdefault("sub_class", "casual_conversation")
            record.setdefault("language", "UND")
            seen_ids.add(record_id)
            records.append(record)
    return records


def build_user_content(record: DialogueRecord) -> str:
    people = sorted(record["people"], key=lambda person: int(person["people_id"]))
    turns = [
        f"<S{int(turn['people_id']) + 1}>{turn['text'].strip()}"
        for turn in record["complete_content"]
    ]
    keywords = record.get("key_word", [])
    metadata = [
        f"Class: {record.get('class_name', record.get('class', ''))}",
        f"Subcategory: {record.get('sub_class', '')}",
        f"Topic: {record.get('topic', '')}",
        f"Theme keywords: {', '.join(str(keyword) for keyword in keywords)}",
        f"Language: {record.get('language', 'UND')}",
        f"Duration: {float(record.get('time_len', 0)):.2f} seconds",
        "Speaker identifiers:\n"
        + "\n".join(
            f"<S{int(person['people_id']) + 1}> speaker {int(person['people_id']) + 1}"
            for person in people
        ),
        "Turn-based dialogue:\n" + "; ".join(turns),
    ]
    return "\n".join(metadata)


def parse_chunks(
    text: str, speaker_count: int, initial_speaker_id: int | None = None
) -> list[dict[str, object]]:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    stop_positions = [
        position for marker in STOP_MARKERS if (position := cleaned.find(marker)) >= 0
    ]
    if stop_positions:
        cleaned = cleaned[: min(stop_positions)].rstrip()
    first_block, separator, remaining_blocks = cleaned.partition("<chunk>")
    if (
        initial_speaker_id is not None
        and first_block
        and not SPEAKER_PATTERN.search(first_block)
        and not SILENCE_PATTERN.fullmatch(first_block)
    ):
        cleaned = (
            f"<S{initial_speaker_id + 1}>{first_block}{separator}{remaining_blocks}"
        )
    chunks: list[dict[str, object]] = []
    blocks = cleaned.split("<chunk>")
    for chunk_index, block in enumerate(blocks):
        if not block.strip() and chunk_index == len(blocks) - 1 and chunks:
            continue
        silence = SILENCE_PATTERN.fullmatch(block.strip())
        if silence:
            for _ in range(int(silence[1])):
                chunks.append({"speakers": []})
            continue
        turns = SPEAKER_PATTERN.split(block)
        speaker_numbers = turns[1::2]
        if turns[0].strip() or not speaker_numbers:
            raise ValueError(
                f"Invalid voiced chunk structure at chunk {chunk_index}: {block[:240]!r}. "
                "Voiced chunks require <S1> to <S5>; silence must be <silence> followed by a positive integer."
            )
        speaker_text: dict[int, str] = {}
        for speaker_number, content in zip(speaker_numbers, turns[2::2]):
            if (
                int(speaker_number) > speaker_count
                or not content.strip()
                or CONTROL_PATTERN.search(content)
            ):
                raise ValueError(
                    f"Invalid speaker or text in voiced chunk: {block[:160]!r}"
                )
            speaker_id = int(speaker_number) - 1
            speaker_text[speaker_id] = speaker_text.get(speaker_id, "") + content
        chunks.append(
            {
                "speakers": [
                    {"speaker_id": speaker_id, "text": content}
                    for speaker_id, content in speaker_text.items()
                ]
            }
        )
    if not chunks:
        raise ValueError("Generated output contains no chunks")
    return chunks


def chunks_to_record(
    record: DialogueRecord, generated_text: str, data_path: Path
) -> dict[str, object]:
    initial_speaker_id = int(record["complete_content"][0]["people_id"])
    chunks = parse_chunks(generated_text, int(record["num_person"]), initial_speaker_id)
    dense = []
    for chunk in chunks:
        content = {
            f"person_{person_id}": "" for person_id in range(int(record["num_person"]))
        }
        for speaker in cast(list[dict[str, object]], chunk["speakers"]):
            content[f"person_{speaker['speaker_id']}"] = str(speaker["text"])
        dense.append(content)
    chunkwise = []
    chunk_index = 0
    while chunk_index < len(dense):
        content = dense[chunk_index]
        if any(content.values()):
            chunkwise.append(
                {
                    "chunk_id": chunk_index,
                    "time": {
                        "time_begin": round(chunk_index * 0.32, 3),
                        "time_end": round((chunk_index + 1) * 0.32, 3),
                    },
                    "content": content,
                }
            )
            chunk_index += 1
        else:
            silence_stop = chunk_index + 1
            while silence_stop < len(dense) and not any(dense[silence_stop].values()):
                silence_stop += 1
            silence_count = silence_stop - chunk_index
            compressed_count = silence_count.bit_length()
            for interval in range(compressed_count):
                interval_start = (
                    chunk_index + silence_count * interval // compressed_count
                )
                interval_stop = (
                    chunk_index + silence_count * (interval + 1) // compressed_count
                )
                chunkwise.append(
                    {
                        "chunk_id": interval_start,
                        "time": {
                            "time_begin": round(interval_start * 0.32, 3),
                            "time_end": round(interval_stop * 0.32, 3),
                        },
                        "content": content,
                    }
                )
            chunk_index = silence_stop
    output = dict(record)
    output.update(
        {
            "record_id": record["id"],
            "dataset": record.get("dataset", "unknown"),
            "data_path": record.get("data_path", str(data_path.parent.resolve())),
            "num_person": int(record["num_person"]),
            "time_len": round(len(dense) * 0.32, 3),
            "chunk_ms": 320,
            "duplex_text": generated_text.strip(),
            "chunkwised_content": chunkwise,
            "valid_format": True,
        }
    )
    output.pop("class_name", None)
    output.setdefault("class", record.get("class_name", "chitchat"))
    return output


def completed_ids(path: Path, resume: bool) -> set[str]:
    if not path.exists():
        return set()
    if not resume:
        raise FileExistsError(
            f"Output already exists. Pass --resume to continue: {path}"
        )
    completed = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = cast(dict[str, object], json.loads(line))
                completed.add(str(row.get("record_id") or row.get("id") or ""))
    return completed


def retry_generation(error: Exception, attempt: int, record_id: str) -> None:
    if attempt == 4:
        raise RuntimeError(f"{record_id}: generation failed: {error}") from error
    time.sleep(2**attempt)


def generate_record(
    record: DialogueRecord, args: argparse.Namespace
) -> dict[str, object]:
    record_id = str(record["id"])
    turns = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(record)},
    ]
    payload = {
        "model": args.model,
        "messages": turns,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": args.max_new_tokens,
        "skip_special_tokens": False,
    }
    generated_text = ""
    for attempt in range(5):
        request = urllib.request.Request(
            args.endpoint.rstrip("/") + "/chat/completions",
            json.dumps(payload, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                choice = json.load(response)["choices"][0]
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            IndexError,
            ValueError,
        ) as error:
            if attempt == 4:
                raise GenerationError(
                    f"{record_id}: generation failed: {error}", generated_text
                ) from error
            retry_generation(error, attempt, record_id)
            continue
        generated_text = ""
        try:
            generated_text = choice["message"]["content"]
            if not isinstance(generated_text, str):
                generated_text = ""
                raise ValueError("Generated message content must be text")
            output = chunks_to_record(record, generated_text, args.input)
            output["finish_reason"] = str(choice.get("finish_reason", "stop"))
            if output["finish_reason"] == "length":
                raise ValueError("Generation reached max_new_tokens")
            break
        except (KeyError, IndexError, ValueError) as error:
            payload["messages"] = [
                turns[0],
                {
                    "role": "user",
                    "content": turns[1]["content"]
                    + f"\nYour previous attempt failed validation: {error}. Regenerate the complete dialogue from the original input. Every voiced chunk must start with a speaker marker. Never place text after <silence>; only a positive integer is allowed there. Preserve the original dialogue text and do not add explanations or code fences.",
                },
            ]
            payload["temperature"] = 0.15 * (attempt + 1)
            if attempt == 4:
                raise GenerationError(
                    f"{record_id}: generation failed: {error}", generated_text
                ) from error
            retry_generation(error, attempt, record_id)
    return output


def enrich_record(
    record: DialogueRecord, args: argparse.Namespace
) -> dict[str, object]:
    record_id = str(record["id"])
    if record.get("valid_format") is False:
        raise ValueError(f"{record_id}: chunkwise generation is marked invalid")
    chunkwise = record["chunkwised_content"]
    counts = Counter()
    for turn in record["complete_content"]:
        counts[int(turn["people_id"])] += preprocessing.unit_count(turn["text"])
    participation = Counter()
    for chunk in chunkwise:
        for person_key, text in cast(dict[str, str], chunk["content"]).items():
            if text:
                participation[int(person_key.removeprefix("person_"))] += 1
    people = [
        {
            "people_id": int(person["people_id"]),
            "words": counts[int(person["people_id"])],
            "chunk_participation_pct": round(
                100 * participation[int(person["people_id"])] / len(chunkwise),
                6,
            ),
        }
        for person in record["people"]
    ]
    row = {
        "id": record_id,
        "data_path": record["data_path"],
        "ready": True,
        "annotation_version": preprocessing.VERSION,
        "ready_reasons": [],
        "num_person": int(record["num_person"]),
        "class": record["class"],
        "sub_class": record["sub_class"],
        "language": record["language"],
        "time_len": record["time_len"],
        "chunkwised_content": chunkwise,
        "complete_content": record["complete_content"],
        "audio_path": [],
        "source_dataset": record.get("dataset", "unknown"),
        "dataset": record.get("dataset", "unknown"),
        "source_record_id": record.get("record_id", record_id),
    }
    if "topic" in record:
        row["topic"] = record["topic"]
    preprocessing.annotate(row, people, args.endpoint.rstrip("/"), args.model)
    row["id"] = record_id
    row["data_path"] = record["data_path"]
    row["audio_path"] = []
    row["source_dataset"] = record.get("dataset", "unknown")
    row["source_record_id"] = record.get("record_id", record_id)
    if "topic" in record:
        row["topic"] = record["topic"]
    return row


def process_records(
    args: argparse.Namespace,
    process_record: Callable[[DialogueRecord, argparse.Namespace], dict[str, object]],
) -> None:
    records = read_records(args.input)
    done = completed_ids(args.output, args.resume)
    remaining = iter(record for record in records if str(record["id"]) not in done)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures: list[Exception] = []
    pending: dict[Future[dict[str, object]], str] = {}
    with args.output.open("a", encoding="utf-8") as stream, tqdm(
        total=len(records),
        initial=sum(str(record["id"]) in done for record in records),
        desc=f"{args.command.title()} {args.input.parent.parent.name}",
        unit="record",
        dynamic_ncols=True,
    ) as progress, args.output.with_suffix(".failures.jsonl").open(
        "w", encoding="utf-8"
    ) as failure_stream, ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        for record in remaining:
            pending[executor.submit(process_record, record, args)] = str(record["id"])
            if len(pending) == args.workers:
                break
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                record_id = pending.pop(future)
                try:
                    output = future.result()
                except (
                    RuntimeError,
                    urllib.error.URLError,
                    TimeoutError,
                    ValueError,
                ) as error:
                    failures.append(error)
                    failure = {"id": record_id, "error": str(error)}
                    if isinstance(error, GenerationError):
                        failure["response"] = error.response
                    failure_stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    failure_stream.flush()
                    progress.set_postfix(failed=len(failures))
                    tqdm.write(f"Failed {record_id}: {error}")
                    continue
                stream.write(json.dumps(output, ensure_ascii=False) + "\n")
                stream.flush()
                progress.update(1)
            while len(pending) < args.workers:
                record = next(remaining, None)
                if record is None:
                    break
                pending[executor.submit(process_record, record, args)] = str(
                    record["id"]
                )
    if failures:
        raise IncompleteBatchError(
            f"{len(failures)} records failed. Rerun with --resume to reuse completed records."
        ) from failures[0]


def generate(args: argparse.Namespace) -> None:
    process_records(args, generate_record)


def enrich(args: argparse.Namespace) -> None:
    process_records(args, enrich_record)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and enrich chunkwise duplex training data."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "enrich"):
        child = commands.add_parser(command)
        child.add_argument("--input", required=True, type=Path)
        child.add_argument("--output", required=True, type=Path)
        child.add_argument("--endpoint", default="http://127.0.0.1:8002/v1")
        child.add_argument("--model", required=True)
        child.add_argument("--resume", action="store_true")
        child.add_argument(
            "--workers",
            type=int,
            default=16,
            help="Concurrent API requests (default: 16).",
        )
    generate_parser = commands.choices["generate"]
    generate_parser.add_argument("--max-new-tokens", type=int, default=16384)
    generate_parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    project_data = Path(__file__).resolve().parents[2] / "data"
    if not args.output.resolve().is_relative_to(project_data.resolve()):
        parser.error(f"Output must be stored inside {project_data}")
    if args.command == "generate" and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    try:
        if args.command == "generate":
            generate(args)
        else:
            enrich(args)
    except IncompleteBatchError as error:
        parser.exit(3, f"{error}\n")


if __name__ == "__main__":
    main()
