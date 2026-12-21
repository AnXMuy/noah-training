import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import TypedDict

from src.dataloader.utils.funcs_load_data import DialogueRecord
from src.infer.model import DuplexModel
from src.infer.session import Generator, Session
from src.train.concatenation_trainer import join_speaker_chunks


class RecoveryTrial(TypedDict):
    gap_chunks: int
    reference_onset: int
    first_text_chunk: int | None
    recovered: bool
    onset_delay_chunks: int | None
    premature_chunks: int
    gap_speaking_chunks: int
    invalid_chunks: int
    evaluated_chunks: int


def run_recovery_trial(
    model: Generator,
    prior: list[dict[str, str]],
    following: list[dict[str, str]],
    gap_chunks: int,
    listen_prompt: str,
    talk_prompt: str,
    generation_budget: int,
    recovery_grace_chunks: int,
    on_chunk: Callable[[dict[str, str | int]], None],
) -> RecoveryTrial:
    reference_onset = next(
        (index for index, chunk in enumerate(following) if chunk["talk"]), None
    )
    if reference_onset is None or not any(
        chunk["listen"] for chunk in following[: reference_onset + 1]
    ):
        raise ValueError(
            "Recovery trials require a reference response preceded by user input."
        )
    session = Session(model, generation_budget, listen_prompt, talk_prompt)
    first_text = None
    premature_chunks = 0
    gap_speaking_chunks = 0
    invalid_chunks = 0
    chunks = prior + [{"listen": "", "talk": ""} for _ in range(gap_chunks)] + following
    following_start = len(prior) + gap_chunks
    for index, chunk in enumerate(chunks):
        response = session.step(chunk["listen"], lambda text: None, lambda count: None)
        valid_speech = response.state == "speaking" and bool(response.talk.strip())
        invalid_chunks += response.state == "invalid"
        if len(prior) <= index < following_start:
            gap_speaking_chunks += valid_speech
        if index >= following_start:
            local_index = index - following_start
            if valid_speech and first_text is None:
                first_text = local_index
            premature_chunks += valid_speech and local_index < reference_onset
        on_chunk(
            {
                "chunk_index": index,
                "listen": chunk["listen"],
                "reference": chunk["talk"],
                "talk": response.talk,
                "state": response.state,
                "prefix_tokens": response.prefix_tokens,
            }
        )
    recovery_stop = min(len(following) - 1, reference_onset + recovery_grace_chunks)
    return {
        "gap_chunks": gap_chunks,
        "reference_onset": reference_onset,
        "first_text_chunk": first_text,
        "recovered": first_text is not None
        and reference_onset <= first_text <= recovery_stop,
        "onset_delay_chunks": (
            first_text - reference_onset if first_text is not None else None
        ),
        "premature_chunks": premature_chunks,
        "gap_speaking_chunks": gap_speaking_chunks,
        "invalid_chunks": invalid_chunks,
        "evaluated_chunks": len(chunks),
    }


def evaluate_recovery(
    model_path: Path,
    base_model: Path,
    encoded_data: Path,
    output: Path,
    sample_limit: int = 8,
    gap_lengths: tuple[int, ...] = (0, 10, 20, 30, 60, 120, 300),
    prior_chunk_limit: int = 64,
    following_chunk_limit: int = 256,
    max_tokens: int = 2048,
    max_new_tokens: int = 64,
    recovery_grace_chunks: int = 16,
) -> None:
    if (
        min(
            sample_limit,
            prior_chunk_limit,
            following_chunk_limit,
            max_tokens,
            max_new_tokens,
        )
        <= 0
        or recovery_grace_chunks < 0
        or not gap_lengths
        or min(gap_lengths) < 0
    ):
        raise ValueError(
            "Evaluation limits must be positive and gap lengths nonnegative."
        )
    plan = json.loads((encoded_data / "concatenation_plan.json").read_text())
    manifest = json.loads((encoded_data / "split_manifest.json").read_text())
    validation_ids = set(manifest["validation_ids"])
    cases = []
    skipped = 0
    for group in plan["validation_recovery"]:
        for index in range(1, len(group["members"])):
            members = group["members"][index - 1 : index + 1]
            records: list[DialogueRecord] = []
            for member in members:
                if (
                    member["category"] == "roleplay"
                    or member["dialogue_id"] not in validation_ids
                ):
                    raise ValueError(
                        "Recovery evaluation can only use non-roleplay validation records."
                    )
                with Path(member["source"]).open("rb") as stream:
                    stream.seek(member["offset"])
                    record = json.loads(stream.readline())
                if record["id"] != member["dialogue_id"]:
                    raise ValueError(
                        "Recovery source records changed after preparation."
                    )
                records.append(record)
            if len(records[0]["people"]) != 2:
                skipped += 1
                continue
            for person in records[0]["people"]:
                if not person["trained"]:
                    continue
                _, chunks, boundaries = join_speaker_chunks(
                    records, person["people_id"], [1]
                )
                boundary_start, following_start = boundaries[0]
                prior = chunks[:boundary_start][-prior_chunk_limit:]
                following = chunks[following_start:][:following_chunk_limit]
                onset = next(
                    (offset for offset, chunk in enumerate(following) if chunk["talk"]),
                    None,
                )
                if (
                    onset is None
                    or not any(chunk["listen"] for chunk in prior)
                    or not any(chunk["listen"] for chunk in following[: onset + 1])
                    or onset + recovery_grace_chunks >= len(following)
                ):
                    skipped += 1
                    continue
                other = next(
                    entry
                    for entry in records[0]["people"]
                    if entry["people_id"] != person["people_id"]
                )
                cases.append((members, person, other, prior, following))
                if len(cases) >= sample_limit:
                    break
            if len(cases) >= sample_limit:
                break
        if len(cases) >= sample_limit:
            break
    if not cases:
        raise ValueError(
            "No eligible recovery cases contain a complete response observation horizon."
        )
    output.mkdir(parents=True, exist_ok=False)
    selection = {
        "model": str(model_path.resolve()),
        "encoded_data": str(encoded_data.resolve()),
        "sample_limit": sample_limit,
        "gap_lengths": list(gap_lengths),
        "prior_chunk_limit": prior_chunk_limit,
        "following_chunk_limit": following_chunk_limit,
        "max_tokens": max_tokens,
        "max_new_tokens": max_new_tokens,
        "recovery_grace_chunks": recovery_grace_chunks,
        "skipped_cases": skipped,
        "members": [[member["dialogue_id"] for member in case[0]] for case in cases],
    }
    (output / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2)
    )
    model = DuplexModel(model_path, base_model, output / "merged_model", max_tokens)
    trials: dict[int, list[RecoveryTrial]] = defaultdict(list)
    with (output / "chunks.jsonl").open("w", encoding="utf-8") as stream:
        for case_index, (_, person, other, prior, following) in enumerate(cases):
            for gap in gap_lengths:

                def _write_chunk(record: dict[str, str | int]) -> None:
                    stream.write(
                        json.dumps(
                            {"case_index": case_index, "gap_chunks": gap, **record},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                trial = run_recovery_trial(
                    model,
                    prior,
                    following,
                    gap,
                    other["prompt"],
                    person["prompt"],
                    max_new_tokens,
                    recovery_grace_chunks,
                    _write_chunk,
                )
                trials[gap].append(trial)
    report = {}
    for gap, rows in trials.items():
        delays = sorted(
            row["onset_delay_chunks"]
            for row in rows
            if row["onset_delay_chunks"] is not None and row["onset_delay_chunks"] >= 0
        )
        report[str(gap)] = {
            "cases": len(rows),
            "recovery_rate": mean(row["recovered"] for row in rows),
            "no_text_rate": mean(row["first_text_chunk"] is None for row in rows),
            "premature_response_rate": mean(
                row["premature_chunks"] > 0 for row in rows
            ),
            "gap_speaking_rate": sum(row["gap_speaking_chunks"] for row in rows)
            / max(gap * len(rows), 1),
            "onset_delay_mean_chunks": mean(delays) if delays else None,
            "onset_delay_p95_chunks": (
                delays[min(int(len(delays) * 0.95), len(delays) - 1)]
                if delays
                else None
            ),
            "trials": rows,
        }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
