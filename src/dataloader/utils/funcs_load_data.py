"""Read training JSONLs and keep the samples from each file together."""

from glob import glob
from multiprocessing import Pool
from pathlib import Path
from typing import TypedDict

import orjson

from src.dataloader.prompts import USER_PROMPT, render_duplex_prompt


class SpeakerIdentity(TypedDict):
    people_id: int
    prompt: str
    trained: bool


class SourceChunk(TypedDict):
    content: dict[str, str]


class DialogueRecord(TypedDict):
    id: str
    data_path: str
    people: list[SpeakerIdentity]
    chunkwised_content: list[SourceChunk]


class SpeakerSample(TypedDict):
    id: str
    data_path: str
    audio_path: list[str]
    chunks: list[dict[str, str]]
    prompt: str


def get_source_data_item(file_list):
    """Return one list per file, with one sample per trained speaker."""
    if isinstance(file_list, (str, Path)):
        file_list = [file_list]

    paths = []
    for pattern in file_list:
        pattern = Path(pattern)
        if pattern.is_dir():
            pattern = pattern / "*.jsonl"
        matches = sorted(glob(str(pattern), recursive=True))
        if not matches:
            raise FileNotFoundError(pattern)
        for match in matches:
            path = Path(match).resolve()
            if path not in paths:
                paths.append(path)

    if not paths:
        return []
    with Pool(processes=len(paths)) as pool:
        data_list = pool.map(read_one_file, paths, chunksize=1)
    return data_list


def read_one_file(path):
    samples = []
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            source = orjson.loads(line)
            if not source["ready"]:
                continue

            trained_people = []
            for person in source["people"]:
                if person["trained"]:
                    trained_people.append(person)
            if not trained_people:
                continue

            if "audio_path" in source:
                audio_path = source["audio_path"]
            else:
                folder = Path(source["data_path"])
                info = orjson.loads((folder / "datainfo.json").read_bytes())
                audio_path = []
                for name in info["files"]["audio"]:
                    audio_path.append(str(folder / name))

            for person in trained_people:
                sample = make_speaker_sample(source, person, audio_path)
                samples.append(sample)
    return samples


def make_speaker_sample(
    source: DialogueRecord, person: SpeakerIdentity, audio_path: list[str]
) -> SpeakerSample:
    if any("prompt" not in entry for entry in source["people"]):
        raise ValueError(f"Missing speaker identity prompt in dialogue {source['id']}.")
    speaker = f"person_{person['people_id']}"
    others = [
        entry for entry in source["people"] if entry["people_id"] != person["people_id"]
    ]
    if len(others) == 1:
        listen_prompt = others[0]["prompt"]
    else:
        listen_prompt = "\n".join(
            f"person_{entry['people_id']}: {entry['prompt'] if entry['prompt'].strip() else USER_PROMPT}"
            for entry in others
        )
    prompt = render_duplex_prompt(listen_prompt, person["prompt"])
    chunks = []
    for chunk in source["chunkwised_content"]:
        content = chunk["content"]
        other_voices = []
        for name, text in content.items():
            if name != speaker:
                other_voices.append(text)
        chunks.append(
            {
                "listen": "".join(other_voices),
                "talk": content[speaker],
            }
        )

    return {
        "id": source["id"],
        "data_path": source["data_path"],
        "audio_path": audio_path,
        "chunks": chunks,
        "prompt": prompt,
    }
