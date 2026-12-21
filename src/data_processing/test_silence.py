import copy
import unittest
from pathlib import Path

from src.data_processing.silence import (
    Chunk,
    clean_record,
    inspect_chunks,
    normalize_chunks,
)


def make_chunks(voices: list[tuple[str, str]]) -> list[Chunk]:
    return [
        {
            "chunk_id": index,
            "time": {
                "time_begin": round(index * 0.32, 6),
                "time_end": round((index + 1) * 0.32, 6),
            },
            "content": {"person_0": user, "person_1": assistant},
        }
        for index, (user, assistant) in enumerate(voices)
    ]


class SilenceNormalizationTest(unittest.TestCase):
    def test_logarithmic_compression_preserves_original_grid_coverage(self) -> None:
        for length in (1, 2, 3, 4, 7, 8, 15, 16, 510, 647):
            with self.subTest(length=length):
                chunks = make_chunks(
                    [("hello", "")] + [("", "")] * length + [("", "yes")]
                )
                normalized = normalize_chunks(chunks, 320)
                expected = length.bit_length()
                self.assertEqual(
                    (
                        len(normalized) - 2,
                        normalized[1]["time"]["time_begin"],
                        normalized[-2]["time"]["time_end"],
                        inspect_chunks(normalized, 320)["voiced_chunks"],
                    ),
                    (expected, 0.32, round((length + 1) * 0.32, 6), 2),
                )

    def test_all_trailing_empty_chunks_are_removed(self) -> None:
        chunks = make_chunks([("hello", "")] + [("", "")] * 647)
        self.assertEqual(normalize_chunks(chunks, 320), chunks[:1])

    def test_a_single_trailing_empty_chunk_is_removed(self) -> None:
        chunks = make_chunks([("hello", ""), ("", "")])
        self.assertEqual(normalize_chunks(chunks, 320), chunks[:1])

    def test_leading_silence_is_compressed_and_retained(self) -> None:
        chunks = make_chunks([("", "")] * 8 + [("hello", "")])
        self.assertEqual(
            [chunk["chunk_id"] for chunk in normalize_chunks(chunks, 320)],
            [0, 2, 4, 6, 8],
        )

    def test_overlapping_speech_is_preserved(self) -> None:
        chunks = make_chunks([("hello", "yes"), ("", "")])
        self.assertEqual(normalize_chunks(chunks, 320), chunks[:1])

    def test_normalization_is_idempotent(self) -> None:
        chunks = make_chunks(
            [("", "")] * 32
            + [("hello", "")]
            + [("", "")] * 10
            + [("", "yes")]
            + [("", "")] * 5
        )
        normalized = normalize_chunks(chunks, 320)
        self.assertEqual(normalize_chunks(normalized, 320), normalized)

    def test_empty_dialogue_has_no_remaining_chunks(self) -> None:
        self.assertEqual(normalize_chunks(make_chunks([("", "")] * 10), 320), [])

    def test_noncontiguous_input_is_rejected(self) -> None:
        chunks = make_chunks([("hello", ""), ("", "yes")])
        chunks[1]["chunk_id"] = 2
        with self.assertRaisesRegex(ValueError, "continuous original grid"):
            inspect_chunks(chunks, 320)

    def test_record_preserves_text_roles_and_original_duration(self) -> None:
        record: dict[str, object] = {
            "id": "example",
            "chunk_ms": 320,
            "time_len": 3.52,
            "audio_duration": 3.5,
            "audio_path": ["standard/audio/example.wav"],
            "people": [
                {"people_id": 0, "trained": False},
                {"people_id": 1, "trained": True},
            ],
            "ready": True,
            "ready_reasons": [],
            "complete_content": [{"people_id": 0, "text": "hello"}],
            "chunkwised_content": make_chunks([("hello", "")] + [("", "")] * 10),
        }
        original = copy.deepcopy(record)
        normalized, _ = clean_record(record, Path("/source"))
        self.assertEqual(
            (
                record,
                normalized["complete_content"],
                normalized["people"],
                normalized["time_len"],
                normalized["audio_duration"],
                normalized["audio_path"],
                normalized["ready"],
            ),
            (
                original,
                original["complete_content"],
                original["people"],
                3.52,
                3.5,
                ["/source/standard/audio/example.wav"],
                True,
            ),
        )

    def test_all_empty_record_is_marked_unready(self) -> None:
        record: dict[str, object] = {
            "id": "empty",
            "chunk_ms": 320,
            "time_len": 0.32,
            "people": [],
            "ready": True,
            "ready_reasons": [],
            "chunkwised_content": make_chunks([("", "")]),
        }
        normalized, _ = clean_record(record, Path("/source"))
        self.assertEqual(
            (normalized["ready"], normalized["ready_reasons"]),
            (False, [{"code": "empty_after_silence_cleanup"}]),
        )


if __name__ == "__main__":
    unittest.main()
