import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_processing.aligned import (
    AlignedRecord,
    WordRecord,
    convert_record,
    preprocessing,
)


class SilenceCompressionTest(unittest.TestCase):
    def test_logarithmic_counts_and_exact_coverage(self) -> None:
        for length in (0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 1024, 2**20):
            with self.subTest(length=length):
                ranges = list(preprocessing.silence_ranges(17, 17 + length))
                self.assertEqual(len(ranges), length.bit_length())
                if ranges:
                    self.assertEqual((ranges[0][0], ranges[-1][1]), (17, 17 + length))
                    self.assertTrue(all(begin < end for begin, end in ranges))
                    self.assertTrue(
                        all(
                            left[1] == right[0]
                            for left, right in zip(ranges, ranges[1:])
                        )
                    )


class SpeakerMappingTest(unittest.TestCase):
    def test_timestamp_speaker_is_appended_and_cached(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "audio.wav"
            audio.touch()
            source: AlignedRecord = {
                "id": "example:one",
                "record_id": "one",
                "dataset": "example",
                "data_path": str(root),
                "audio_tracks": [{"audio": str(audio)}],
                "speaker_map": {"person_0": "right"},
                "num_person": 1,
                "language": "CN",
                "time_len": 1.0,
                "sub_class": "casual_conversation",
            }
            timestamps: WordRecord = {
                "record_id": "one",
                "timestamp_unit": "seconds",
                "speakers": [
                    {
                        "speaker_id": name,
                        "segments": [
                            {
                                "start": 0.0,
                                "text": text,
                                "words": [{"start": 0.0, "text": text}],
                            }
                        ],
                    }
                    for name, text in (("left", "你好"), ("right", "您好"))
                ],
            }
            with patch(
                "src.data_processing.aligned.preprocessing.annotate"
            ) as annotate:
                cache = convert_record(
                    source, timestamps, "chitchat", root, "unused", "test"
                )
                cached = json.loads(cache.read_bytes())
                convert_record(source, timestamps, "chitchat", root, "unused", "test")
            self.assertEqual(annotate.call_count, 1)
            self.assertEqual(cached["num_person"], 2)
            self.assertEqual(
                cached["speaker_map"], {"person_0": "right", "person_1": "left"}
            )
            self.assertEqual(cached["source_speaker_map"], source["speaker_map"])
            self.assertEqual(source["speaker_map"], {"person_0": "right"})
            self.assertEqual(
                cached["chunkwised_content"][0]["content"],
                {"person_0": "您好", "person_1": "你好"},
            )


if __name__ == "__main__":
    unittest.main()
