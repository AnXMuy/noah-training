import argparse
import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_processing.chunkwise import (
    build_user_content,
    chunks_to_record,
    parse_chunks,
    generate,
    enrich,
    generate_record,
    GenerationError,
)


class ChunkwiseParsingTest(unittest.TestCase):
    def test_malformed_generation_is_retried_with_fragment_feedback(self) -> None:
        record = {
            "id": "test-retry",
            "num_person": 2,
            "people": [{"people_id": 0}, {"people_id": 1}],
            "complete_content": [{"people_id": 0, "text": "你好"}],
        }
        args = argparse.Namespace(
            input=Path("dialogues.jsonl"),
            endpoint="http://localhost/v1",
            model="test",
            max_new_tokens=100,
            timeout=10,
        )
        responses = [
            io.StringIO(
                json.dumps(
                    {
                        "choices": [
                            {"message": {"content": text}, "finish_reason": "stop"}
                        ]
                    }
                )
            )
            for text in ("<S1>你好<chunk><silence>在", "<S1>你好<chunk><silence>2")
        ]
        with patch(
            "src.data_processing.chunkwise.urllib.request.urlopen",
            side_effect=responses,
        ) as request, patch("src.data_processing.chunkwise.time.sleep"):
            output = generate_record(record, args)
        self.assertTrue(output["valid_format"])
        retry_payload = json.loads(request.call_args.args[0].data)
        self.assertIn("<silence>在", retry_payload["messages"][1]["content"])
        self.assertEqual(
            [message["role"] for message in retry_payload["messages"]],
            ["system", "user"],
        )
        self.assertGreater(retry_payload["temperature"], 0)

    def test_exhausted_generation_retains_raw_response(self) -> None:
        record = {
            "id": "test-failure",
            "num_person": 2,
            "people": [{"people_id": 0}, {"people_id": 1}],
            "complete_content": [{"people_id": 0, "text": "你好"}],
        }
        args = argparse.Namespace(
            input=Path("dialogues.jsonl"),
            endpoint="http://localhost/v1",
            model="test",
            max_new_tokens=100,
            timeout=10,
        )
        invalid = "<S1>你好<chunk><silence>在"
        responses = [
            io.StringIO(json.dumps({"choices": [{"message": {"content": invalid}}]}))
            for _ in range(5)
        ]
        with patch(
            "src.data_processing.chunkwise.urllib.request.urlopen",
            side_effect=responses,
        ), patch("src.data_processing.chunkwise.time.sleep"):
            with self.assertRaises(GenerationError) as raised:
                generate_record(record, args)
        self.assertEqual(raised.exception.response, invalid)

    def test_leading_spaces_in_voiced_text_are_preserved(self) -> None:
        chunks = parse_chunks("<S1>hello<chunk><S2> world", 2)
        self.assertEqual(chunks[1]["speakers"], [{"speaker_id": 1, "text": " world"}])

    def test_both_stages_run_concurrently_and_resume_completed_records(self) -> None:
        for stage in (generate, enrich):
            with self.subTest(stage=stage.__name__), tempfile.TemporaryDirectory(
                dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
            ) as directory:
                root = Path(directory)
                source = root / "input.jsonl"
                output = root / "output.jsonl"
                records = [
                    {
                        "id": str(index),
                        "people": [{"people_id": 0}, {"people_id": 1}],
                        "complete_content": [{"people_id": 0, "text": "hello"}],
                    }
                    for index in range(7)
                ]
                source.write_text(
                    "".join(json.dumps(record) + "\n" for record in records),
                    encoding="utf-8",
                )
                output.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
                barrier = threading.Barrier(3)

                def process_record(
                    record: dict[str, object], args: argparse.Namespace
                ) -> dict[str, object]:
                    barrier.wait(timeout=5)
                    return dict(record)

                args = argparse.Namespace(
                    input=source,
                    output=output,
                    resume=True,
                    workers=3,
                    command=stage.__name__,
                )
                with patch(
                    f"src.data_processing.chunkwise.{stage.__name__}_record",
                    side_effect=process_record,
                ) as worker, contextlib.redirect_stderr(io.StringIO()) as terminal:
                    stage(args)
                    self.assertEqual(worker.call_count, 6)
                    stage(args)
                    self.assertEqual(worker.call_count, 6)
                self.assertIn("100%", terminal.getvalue())
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual(
                    {row["id"] for row in rows}, {str(i) for i in range(7)}
                )
                self.assertEqual(len(rows), 7)

    def test_failed_request_preserves_other_completed_requests(self) -> None:
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[2] / ".cache/tmp"
        ) as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            output = root / "output.jsonl"
            source.write_text(
                "".join(
                    json.dumps(
                        {
                            "id": str(index),
                            "people": [{"people_id": 0}, {"people_id": 1}],
                            "complete_content": [{"people_id": 0, "text": "hello"}],
                        }
                    )
                    + "\n"
                    for index in range(6)
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                input=source, output=output, resume=True, workers=3, command="generate"
            )
            barrier = threading.Barrier(3)

            def process_record(
                record: dict[str, object], args: argparse.Namespace
            ) -> dict[str, object]:
                barrier.wait(timeout=5)
                if record["id"] == "0":
                    raise RuntimeError("API request failed")
                return dict(record)

            with patch(
                "src.data_processing.chunkwise.generate_record",
                side_effect=process_record,
            ), contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(
                io.StringIO()
            ):
                with self.assertRaisesRegex(RuntimeError, "--resume"):
                    generate(args)
            self.assertEqual(
                {json.loads(line)["id"] for line in output.read_text().splitlines()},
                {"1", "2", "3", "4", "5"},
            )

    def test_generation_context_does_not_use_source_speaker_descriptions(self) -> None:
        record = {
            "id": "conversation-1",
            "num_person": 2,
            "people": [
                {"people_id": 0, "description": "automatically generated style"},
                {"people_id": 1, "description": "another generated style"},
            ],
            "complete_content": [{"people_id": 0, "text": "你好"}],
        }

        content = build_user_content(record)

        self.assertIn("Speaker identifiers:", content)
        self.assertNotIn("automatically generated style", content)
        self.assertNotIn("another generated style", content)

    def test_silence_spans_and_overlapping_speakers_are_preserved(self) -> None:
        record = {
            "id": "conversation-1",
            "num_person": 2,
            "people": [{"people_id": 0}, {"people_id": 1}],
            "complete_content": [
                {"people_id": 0, "text": "你好"},
                {"people_id": 1, "text": "你好"},
            ],
        }

        converted = chunks_to_record(
            record,
            "<S1>你好<chunk><silence>2<chunk><S1>可以吗？<S2>可以。",
            Path("dialogues.jsonl"),
        )

        chunks = converted["chunkwised_content"]
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0]["content"], {"person_0": "你好", "person_1": ""})
        self.assertEqual(chunks[1]["time"], {"time_begin": 0.32, "time_end": 0.64})
        self.assertEqual(chunks[2]["time"], {"time_begin": 0.64, "time_end": 0.96})
        self.assertEqual(
            chunks[3]["content"], {"person_0": "可以吗？", "person_1": "可以。"}
        )
        self.assertEqual(converted["time_len"], 1.28)

    def test_eight_silent_chunks_compress_to_four_contiguous_intervals(self) -> None:
        record = {
            "id": "conversation-2",
            "num_person": 2,
            "people": [{"people_id": 0}, {"people_id": 1}],
            "complete_content": [{"people_id": 0, "text": "你好"}],
        }

        converted = chunks_to_record(
            record,
            "<S1>你好<chunk><silence>8",
            Path("dialogues.jsonl"),
        )

        silent_chunks = converted["chunkwised_content"][1:]
        self.assertEqual(len(silent_chunks), 4)
        self.assertEqual(
            [chunk["time"] for chunk in silent_chunks],
            [
                {"time_begin": 0.32, "time_end": 0.96},
                {"time_begin": 0.96, "time_end": 1.6},
                {"time_begin": 1.6, "time_end": 2.24},
                {"time_begin": 2.24, "time_end": 2.88},
            ],
        )

    def test_missing_initial_speaker_marker_uses_first_source_turn(self) -> None:
        record = {
            "id": "conversation-3",
            "num_person": 2,
            "people": [{"people_id": 0}, {"people_id": 1}],
            "complete_content": [
                {"people_id": 1, "text": "你好"},
                {"people_id": 0, "text": "嗨"},
            ],
        }

        converted = chunks_to_record(
            record,
            "你好<chunk><S1>嗨",
            Path("dialogues.jsonl"),
        )

        self.assertEqual(
            converted["chunkwised_content"][0]["content"],
            {"person_0": "", "person_1": "你好"},
        )

    def test_chunk_parser_rejects_unknown_speakers(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid speaker"):
            parse_chunks("<S3>hello", 2)

    def test_format_variants_preserve_text_and_silence_counts(self) -> None:
        chunks = parse_chunks(
            "```text\n <S1>hello<S1> world<chunk><silence>1<chunk> <silence>2 <chunk>\n```",
            2,
        )
        self.assertEqual(
            chunks,
            [
                {"speakers": [{"speaker_id": 0, "text": "hello world"}]},
                {"speakers": []},
                {"speakers": []},
                {"speakers": []},
            ],
        )

    def test_ambiguous_chunks_report_the_specific_fragment(self) -> None:
        for fragment in (
            "<silence>在",
            "正文",
            "<silence>0",
            "<silence>-1",
            "<silence>1.5",
            "",
        ):
            with self.subTest(fragment=fragment), self.assertRaisesRegex(
                ValueError, "chunk 1"
            ):
                parse_chunks(f"<S1>你好<chunk>{fragment}<chunk><S2>再见", 2)

    def test_single_initial_chunk_uses_source_speaker(self) -> None:
        self.assertEqual(
            parse_chunks("你好", 2, 1),
            [{"speakers": [{"speaker_id": 1, "text": "你好"}]}],
        )


if __name__ == "__main__":
    unittest.main()
