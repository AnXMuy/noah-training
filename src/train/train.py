import argparse
import sys
from pathlib import Path

from .trainer import DuplexSft, prepare_training_data
from .concatenation_trainer import ConcatenationSettings


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        parser = argparse.ArgumentParser(
            description="Encode standard duplex JSONL and persist dialogue-level splits."
        )
        parser.add_argument("--source", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--max-tokens", type=int, default=2048)
        parser.add_argument("--overlap-tokens", type=int, default=512)
        parser.add_argument("--seed", type=int, default=1205)
        parser.add_argument("--workers", type=int, default=8)
        parser.add_argument("--concatenate-conversations", action="store_true")
        parser.add_argument("--balance-sources", action="store_true")
        parser.add_argument("--silence-min", type=int, default=50)
        parser.add_argument("--silence-max", type=int, default=100)
        args = parser.parse_args(sys.argv[2:])
        prepare_training_data(
            args.source,
            args.output,
            args.model,
            args.max_tokens,
            args.seed,
            args.overlap_tokens,
            args.workers,
            (
                ConcatenationSettings(
                    args.silence_min,
                    args.silence_max,
                    within_source=args.balance_sources,
                )
                if args.concatenate_conversations
                else None
            ),
            args.balance_sources,
        )
    else:
        DuplexSft(sys.argv[1:]).main()


if __name__ == "__main__":
    main()
