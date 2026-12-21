import argparse
from pathlib import Path

from src.train.recovery_trainer import evaluate_recovery


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate recovery after silence with model-generated history."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--encoded-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=8)
    parser.add_argument(
        "--gap-lengths", type=int, nargs="+", default=(0, 10, 20, 30, 60, 120, 300)
    )
    parser.add_argument("--prior-chunk-limit", type=int, default=64)
    parser.add_argument("--following-chunk-limit", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--recovery-grace-chunks", type=int, default=16)
    arguments = vars(parser.parse_args())
    arguments["gap_lengths"] = tuple(arguments["gap_lengths"])
    arguments["model_path"] = arguments.pop("model")
    evaluate_recovery(**arguments)


if __name__ == "__main__":
    main()
