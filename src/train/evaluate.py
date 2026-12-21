import argparse
from pathlib import Path

from src.train.streaming import evaluate_streaming


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate duplex generation with model-generated history."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=32)
    parser.add_argument("--chunk-limit", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    evaluate_streaming(
        args.model,
        args.base_model,
        args.source,
        args.split_manifest,
        args.output,
        args.sample_limit,
        args.chunk_limit,
        args.max_tokens,
        args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
