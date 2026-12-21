import argparse
from pathlib import Path

from src.train.parallel_trainer import ParallelSettings, ParallelTrainer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train FSDP duplex replicas with optional optimizer state offload."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--encoded-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument(
        "--sharding-strategy",
        choices=("hybrid", "full"),
        default="hybrid",
        help="Hybrid shards within each node and replicates between nodes. Full shards across all ranks.",
    )
    parser.add_argument("--gpus-per-process", type=int, choices=(1, 2), default=2)
    parser.add_argument("--optimizer-gpu-budget-gib", type=float, default=-1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument(
        "--validation-cache-gib",
        type=float,
        default=16.0,
        help="Maximum unsharded parameter cache per GPU during validation. Zero disables it.",
    )
    parser.add_argument("--recovery-validation-limit", type=int, default=64)
    parser.add_argument("--metrics-steps", type=int, default=10)
    parser.add_argument(
        "--fast-validation-router",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Vectorize validation router statistics while preserving per-window auxiliary loss.",
    )
    parser.add_argument(
        "--supervised-logits-only", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--fused-optimizer", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--group-by-length", action="store_true")
    parser.add_argument("--balance-sources", action="store_true")
    parser.add_argument("--generation-samples", type=int, default=4)
    parser.add_argument("--generation-max-new-tokens", type=int, default=64)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--split-layer", type=int)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument(
        "--loss-weights", type=float, nargs=4, default=(1.0, 1.0, 1.0, 1.0)
    )
    arguments = vars(parser.parse_args())
    arguments["loss_weights"] = tuple(arguments["loss_weights"])
    ParallelTrainer(ParallelSettings(**arguments)).train()


if __name__ == "__main__":
    main()
