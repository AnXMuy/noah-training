import argparse
import json
import sys

from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize training output for the terminal."
    )
    parser.add_argument("--interval", type=int, default=10)
    arguments = parser.parse_args()
    if arguments.interval < 1:
        parser.error("--interval must be positive")
    with tqdm(total=None, desc="Training", unit="step", dynamic_ncols=True) as progress:
        has_training_step = False
        for line in sys.stdin:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if "Error:" in line or "Exception:" in line:
                    progress.write(line.strip())
                continue
            if not isinstance(record, dict):
                continue
            if "max_steps" in record:
                progress.total = record["max_steps"]
            if "validation_progress" in record:
                progress.write(
                    f"Validation {record['validation_progress']} "
                    f"{record['completed_batches']}/{record['total_batches']} batches "
                    f"elapsed={record['elapsed_seconds']:.1f}s "
                    f"eta={record['eta_seconds']:.1f}s"
                )
            elif "recovery_eval_loss" in record:
                progress.write(
                    f"Recovery validation step={record['step']} "
                    f"loss={record['recovery_eval_loss']:.5f} "
                    f"seconds={record['recovery_validation_seconds']:.1f}"
                )
            elif "validation_total_seconds" in record:
                progress.write(
                    f"Validation total={record['validation_total_seconds']:.1f}s "
                    f"cached_modules={record['cached_modules']} "
                    f"cached_parameter_gib={record['cached_parameter_gib']:.2f}"
                )
            elif "generation_seconds" in record:
                progress.write(f"Generation seconds={record['generation_seconds']:.1f}")
            elif "checkpoint_seconds" in record:
                progress.write(f"Checkpoint seconds={record['checkpoint_seconds']:.1f}")
            elif "eval_loss" in record and "step" in record:
                details = " ".join(
                    f"{name}={record[name]:.4f}"
                    for name in (
                        "text_loss",
                        "text_first_loss",
                        "speak_recall",
                        "speak_f1",
                        "silence_f1",
                        "decision_macro_f1",
                        "decision_balanced_accuracy",
                    )
                    if name in record
                )
                progress.write(
                    f"Validation step={record['step']} loss={record['eval_loss']:.5f}"
                    + (f" {details}" if details else "")
                    + (
                        f" seconds={record['validation_seconds']:.1f}"
                        if "validation_seconds" in record
                        else ""
                    )
                )
            elif "loss" in record and "step" in record:
                step = record["step"]
                if not has_training_step:
                    progress.reset(total=progress.total)
                    progress.n = step - 1
                    progress.initial = step - 1
                    has_training_step = True
                epoch_summary = ""
                if "epoch" in record and "epoch_percent" in record:
                    epoch_summary = (
                        f"epoch={record['epoch']} ({record['epoch_percent']:.1f}%) "
                    )
                progress.set_postfix_str(
                    f"{epoch_summary}loss={record['loss']:.5f}", refresh=False
                )
                progress.update(step - progress.n)
                if step == 1 or step % arguments.interval == 0:
                    progress.write(
                        f"Train step={step} {epoch_summary}loss={record['loss']:.5f} "
                        f"lr={record['learning_rate']:.3g} "
                        f"grad_norm={record['grad_norm']:.3f} "
                        f"seconds={record['seconds']:.1f}"
                    )


if __name__ == "__main__":
    main()
