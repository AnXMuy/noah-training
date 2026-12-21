import json
import subprocess
import sys
import unittest
from pathlib import Path


class ConsoleTests(unittest.TestCase):
    def test_progress_reports_epoch_and_total_steps(self) -> None:
        record = {
            "step": 10,
            "max_steps": 20,
            "epoch": 2,
            "epoch_percent": 25.0,
            "loss": 1.5,
            "learning_rate": 1e-5,
            "grad_norm": 0.5,
            "seconds": 2.0,
        }
        completed = subprocess.run(
            [sys.executable, "-m", "src.train.console"],
            cwd=Path(__file__).resolve().parents[2],
            input=json.dumps(record) + "\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertIn("epoch=2 (25.0%)", completed.stdout)
        self.assertIn("50%", completed.stderr)
        self.assertIn("10/20", completed.stderr)

    def test_resume_and_epoch_boundary_preserve_progress(self) -> None:
        records = [
            {"max_steps": 100},
            {
                "step": 80,
                "epoch": 4,
                "epoch_percent": 100.0,
                "loss": 1.5,
                "learning_rate": 1e-5,
                "grad_norm": 0.5,
                "seconds": 2.0,
            },
            {
                "step": 81,
                "epoch": 5,
                "epoch_percent": 2.5,
                "loss": 1.4,
                "learning_rate": 1e-5,
                "grad_norm": 0.4,
                "seconds": 2.0,
            },
            {
                "step": 81,
                "eval_loss": 1.3,
                "text_loss": 2.1,
                "text_first_loss": 2.5,
                "speak_recall": 0.2,
                "decision_macro_f1": 0.4,
            },
        ]
        completed = subprocess.run(
            [sys.executable, "-m", "src.train.console", "--interval", "1"],
            cwd=Path(__file__).resolve().parents[2],
            input="\n".join(json.dumps(record) for record in records) + "\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertIn("epoch=4 (100.0%)", completed.stdout)
        self.assertIn("epoch=5 (2.5%)", completed.stdout)
        self.assertIn("81/100", completed.stderr)
        self.assertIn("Validation step=81 loss=1.30000", completed.stdout)
        self.assertIn("text_loss=2.1000", completed.stdout)
        self.assertIn("text_first_loss=2.5000", completed.stdout)
        self.assertIn("speak_recall=0.2000", completed.stdout)
        self.assertIn("decision_macro_f1=0.4000", completed.stdout)

    def test_validation_stages_are_visible_without_advancing_training(self) -> None:
        records = [
            {"max_steps": 100},
            {
                "step": 20,
                "validation_progress": "original",
                "completed_batches": 37,
                "total_batches": 364,
                "elapsed_seconds": 10.0,
                "eta_seconds": 88.4,
            },
            {
                "step": 20,
                "recovery_eval_loss": 0.6,
                "recovery_validation_seconds": 4.0,
            },
            {"step": 20, "generation_seconds": 5.0},
            {
                "step": 20,
                "validation_total_seconds": 110.0,
                "cached_modules": 5,
                "cached_parameter_gib": 30.0,
            },
            {"step": 20, "checkpoint_seconds": 186.0},
        ]
        completed = subprocess.run(
            [sys.executable, "-m", "src.train.console"],
            cwd=Path(__file__).resolve().parents[2],
            input="\n".join(json.dumps(record) for record in records) + "\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertIn("37/364 batches elapsed=10.0s eta=88.4s", completed.stdout)
        self.assertIn("Recovery validation step=20 loss=0.60000", completed.stdout)
        self.assertIn("Generation seconds=5.0", completed.stdout)
        self.assertIn("Validation total=110.0s", completed.stdout)
        self.assertIn("Checkpoint seconds=186.0", completed.stdout)
        self.assertNotIn("20/100", completed.stderr)

    def test_legacy_logs_and_errors_remain_visible(self) -> None:
        record = {
            "step": 1,
            "loss": 2.0,
            "learning_rate": 1e-5,
            "grad_norm": 0.5,
            "seconds": 2.0,
        }
        completed = subprocess.run(
            [sys.executable, "-m", "src.train.console"],
            cwd=Path(__file__).resolve().parents[2],
            input="[]\nstartup\n" + json.dumps(record) + "\nRuntimeError: failed\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertIn("Train step=1 loss=2.00000", completed.stdout)
        self.assertIn("RuntimeError: failed", completed.stdout)
        self.assertNotIn("epoch=", completed.stdout)


if __name__ == "__main__":
    unittest.main()
