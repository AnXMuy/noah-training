import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from src.train.export_parallel import export_checkpoint


class ExportParallelTests(unittest.TestCase):
    def test_export_preserves_transformers_index_metadata(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            base = root / "base"
            checkpoint = root / "checkpoint"
            output = root / "export"
            base.mkdir()
            checkpoint.mkdir()
            base_index = {
                "metadata": {"total_size": 16},
                "weight_map": {"lm_head.weight": "base.safetensors"},
            }
            save_file({"lm_head.weight": torch.zeros(2, 2)}, base / "base.safetensors")
            (base / "model.safetensors.index.json").write_text(json.dumps(base_index))
            (checkpoint / "_COMPLETE.json").write_text(
                json.dumps(
                    {
                        "configuration": {"split_layer": 0},
                        "world_size": 2,
                    }
                )
            )
            for rank in range(2):
                torch.save(
                    {"parameters": {"lm_head.weight": torch.ones(1, 2) * rank}},
                    checkpoint / f"rank-{rank}.pt",
                )

            export_checkpoint(checkpoint, base, output)

            exported_index = json.loads(
                (output / "model.safetensors.index.json").read_text()
            )
            self.assertEqual(exported_index["metadata"], base_index["metadata"])
            self.assertEqual(
                exported_index["weight_map"]["lm_head.weight"],
                "trained-text-00001.safetensors",
            )

    def test_export_rejects_mismatched_hybrid_replicas_before_output(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            base = root / "base"
            checkpoint = root / "checkpoint"
            output = root / "export"
            base.mkdir()
            checkpoint.mkdir()
            save_file({"lm_head.weight": torch.zeros(4, 2)}, base / "base.safetensors")
            (base / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": 32},
                        "weight_map": {"lm_head.weight": "base.safetensors"},
                    }
                )
            )
            (checkpoint / "_COMPLETE.json").write_text(
                json.dumps(
                    {
                        "configuration": {
                            "split_layer": 0,
                            "shard_group_size": 2,
                        },
                        "world_size": 4,
                    }
                )
            )
            for rank, value in enumerate((1.0, 2.0, 1.0, 3.0)):
                torch.save(
                    {"parameters": {"lm_head.weight": torch.full((2, 2), value)}},
                    checkpoint / f"rank-{rank}.pt",
                )

            with self.assertRaisesRegex(ValueError, "Replicated checkpoint shards"):
                export_checkpoint(checkpoint, base, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
