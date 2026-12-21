import json
import os
import shutil
import unittest
from pathlib import Path

import torch.distributed as dist

from src.train.distributed_trainer import verify_shared_training_run


class DistributedPreflightTests(unittest.TestCase):
    @unittest.skipUnless("LOCAL_RANK" in os.environ, "Run with torch.distributed.run.")
    def test_shared_and_separate_outputs(self) -> None:
        dist.init_process_group("gloo")
        rank = dist.get_rank()
        root = Path(".cache/datav2_1219/distributed-fixture").resolve()
        if rank == 0:
            root.mkdir(parents=True, exist_ok=True)
            (root / "config.json").write_text("{}")
            (root / "split_manifest.json").write_text("{}")
        dist.barrier()
        verify_shared_training_run(root, root, root / "shared", "{}")
        with self.assertRaisesRegex(ValueError, "share the output directory"):
            verify_shared_training_run(root, root, root / f"node-{rank}", "{}")
        with self.assertRaisesRegex(ValueError, "differ across ranks"):
            verify_shared_training_run(
                root, root, root / "shared", json.dumps({"rank": rank})
            )
        dist.barrier()
        if rank == 0:
            shutil.rmtree(root)
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
