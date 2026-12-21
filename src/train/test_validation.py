import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.qwen4_moe.modeling_qwen4_moe import load_balancing_loss_func

from src.train.objective import DuplexMetrics
from src.train.parallel_trainer import (
    ParallelSettings,
    ParallelTrainer,
    collate_windows,
)
from src.train.test_acceleration import EvaluationModel
from src.train.validation_trainer import (
    validation_router_statistics,
    validation_parameter_cache,
)
from src.dataloader.special_tokens import ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END


class CachedLinear(nn.Linear):
    def __init__(self) -> None:
        super().__init__(2, 2)
        self.reshard_after_forward = True
        self.reshard_calls = 0

    def set_reshard_after_forward(self, enabled: bool, recurse: bool) -> None:
        self.reshard_after_forward = enabled

    def reshard(self) -> None:
        self.reshard_calls += 1


class ValidationTests(unittest.TestCase):
    def test_parameter_cache_restores_shards_after_success_and_failure(self) -> None:
        for fails in (False, True):
            with self.subTest(fails=fails):
                layer = CachedLinear()
                model = nn.Sequential(layer)
                with (
                    patch("src.train.validation_trainer.FSDPModule", CachedLinear),
                    patch(
                        "src.train.validation_trainer.torch.cuda.mem_get_info",
                        return_value=(32 * 2**30, 64 * 2**30),
                    ),
                    patch(
                        "src.train.validation_trainer.torch.cuda.memory_reserved",
                        return_value=0,
                    ),
                    patch(
                        "src.train.validation_trainer.torch.cuda.memory_allocated",
                        return_value=0,
                    ),
                    patch("src.train.validation_trainer.dist.all_reduce"),
                ):
                    try:
                        with validation_parameter_cache(
                            model, (torch.device("cpu"),) * 2, 1, None
                        ) as statistics:
                            self.assertEqual(statistics["cached_modules"], 1)
                            self.assertFalse(layer.reshard_after_forward)
                            if fails:
                                raise RuntimeError("evaluation failed")
                    except RuntimeError as error:
                        self.assertEqual(str(error), "evaluation failed")
                    self.assertTrue(layer.reshard_after_forward)
                    self.assertEqual(layer.reshard_calls, 1)

    def test_parameter_cache_disabled_or_without_headroom_avoids_retaining_weights(
        self,
    ) -> None:
        for budget in (0, 1):
            layer = CachedLinear()
            with (
                patch("src.train.validation_trainer.FSDPModule", CachedLinear),
                patch(
                    "src.train.validation_trainer.torch.cuda.mem_get_info",
                    return_value=(4 * 2**30, 64 * 2**30),
                ),
                patch(
                    "src.train.validation_trainer.torch.cuda.memory_reserved",
                    return_value=0,
                ),
                patch(
                    "src.train.validation_trainer.torch.cuda.memory_allocated",
                    return_value=0,
                ),
                patch("src.train.validation_trainer.dist.all_reduce"),
            ):
                with validation_parameter_cache(
                    nn.Sequential(layer), (torch.device("cpu"),) * 2, budget, None
                ) as statistics:
                    self.assertEqual(statistics["cached_modules"], 0)
                self.assertTrue(layer.reshard_after_forward)
                self.assertEqual(layer.reshard_calls, 0)

    def test_router_statistics_match_per_sample_reference(self) -> None:
        torch.manual_seed(2026)
        devices = [torch.device("cpu")]
        if torch.cuda.device_count() >= 2:
            devices += [torch.device("cuda:0"), torch.device("cuda:1")]
        for device_count in range(1, len(devices) + 1):
            with self.subTest(devices=device_count):
                routers = tuple(
                    torch.randn(3 * 9, 7).to(devices[index % device_count])
                    for index in range(4)
                )
                attention = torch.tensor([[1] * 9, [1] * 5 + [0] * 4, [1] * 9])
                counts = torch.tensor([7, 3, 0], device=devices[-1])
                auxiliary, load = validation_router_statistics(
                    routers, attention, counts, 7, 3
                )
                expected = torch.stack(
                    [
                        load_balancing_loss_func(
                            tuple(layer.reshape(3, 9, 7)[sample] for layer in routers),
                            7,
                            3,
                            attention[sample : sample + 1],
                        ).to(counts.device)
                        for sample in range(3)
                    ]
                )
                torch.testing.assert_close(
                    auxiliary,
                    (expected * counts).sum() / counts.sum(),
                    rtol=2e-6,
                    atol=2e-6,
                )
                expected_load = torch.zeros(7, device=counts.device)
                mask = (attention * counts.gt(0).cpu().unsqueeze(1)).flatten()
                for layer in routers:
                    selected = layer.topk(3, dim=-1).indices.to(counts.device)
                    expected_load.scatter_add_(
                        0,
                        selected.flatten(),
                        mask.to(counts.device).float().repeat_interleave(3),
                    )
                torch.testing.assert_close(load, expected_load, rtol=0, atol=0)

    def test_empty_supervision_is_finite_and_has_no_diagnostic_load(self) -> None:
        routers = (torch.randn(8, 4), torch.randn(8, 4))
        auxiliary, load = validation_router_statistics(
            routers, torch.ones(2, 4), torch.zeros(2), 4, 2
        )
        self.assertEqual(auxiliary.item(), 0)
        self.assertEqual(load.sum().item(), 0)

    def test_fast_validation_preserves_loss_and_metrics(self) -> None:
        windows = [
            {
                "input_ids": [1, ASSISTANT_BEGIN, 3, ASSISTANT_END, CHUNK_END],
                "labels": [-100, ASSISTANT_BEGIN, 3, ASSISTANT_END, CHUNK_END],
            },
            {"input_ids": [4, CHUNK_END], "labels": [-100, CHUNK_END]},
            {"input_ids": [7, CHUNK_END], "labels": [-100, -100]},
        ]
        baseline = None
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            for enabled in (False, True):
                trainer = object.__new__(ParallelTrainer)
                trainer.settings = ParallelSettings(
                    Path("model"),
                    Path("data"),
                    Path(directory),
                    fast_validation_router=enabled,
                )
                trainer.model = EvaluationModel().eval()
                trainer.devices = (torch.device("cpu"),) * 2
                trainer.metrics = DuplexMetrics(torch.device("cpu"), 4)
                trainer.collect_metrics = True
                loss = trainer.loss(collate_windows(windows), 1, 1)
                scores = trainer.metrics.compute()
                if baseline is None:
                    baseline = (loss, scores)
                else:
                    torch.testing.assert_close(loss, baseline[0])
                    self.assertEqual(set(scores), set(baseline[1]))
                    for name, value in scores.items():
                        self.assertAlmostEqual(
                            value, baseline[1][name], places=5, msg=name
                        )
                trainer.model.train()
                with patch(
                    "src.train.parallel_trainer.validation_router_statistics"
                ) as statistics:
                    trainer.loss(collate_windows(windows), 1, 1)
                    statistics.assert_not_called()


if __name__ == "__main__":
    unittest.main()
