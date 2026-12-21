import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn.functional as functional
from datasets import Dataset
from torch import nn
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeCausalLMOutputWithPast,
    load_balancing_loss_func,
)
from transformers.trainer_pt_utils import DistributedLengthGroupedSampler

from src.dataloader.special_tokens import ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END
from src.train.objective import DuplexMetrics, weighted_causal_objective
from src.train.parallel import clip_gradients
from src.train.train_parallel import main
from src.train.parallel_state import ShardedAdamW
from src.train.parallel_trainer import (
    ParallelSettings,
    ParallelTrainer,
    collate_windows,
)


class EvaluationModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_experts=4, num_experts_per_tok=2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool,
        output_router_logits: bool,
        logits_to_keep: torch.Tensor | int,
    ) -> Qwen4MoeCausalLMOutputWithPast:
        logits = (input_ids.unsqueeze(-1) * torch.arange(CHUNK_END + 1)).float().sin()
        routers = tuple(
            (input_ids.flatten().unsqueeze(-1) * torch.arange(4) + layer).float().cos()
            for layer in range(2)
        )
        auxiliary = load_balancing_loss_func(routers, 4, 2, attention_mask)
        return Qwen4MoeCausalLMOutputWithPast(
            logits=(
                logits[logits_to_keep]
                if isinstance(logits_to_keep, torch.Tensor)
                else logits
            ),
            router_logits=routers,
            aux_loss=auxiliary,
        )


class AccelerationTests(unittest.TestCase):
    def test_default_validation_batch_size_preserves_requested_batch_two(
        self,
    ) -> None:
        with (
            patch(
                "sys.argv",
                [
                    "train_parallel",
                    "--model",
                    "model",
                    "--encoded-data",
                    "data",
                    "--output-dir",
                    "output",
                ],
            ),
            patch("src.train.train_parallel.ParallelTrainer") as trainer_class,
        ):
            main()
        self.assertEqual(trainer_class.call_args.args[0].eval_batch_size, 2)

    def test_validation_batching_preserves_loss_and_all_statistics(self) -> None:
        windows = [
            {
                "input_ids": [1, ASSISTANT_BEGIN, 3, ASSISTANT_END, CHUNK_END],
                "labels": [-100, ASSISTANT_BEGIN, 3, ASSISTANT_END, CHUNK_END],
            },
            {"input_ids": [4, CHUNK_END, CHUNK_END], "labels": [-100, -100, CHUNK_END]},
            {
                "input_ids": [2, ASSISTANT_BEGIN, 3, 6, ASSISTANT_END, CHUNK_END],
                "labels": [-100, ASSISTANT_BEGIN, 3, 6, ASSISTANT_END, CHUNK_END],
            },
            {"input_ids": [7, CHUNK_END], "labels": [-100, CHUNK_END]},
            {
                "input_ids": [6, ASSISTANT_BEGIN, 2, ASSISTANT_END, CHUNK_END],
                "labels": [-100, -100, 2, ASSISTANT_END, CHUNK_END],
            },
        ]
        reference = None
        for world_size, batch_size in ((1, 1), (1, 2), (1, 3), (2, 2), (4, 3)):
            totals = []
            statistics = []
            for rank in range(world_size):
                with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
                    trainer = object.__new__(ParallelTrainer)
                    trainer.settings = ParallelSettings(
                        Path("model"),
                        Path("data"),
                        Path(directory),
                        eval_batch_size=batch_size,
                    )
                    trainer.model = EvaluationModel()
                    trainer.devices = (torch.device("cpu"),) * 2
                    trainer.metrics = DuplexMetrics(torch.device("cpu"), 4)
                    trainer.validation_data = Dataset.from_list(windows)
                    trainer.rank = rank
                    trainer.world_size = world_size
                    trainer.output_group = None
                    trainer.progress = {"step": 0}
                    with (
                        redirect_stdout(io.StringIO()),
                        patch(
                            "src.train.parallel_trainer.dist.all_reduce",
                            side_effect=lambda tensor, **kwargs: totals.append(
                                tensor.clone()
                            ),
                        ),
                        patch.object(
                            trainer,
                            "generate",
                            side_effect=lambda value: statistics.append(
                                torch.cat(
                                    (
                                        trainer.metrics.categories.flatten(),
                                        trainer.metrics.text_positions.flatten(),
                                        trainer.metrics.decisions.flatten(),
                                        trainer.metrics.expert_load,
                                        trainer.metrics.auxiliary,
                                    )
                                )
                            ),
                        ),
                    ):
                        trainer.evaluate()
                    self.assertTrue(trainer.model.training)
            actual = (torch.stack(totals).sum(0), torch.stack(statistics).sum(0))
            if reference is None:
                reference = actual
            else:
                with self.subTest(world_size=world_size, batch_size=batch_size):
                    for observed, expected in zip(actual, reference, strict=True):
                        torch.testing.assert_close(
                            observed, expected, rtol=2e-6, atol=2e-6
                        )

    def test_foreach_clipping_matches_global_fp32_norm(self) -> None:
        torch.manual_seed(26)
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 2))
        gradients = []
        for parameter in model.parameters():
            parameter.grad = torch.randn_like(parameter)
            gradients.append(parameter.grad.clone())
        expected_norm = torch.cat([gradient.flatten() for gradient in gradients]).norm()
        factor = (1 / (expected_norm + 1e-6)).clamp(max=1)
        with patch("src.train.parallel.dist.all_reduce"):
            actual_norm = clip_gradients(model, 1.0, torch.device("cpu"), None)
        self.assertAlmostEqual(actual_norm, expected_norm.item(), places=5)
        for parameter, gradient in zip(model.parameters(), gradients, strict=True):
            torch.testing.assert_close(parameter.grad, gradient * factor)

    def test_selected_projection_preserves_weighted_loss_gradients_and_metrics(
        self,
    ) -> None:
        torch.manual_seed(23)
        labels = torch.tensor(
            [
                [-100, ASSISTANT_BEGIN, 7, ASSISTANT_END, CHUNK_END, -100, CHUNK_END],
                [-100, CHUNK_END, -100, ASSISTANT_BEGIN, 8, ASSISTANT_END, CHUNK_END],
            ]
        )
        shifted = functional.pad(labels[:, 1:], (0, 1), value=-100)
        mask = shifted.ne(-100)
        dense = torch.randn(2, 7, CHUNK_END + 1, requires_grad=True)
        selected_source = dense.detach().clone().requires_grad_()
        weights = (0.7, 1.2, 0.8, 1.5)
        expected_losses = functional.cross_entropy(
            dense.float().reshape(-1, dense.shape[-1]),
            shifted.flatten(),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(shifted)
        controls = [
            shifted.eq(token) for token in (ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END)
        ]
        categories = [mask & ~(controls[0] | controls[1] | controls[2]), *controls]
        auxiliary = torch.tensor(0.5)
        expected = (
            (
                sum(
                    (expected_losses * category).sum() * weight
                    for category, weight in zip(categories, weights, strict=True)
                )
                + 0.001 * auxiliary * mask.sum()
            )
            * 2
            / 37
        )
        reference_metrics = DuplexMetrics(torch.device("cpu"), 4)
        reference_metrics.update(
            expected_losses.detach(),
            shifted,
            dense.detach().argmax(-1),
            categories,
            None,
            torch.ones_like(labels),
            auxiliary,
            2,
        )
        actual_metrics = DuplexMetrics(torch.device("cpu"), 4)
        actual = weighted_causal_objective(
            Qwen4MoeCausalLMOutputWithPast(
                logits=selected_source[mask], aux_loss=auxiliary
            ),
            labels,
            torch.ones_like(labels),
            weights,
            0.001,
            2,
            actual_metrics,
            37,
            2,
        )
        expected.backward()
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(selected_source.grad, dense.grad)
        self.assertEqual(actual_metrics.compute(), reference_metrics.compute())

    def test_disabled_metrics_preserve_dense_loss(self) -> None:
        torch.manual_seed(24)
        labels = torch.tensor([[-100, 2, -100, 5]])
        logits = torch.randn(1, 4, 8, requires_grad=True)
        outputs = Qwen4MoeCausalLMOutputWithPast(logits=logits)
        expected = weighted_causal_objective(
            outputs,
            labels,
            torch.ones_like(labels),
            (1.0,) * 4,
            0.001,
            2,
            DuplexMetrics(torch.device("cpu"), 4),
        )
        actual = weighted_causal_objective(
            outputs,
            labels,
            torch.ones_like(labels),
            (1.0,) * 4,
            0.001,
            2,
            None,
        )
        torch.testing.assert_close(actual, expected)

    def test_empty_selected_projection_has_zero_loss_and_gradient(self) -> None:
        logits = torch.empty(0, 8, requires_grad=True)
        metrics = DuplexMetrics(torch.device("cpu"), 4)
        loss = weighted_causal_objective(
            Qwen4MoeCausalLMOutputWithPast(logits=logits, aux_loss=torch.tensor(3.0)),
            torch.full((1, 4), -100),
            torch.zeros(1, 4),
            (1.0,) * 4,
            0.001,
            2,
            metrics,
            9,
            4,
        )
        loss.backward()
        self.assertEqual((loss.item(), logits.grad.numel()), (0.0, 0))

    def test_trainer_selects_prediction_positions_on_output_device(self) -> None:
        trainer = object.__new__(ParallelTrainer)
        trainer.settings = ParallelSettings(Path("model"), Path("data"), Path("run"))
        trainer.devices = (torch.device("cpu"), torch.device("cpu"))
        trainer.collect_metrics = False
        trainer.model = MagicMock()
        trainer.model.config.num_experts_per_tok = 2
        trainer.model.return_value = Qwen4MoeCausalLMOutputWithPast(
            logits=torch.randn(2, 8)
        )
        batch = collate_windows(
            [{"input_ids": [1, 2, 3, 4], "labels": [-100, 2, -100, 4]}]
        )
        loss = trainer.loss(batch, 2, 1)
        torch.testing.assert_close(
            trainer.model.call_args.kwargs["logits_to_keep"],
            torch.tensor([[True, False, True, False]]),
        )
        self.assertTrue(torch.isfinite(loss))

    def test_metrics_interval_keeps_per_step_loss_and_progress(self) -> None:
        trainer = object.__new__(ParallelTrainer)
        trainer.settings = ParallelSettings(
            Path("model"),
            Path("data"),
            Path("run"),
            max_steps=3,
            micro_batch_size=1,
            accumulation_steps=1,
            metrics_steps=2,
        )
        trainer.training_data = Dataset.from_dict(
            {"input_ids": [[1, 2]] * 4, "labels": [[-100, 2]] * 4}
        )
        trainer.rank = 0
        trainer.world_size = 1
        trainer.devices = (torch.device("cpu"), torch.device("cpu"))
        trainer.input_group = None
        trainer.shard_group = None
        trainer.modules = []
        trainer.output_group = None
        trainer.model = nn.Linear(1, 1)
        trainer.optimizer = MagicMock()
        trainer.metrics = MagicMock()
        trainer.metrics.compute.return_value = {"text_loss": 0.5}
        trainer.progress = {
            "step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "best_checkpoint": None,
        }
        trainer.configuration = {}
        output = io.StringIO()
        with (
            redirect_stdout(output),
            patch.object(
                trainer, "loss", side_effect=lambda *args: trainer.model.weight.sum()
            ),
            patch("src.train.parallel_trainer.clip_gradients", return_value=0.5),
            patch("src.train.parallel_trainer.dist.all_reduce"),
            patch("src.train.parallel_trainer.dist.barrier"),
            patch("src.train.parallel_trainer.dist.destroy_process_group"),
            patch("src.train.parallel_trainer.save_checkpoint"),
            patch("src.train.parallel_trainer.rotate_checkpoints"),
            patch("torch.cuda.max_memory_allocated", return_value=0),
        ):
            trainer.train()
        records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(
            [record["step"] for record in records if "text_loss" in record], [1, 2]
        )
        self.assertEqual(
            [record["step"] for record in records if "loss" in record], [1, 2, 3]
        )

    def test_grouped_sampler_is_deterministic_and_disjoint_across_ranks(self) -> None:
        lengths = [32, 3, 7, 11, 64, 8, 19, 128] * 8
        samplers = [
            DistributedLengthGroupedSampler(
                batch_size=8,
                lengths=lengths,
                num_replicas=4,
                rank=rank,
                seed=1205,
                drop_last=True,
            )
            for rank in range(4)
        ]
        indices = [list(sampler) for sampler in samplers]
        self.assertEqual(len(set(sum(indices, []))), len(lengths))
        self.assertEqual(list(samplers[0]), indices[0])
        samplers[0].set_epoch(1)
        self.assertNotEqual(list(samplers[0]), indices[0])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_fused_adam_preserves_fp32_states_across_resume(self) -> None:
        torch.manual_seed(25)
        model = nn.Linear(16777223, 1, bias=False, device="cuda", dtype=torch.bfloat16)
        reference = nn.Linear(
            16777223, 1, bias=False, device="cuda", dtype=torch.bfloat16
        )
        reference.load_state_dict(model.state_dict())
        actual = ShardedAdamW(model, fused=True)
        expected = ShardedAdamW(reference, fused=False)
        for step in range(4):
            gradient = torch.randn_like(model.weight)
            model.weight.grad = gradient
            reference.weight.grad = gradient.clone()
            actual.step(1e-3)
            expected.step(1e-3)
            if step == 1:
                restored = ShardedAdamW(model, fused=True)
                restored.states = actual.states
                restored.step_number = actual.step_number
                actual = restored
        for name in ("master", "first", "second"):
            torch.testing.assert_close(
                actual.states["weight"][name],
                expected.states["weight"][name],
                rtol=3e-5,
                atol=1e-7,
            )
        torch.testing.assert_close(
            model.weight, reference.weight, rtol=0.008, atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
