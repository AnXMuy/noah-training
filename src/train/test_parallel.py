import json
import io
import math
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
import torch.nn.functional as functional
from datasets import Dataset, load_from_disk
from safetensors.torch import save_file
from torch import nn
from transformers.models.qwen4_moe.configuration_qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

from src.dataloader.special_tokens import (
    ASSISTANT_BEGIN,
    ASSISTANT_END,
    CHUNK_BEGIN,
    CHUNK_END,
)
from src.train.objective import DuplexMetrics, weighted_causal_objective
from src.train.parallel import PartitionedEmbedding, build_parallel_model, local_tensor
from src.train.validation_trainer import validation_parameter_cache
from src.train.parallel_state import (
    ShardedAdamW,
    restore_checkpoint,
    rotate_checkpoints,
    save_checkpoint,
)
from src.train.parallel_trainer import (
    ParallelSettings,
    ParallelTrainer,
    select_generation_positions,
)


class ParallelTests(unittest.TestCase):
    def test_epoch_logging_tracks_accumulation_and_resume(self) -> None:
        for initial_step, epoch, batch, expected in (
            (0, 0, 0, [(1, 80.0), (2, 60.0), (3, 40.0)]),
            (5, 2, 3, [(4, 40.0), (5, 20.0), (5, 100.0)]),
        ):
            with self.subTest(initial_step=initial_step):
                trainer = object.__new__(ParallelTrainer)
                trainer.settings = ParallelSettings(
                    model=Path("unused"),
                    encoded_data=Path("unused"),
                    output_dir=Path("unused"),
                    max_steps=initial_step + 3,
                )
                trainer.training_data = Dataset.from_dict(
                    {"input_ids": [[1, 2]] * 10, "labels": [[-100, 2]] * 10}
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
                trainer.metrics.compute.return_value = {}
                trainer.progress = {
                    "step": initial_step,
                    "epoch": epoch,
                    "batch_in_epoch": batch,
                    "best_checkpoint": None,
                }
                trainer.configuration = {}
                output = io.StringIO()
                with (
                    redirect_stdout(output),
                    patch.object(
                        trainer,
                        "loss",
                        side_effect=lambda *args: trainer.model.weight.sum(),
                    ) as loss,
                    patch(
                        "src.train.parallel_trainer.clip_gradients", return_value=0.5
                    ),
                    patch("src.train.parallel_trainer.dist.all_reduce"),
                    patch("src.train.parallel_trainer.dist.barrier"),
                    patch("src.train.parallel_trainer.dist.destroy_process_group"),
                    patch("src.train.parallel_trainer.save_checkpoint"),
                    patch("src.train.parallel_trainer.rotate_checkpoints"),
                    patch("torch.cuda.max_memory_allocated", return_value=0),
                ):
                    trainer.train()
                records = [
                    record
                    for line in output.getvalue().splitlines()
                    if "epoch" in (record := json.loads(line))
                ]
                self.assertEqual(
                    [(record["epoch"], record["epoch_percent"]) for record in records],
                    expected,
                )
                self.assertEqual(loss.call_count, 12)
                self.assertEqual(trainer.optimizer.step.call_count, 3)

    def test_step_budget_covers_one_epoch(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            (root / "split_manifest.json").write_text("{}")
            windows = Dataset.from_dict(
                {
                    "input_ids": [[1, 2]] * 29,
                    "labels": [[-100, 2]] * 29,
                    "source_id": [index % 5 for index in range(29)],
                }
            )
            settings = ParallelSettings(
                model=root,
                encoded_data=root,
                output_dir=root,
                max_steps=1,
                stop_after_steps=1,
                micro_batch_size=2,
                accumulation_steps=3,
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "RANK": "1",
                        "LOCAL_RANK": "1",
                        "WORLD_SIZE": "2",
                        "LOCAL_WORLD_SIZE": "2",
                    },
                ),
                patch("torch.cuda.device_count", return_value=4),
                patch("torch.cuda.set_device"),
                patch("torch.cuda.device", side_effect=lambda *_args: nullcontext()),
                patch("torch.cuda.manual_seed_all"),
                patch("src.train.parallel_trainer.dist.init_process_group"),
                patch("src.train.parallel_trainer.dist.new_group"),
                patch("src.train.parallel_trainer.verify_shared_training_run"),
                patch(
                    "src.train.parallel_trainer.build_parallel_model",
                    return_value=(
                        MagicMock(),
                        [MagicMock()],
                        {"split_layer": 1, "shard_group_size": 2, "replica_count": 1},
                    ),
                ),
                patch("src.train.parallel_trainer.ShardedAdamW"),
                patch(
                    "src.train.parallel_trainer.load_from_disk", return_value=windows
                ),
                patch("src.train.parallel_trainer.AutoTokenizer.from_pretrained"),
                patch("src.train.parallel_trainer.DuplexMetrics"),
            ):
                trainer = ParallelTrainer(settings)
                balanced_trainer = ParallelTrainer(
                    replace(settings, balance_sources=True)
                )
            self.assertEqual(
                (
                    balanced_trainer.settings.max_steps,
                    balanced_trainer.settings.stop_after_steps,
                ),
                (5, 5),
            )
            self.assertEqual(
                (trainer.configuration["max_steps"], trainer.settings.stop_after_steps),
                (3, 3),
            )

    def test_early_stopping_waits_for_first_complete_epoch(self) -> None:
        for epoch, batch, accumulation, expected_step in (
            (0, 0, 1, 5),
            (0, 2, 1, 3),
            (0, 0, 2, 3),
            (1, 0, 1, 1),
        ):
            with self.subTest(epoch=epoch, batch=batch, accumulation=accumulation):
                with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
                    trainer = object.__new__(ParallelTrainer)
                    trainer.settings = ParallelSettings(
                        model=Path("unused"),
                        encoded_data=Path("unused"),
                        output_dir=Path(directory),
                        max_steps=10,
                        micro_batch_size=1,
                        accumulation_steps=accumulation,
                        eval_steps=1,
                        save_steps=2,
                        early_stopping_patience=1,
                    )
                    trainer.training_data = Dataset.from_dict(
                        {"input_ids": [[1, 2]] * 5, "labels": [[-100, 2]] * 5}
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
                    trainer.metrics.compute.return_value = {}
                    trainer.progress = {
                        "step": 0,
                        "epoch": epoch,
                        "batch_in_epoch": batch,
                        "best_loss": 0.1,
                        "best_checkpoint": "checkpoint-0",
                        "early_stop_bad_evals": 0,
                    }
                    trainer.configuration = {}
                    with (
                        redirect_stdout(io.StringIO()),
                        patch.object(
                            trainer,
                            "loss",
                            side_effect=lambda *args: trainer.model.weight.sum(),
                        ),
                        patch.object(trainer, "evaluate", return_value=1.0),
                        patch(
                            "src.train.parallel_trainer.clip_gradients",
                            return_value=0.5,
                        ),
                        patch("src.train.parallel_trainer.dist.all_reduce"),
                        patch("src.train.parallel_trainer.dist.barrier"),
                        patch("src.train.parallel_trainer.dist.destroy_process_group"),
                        patch("src.train.parallel_trainer.save_checkpoint") as save,
                        patch("src.train.parallel_trainer.restore_checkpoint"),
                        patch("src.train.parallel_trainer.rotate_checkpoints"),
                        patch("torch.cuda.max_memory_allocated", return_value=0),
                    ):
                        trainer.train()
                    self.assertEqual(trainer.progress["step"], expected_step)
                    self.assertEqual(save.call_count, expected_step)

    def test_rotation_deduplicates_latest_and_ignores_incomplete(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            for step, loss in enumerate((0.8, 0.2, 0.1), start=1):
                checkpoint = root / f"checkpoint-{step}"
                checkpoint.mkdir()
                (checkpoint / "_COMPLETE.json").write_text(
                    json.dumps({"checkpoint_eval_loss": loss})
                )
            (root / "checkpoint-4").mkdir()
            rotate_checkpoints(root, best="checkpoint-3")
            self.assertEqual(
                {path.name for path in root.iterdir()},
                {"checkpoint-2", "checkpoint-3", "checkpoint-4"},
            )

    def test_adam_rejects_invalid_offload_budget(self) -> None:
        for budget in (-2, float("nan"), float("inf")):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                ShardedAdamW(nn.Linear(2, 2), gpu_budget_gib=budget)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_offloaded_adam_matches_gpu_states(self) -> None:
        torch.manual_seed(21)
        model = nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.bfloat16)
        reference = nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.bfloat16)
        reference.load_state_dict(model.state_dict())
        offloaded = ShardedAdamW(model, gpu_budget_gib=0)
        resident = ShardedAdamW(reference, fused=False)
        for _ in range(3):
            gradient = torch.randn_like(model.weight)
            model.weight.grad = gradient
            reference.weight.grad = gradient.clone()
            offloaded.step(1e-3)
            resident.step(1e-3)
        for key, value in offloaded.states["weight"].items():
            self.assertEqual(value.device.type, "cpu")
            torch.testing.assert_close(
                value, resident.states["weight"][key].cpu(), rtol=0, atol=0
            )
        torch.testing.assert_close(model.weight, reference.weight, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_adam_budget_keeps_only_fitting_states_on_gpu(self) -> None:
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)
        ).cuda()
        optimizer = ShardedAdamW(model, gpu_budget_gib=64 * 12 / 2**30)
        self.assertEqual(
            [device.type for device in optimizer.state_devices.values()],
            ["cuda", "cpu"],
        )

    def test_rotation_keeps_lowest_validation_losses(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            losses = [0.9, 0.4, 0.8, 0.2, 0.7, 0.3, 0.6]
            for step, loss in enumerate(losses, start=1):
                checkpoint = root / f"checkpoint-{step * 200}"
                checkpoint.mkdir()
                (checkpoint / "_COMPLETE.json").write_text(
                    json.dumps({"checkpoint_eval_loss": loss})
                )
            rotate_checkpoints(root, best="checkpoint-200", limit=2)
            self.assertEqual(
                {path.name for path in root.glob("checkpoint-*")},
                {
                    "checkpoint-800",
                    "checkpoint-1200",
                    "checkpoint-1400",
                },
            )

    def test_recovery_validation_keeps_primary_checkpoint_metric(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            recovery = Dataset.from_dict(
                {"input_ids": [[1, 2]] * 3, "labels": [[-100, 2]] * 3}
            )
            (root / "validation_recovery").mkdir()
            (root / "validation_recovery/_COMPLETE.json").write_text('{"count":3}')
            trainer = object.__new__(ParallelTrainer)
            trainer.settings = ParallelSettings(
                root, root, root, recovery_validation_limit=2
            )
            trainer.validation_data = recovery
            trainer.model = nn.Linear(1, 1)
            trainer.devices = (torch.device("cpu"),) * 2
            trainer.output_group = None
            trainer.rank = 1
            with (
                patch(
                    "src.train.parallel_trainer.load_from_disk", return_value=recovery
                ),
                patch.object(
                    trainer, "evaluate_windows", side_effect=[0.4, 0.9]
                ) as evaluate,
                patch.object(trainer, "generate") as generate,
            ):
                self.assertEqual(trainer.evaluate(), 0.4)
                self.assertEqual(evaluate.call_count, 2)
                self.assertEqual(len(evaluate.call_args.args[0]), 2)
                self.assertEqual(evaluate.call_args.args[1], "recovery_")
                generate.assert_called_once_with(0.4)
                self.assertTrue(trainer.model.training)
            trainer.settings = ParallelSettings(
                root, root, root, recovery_validation_limit=0
            )
            with (
                patch.object(trainer, "evaluate_windows", return_value=0.4) as evaluate,
                patch.object(trainer, "generate"),
            ):
                self.assertEqual(trainer.evaluate(), 0.4)
                evaluate.assert_called_once_with(trainer.validation_data)

    def test_generation_covers_speech_after_silent_window_start(self) -> None:
        tokens = [80, CHUNK_BEGIN, CHUNK_END] + [CHUNK_BEGIN, CHUNK_END] * 260
        tokens += [CHUNK_BEGIN, ASSISTANT_BEGIN, 71, 72, ASSISTANT_END, CHUNK_END]
        tokens += [CHUNK_BEGIN, CHUNK_END] * 20
        labels = [token if token not in (80, CHUNK_BEGIN) else -100 for token in tokens]
        with tempfile.TemporaryDirectory(dir=Path(".cache/tmp")) as directory:
            root = Path(directory)
            (root / "split_manifest.json").write_text(json.dumps({"max_tokens": 2048}))
            trainer = object.__new__(ParallelTrainer)
            trainer.settings = SimpleNamespace(
                generation_samples=4,
                generation_max_new_tokens=64,
                encoded_data=root,
                output_dir=root,
            )
            trainer.validation_data = Dataset.from_dict(
                {"input_ids": [tokens] * 4, "labels": [labels] * 4}
            )
            trainer.devices = (torch.device("cpu"), torch.device("cpu"))
            trainer.output_group = None
            trainer.rank = 0
            trainer.progress = {"step": 200}
            trainer.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: str(ids))
            logits = torch.zeros(1, 1, CHUNK_END + 1)
            logits[0, 0, CHUNK_END] = 1
            trainer.model = lambda **kwargs: SimpleNamespace(logits=logits)
            with patch("src.train.parallel_trainer.dist.broadcast"):
                trainer.generate(1.0)
            samples = json.loads(
                (root / "validation_inference/step-200.json").read_text()
            )["samples"]
            self.assertEqual(
                sum(
                    sample["reference_ids"][0] == ASSISTANT_BEGIN for sample in samples
                ),
                3,
            )
            self.assertTrue(all(len(sample["prompt_ids"]) >= 512 for sample in samples))
            self.assertTrue(
                all(sample["reference_ids"][-1] == CHUNK_END for sample in samples)
            )

    def test_generation_selection_respects_mask_and_budget(self) -> None:
        tokens = [
            80,
            ASSISTANT_BEGIN,
            71,
            ASSISTANT_END,
            CHUNK_END,
            81,
            ASSISTANT_BEGIN,
            72,
            ASSISTANT_END,
            CHUNK_END,
        ]
        dataset = Dataset.from_dict(
            {"input_ids": [tokens], "labels": [[-100] * 6 + tokens[6:]]}
        )
        self.assertEqual(
            select_generation_positions(dataset, 1, 12, 4), [(0, 6, "speech")]
        )
        self.assertEqual(select_generation_positions(dataset, 1, 8, 4), [])
        self.assertEqual(select_generation_positions(dataset, 0, 12, 4), [])

    def test_generation_selection_falls_back_on_silent_only_data(self) -> None:
        dataset = Dataset.from_dict(
            {
                "input_ids": [[80, CHUNK_BEGIN, CHUNK_END]],
                "labels": [[-100, -100, CHUNK_END]],
            }
        )
        self.assertEqual(
            select_generation_positions(dataset, 1, 10, 4), [(0, 2, "silence")]
        )

    def test_partitioned_embedding_matches_values_and_gradients(self) -> None:
        torch.manual_seed(12)
        reference = nn.Embedding(32, 8, dtype=torch.bfloat16)
        partitioned = PartitionedEmbedding(32, 8, 4).to_empty(device="cpu")
        for index, embedding in enumerate(partitioned.children()):
            embedding.weight.data.copy_(reference.weight[index * 8 : (index + 1) * 8])
        indices = torch.tensor([[0, 7, 8, 14, 31]])
        actual = partitioned(indices)
        expected = reference(indices)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.float().square().sum().backward()
        expected.float().square().sum().backward()
        gradients = torch.cat(
            [embedding.weight.grad for embedding in partitioned.children()]
        )
        torch.testing.assert_close(gradients, reference.weight.grad, rtol=0, atol=0)

    def test_fp32_adam_matches_pytorch(self) -> None:
        torch.manual_seed(21)
        model = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        reference = nn.Parameter(model.weight.detach().float())
        expected = torch.optim.AdamW(
            [reference], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1, foreach=False
        )
        actual = ShardedAdamW(model)
        for _ in range(3):
            gradient = torch.randn_like(model.weight)
            model.weight.grad = gradient
            reference.grad = gradient.float()
            actual.step(1e-3)
            expected.step()
        torch.testing.assert_close(
            actual.states["weight"]["master"].reshape_as(reference), reference
        )
        torch.testing.assert_close(
            model.weight.float(), reference.to(torch.bfloat16).float(), rtol=0, atol=0
        )


def distributed_check() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    gpus_per_process = int(os.environ.get("GPUS_PER_PROCESS", "2"))
    devices = (
        torch.device("cuda", rank * gpus_per_process),
        torch.device("cuda", rank * gpus_per_process + gpus_per_process - 1),
    )
    torch.cuda.set_device(devices[0])
    dist.init_process_group("gloo")
    world_size = dist.get_world_size()
    root = Path(".cache/tmp/parallel-numerical-fixture")
    torch.manual_seed(42)
    config = Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hc_count=2,
        hc_lowrank=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ngram_vocab_size_base=127,
        heads_per_ngram=2,
        ngram_size=3,
        make_ngram_vocab_size_divisible_by=16,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=16,
        eos_token_id=1,
        pad_token_id=0,
        split_ngram_parts=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    config._attn_implementation = "sdpa"
    reference = Qwen4MoeForCausalLM(config).to(dtype=torch.bfloat16, device=devices[0])
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        Qwen4MoeConfig(text_config=config.to_dict()).save_pretrained(root)
        state = {}
        for name, parameter in reference.named_parameters():
            source = (
                name
                if name.startswith("lm_head")
                else name.replace("model.", "model.language_model.", 1)
            )
            if source.endswith("ngram_embedding.weight"):
                chunk = math.ceil(parameter.shape[0] / config.split_ngram_parts)
                for index, part in enumerate(parameter.detach().cpu().split(chunk)):
                    state[source.replace(".weight", f".shard_{index}.weight")] = (
                        part.contiguous()
                    )
            else:
                state[source] = parameter.detach().cpu().contiguous()
        save_file(state, root / "model.safetensors")
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: "model.safetensors" for name in state}})
        )
    dist.barrier()
    shard_group_size = int(os.environ.get("TEST_SHARD_GROUP_SIZE", str(world_size)))
    model, modules, layout = build_parallel_model(root, devices, 2, shard_group_size)
    input_ids = (torch.arange(16)[None, :] + torch.arange(world_size)[:, None] + 5).to(
        devices[0]
    )
    labels = input_ids.clone()
    for index in range(world_size):
        labels[index, : index + 2] = -100
    native_ids = input_ids[rank : rank + 1]
    native_labels = labels[rank : rank + 1].to(devices[1])
    logits_mask = functional.pad(native_labels[:, 1:].ne(-100), (0, 1), value=False)
    output = model(
        input_ids=native_ids,
        attention_mask=torch.ones_like(native_ids),
        use_cache=False,
        output_router_logits=True,
        logits_to_keep=logits_mask,
    )
    expected = reference(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        use_cache=False,
        output_router_logits=True,
    )
    torch.testing.assert_close(
        output.logits.to(devices[0]),
        expected.logits[rank : rank + 1][logits_mask.to(devices[0])],
        rtol=0.02,
        atol=0.003,
    )
    with torch.cuda.device(devices[1]):
        group = dist.new_group(backend="nccl")
    metrics = DuplexMetrics(devices[1], config.num_experts, group)
    count = labels[:, 1:].ne(-100).sum().to(devices[1])
    loss = weighted_causal_objective(
        output,
        native_labels,
        torch.ones_like(native_labels),
        (1.0,) * 4,
        0.0,
        2,
        metrics,
        count,
        world_size,
    )
    loss.backward()
    shifted = functional.pad(labels[:, 1:], (0, 1), value=-100)
    reference_loss = functional.cross_entropy(
        expected.logits.float().reshape(-1, 128), shifted.reshape(-1), ignore_index=-100
    )
    reference_loss.backward()
    expected_parameters = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        source = name
        for stage, offset in [(0, 0), (1, 2)]:
            prefix = f"model.layers.{stage}.layers."
            if name.startswith(prefix):
                remaining = name[len(prefix) :]
                index, suffix = remaining.split(".", 1)
                source = f"model.layers.{int(index) + offset}.{suffix}"
        if ".ngram_embedding.shard_" in source:
            base, shard = source.split(".shard_")
            index = int(shard.split(".")[0])
            reference_gradient = expected_parameters[base + ".weight"].grad
            size = math.ceil(reference_gradient.shape[0] / config.split_ngram_parts)
            reference_gradient = reference_gradient[
                index * size : index * size + parameter.shape[0]
            ]
        else:
            reference_gradient = expected_parameters[source].grad
        if reference_gradient is None:
            assert parameter.grad is None, name
            continue
        assert parameter.grad is not None, name
        with torch.cuda.device(parameter.device):
            gradient = parameter.grad.full_tensor().to(devices[0])
        torch.testing.assert_close(
            gradient,
            reference_gradient,
            rtol=0.1,
            atol=0.002,
            msg=lambda message: f"{name}: {message}",
        )
    optimizer = ShardedAdamW(
        model, gpu_budget_gib=float(os.environ.get("OPTIMIZER_GPU_BUDGET_GIB", "-1"))
    )
    optimizer.step(1e-3)
    optimizer.zero_grad()
    model.eval()
    before = (
        model(
            input_ids=native_ids,
            attention_mask=torch.ones_like(native_ids),
            use_cache=False,
        )
        .logits.detach()
        .clone()
    )
    progress = {
        "step": 1,
        "epoch": 0,
        "batch_in_epoch": 1,
        "best_loss": 1.0,
        "best_checkpoint": "checkpoint-1",
    }
    configuration = {"split_layer": 2}
    if shard_group_size != world_size:
        configuration["shard_group_size"] = shard_group_size
    save_checkpoint(
        root / "checkpoint-1", model, optimizer, progress, configuration, devices
    )
    with torch.no_grad():
        for parameter in model.parameters():
            local_tensor(parameter).zero_()
    optimizer.states.clear()
    restored = restore_checkpoint(
        root / "checkpoint-1", model, optimizer, configuration, devices
    )
    after = model(
        input_ids=native_ids,
        attention_mask=torch.ones_like(native_ids),
        use_cache=False,
    ).logits.detach()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert restored == progress and optimizer.step_number == 1
    assert all(
        value.device == optimizer.state_devices[name]
        for name, moments in optimizer.states.items()
        for value in moments.values()
    )
    trainer = object.__new__(ParallelTrainer)
    trainer.model = model
    trainer.devices = devices
    trainer.rank = dist.get_rank()
    trainer.world_size = world_size
    trainer.output_group = group
    trainer.metrics = metrics
    trainer.progress = progress
    trainer.validation_data = Dataset.from_list(
        [
            {
                "input_ids": list(range(5, 5 + length)),
                "labels": [-100] * 2 + list(range(7, 5 + length)),
            }
            for length in (16, 9, 13, 7, 11)
        ]
    )
    validation_losses = []
    for batch_size, selected_only in ((1, True), (2, True), (2, False)):
        trainer.settings = ParallelSettings(
            root,
            root,
            root,
            eval_batch_size=batch_size,
            supervised_logits_only=selected_only,
        )
        with patch.object(trainer, "generate"):
            validation_losses.append(trainer.evaluate())
    torch.testing.assert_close(
        torch.tensor(validation_losses),
        torch.full((3,), validation_losses[0]),
        rtol=0.003,
        atol=0.001,
    )
    model.eval()
    with torch.no_grad():
        reference_logits = (
            model(
                input_ids=native_ids,
                attention_mask=torch.ones_like(native_ids),
                use_cache=False,
            )
            .logits.detach()
            .clone()
        )
        with validation_parameter_cache(model, devices, 0.1, group) as cached:
            assert cached["cached_modules"] > 0
            for _ in range(2):
                cached_logits = model(
                    input_ids=native_ids,
                    attention_mask=torch.ones_like(native_ids),
                    use_cache=False,
                ).logits
                torch.testing.assert_close(
                    cached_logits, reference_logits, rtol=0, atol=0
                )
        restored_logits = model(
            input_ids=native_ids,
            attention_mask=torch.ones_like(native_ids),
            use_cache=False,
        ).logits
        torch.testing.assert_close(restored_logits, reference_logits, rtol=0, atol=0)
    print(
        json.dumps({"rank": rank, "validation_parameter_cache": "passed"}), flush=True
    )
    print(
        json.dumps(
            {
                "rank": rank,
                "numerical_forward_gradient_checkpoint": "passed",
                "numerical_batched_validation": "passed",
                "validation_losses": validation_losses,
                "layout": layout,
            }
        ),
        flush=True,
    )
    concatenation_cache = os.environ.get("CONCATENATION_TEST_CACHE")
    if concatenation_cache is not None:
        encoded = load_from_disk(str(Path(concatenation_cache) / "train"))
        if "source_id" in encoded.column_names:
            selected_indices = []
            source_counts = {}
            for index, source_id in enumerate(encoded["source_id"]):
                if source_counts.get(source_id, 0) < 2:
                    selected_indices.append(index)
                    source_counts[source_id] = source_counts.get(source_id, 0) + 1
        else:
            selected_indices = list(range(min(8, len(encoded))))
        windows = Dataset.from_list(
            [
                {
                    "input_ids": [token % 120 + 2 for token in row["input_ids"]],
                    **({"source_id": row["source_id"]} if "source_id" in row else {}),
                    "labels": [
                        token % 120 + 2 if token != -100 else -100
                        for token in row["labels"]
                    ],
                }
                for row in encoded.select(selected_indices)
            ]
        )
        trainer.training_data = windows
        trainer.validation_data = windows.select(range(min(3, len(windows))))
        trainer.settings = ParallelSettings(
            root,
            Path(concatenation_cache),
            root / "concatenation-smoke",
            max_steps=2,
            balance_sources="source_id" in windows.column_names,
            micro_batch_size=2,
            accumulation_steps=4,
            eval_steps=1,
            save_steps=1,
            generation_samples=0,
            recovery_validation_limit=0,
        )
        trainer.configuration = configuration
        trainer.optimizer = optimizer
        trainer.modules = modules
        trainer.shard_group = modules[0].weight.device_mesh.get_group(-1)
        with torch.cuda.device(devices[0]):
            trainer.input_group = dist.new_group(backend="nccl")
        trainer.progress = {
            "step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "best_loss": None,
            "best_checkpoint": None,
            "early_stop_bad_evals": 0,
        }
        if rank == 0:
            trainer.settings.output_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        with patch.object(trainer, "generate"):
            trainer.train()
        print(
            json.dumps({"rank": rank, "concatenation_training_loop": "passed"}),
            flush=True,
        )
    else:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "LOCAL_RANK" in os.environ:
        distributed_check()
    else:
        unittest.main()
