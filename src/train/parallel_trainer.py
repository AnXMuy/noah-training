import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import Dataset, load_from_disk
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import load_balancing_loss_func
from transformers.trainer_pt_utils import DistributedLengthGroupedSampler

from src.dataloader.special_tokens import ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END
from src.train.objective import DuplexMetrics, weighted_causal_objective
from src.train.validation_trainer import (
    validation_parameter_cache,
    validation_router_statistics,
)
from src.train.parallel import build_parallel_model, clip_gradients
from src.train.sampling_trainer import BalancedSourceSampler
from src.train.distributed_trainer import verify_shared_training_run
from src.train.parallel_state import (
    ShardedAdamW,
    restore_checkpoint,
    rotate_checkpoints,
    save_checkpoint,
)


@dataclass(frozen=True)
class ParallelSettings:
    model: Path
    encoded_data: Path
    output_dir: Path
    max_steps: int = 20000
    micro_batch_size: int = 2
    accumulation_steps: int = 4
    learning_rate: float = 1e-5
    warmup_ratio: float = 0.03
    eval_steps: int = 200
    save_steps: int = 200
    validation_limit: int = 0
    generation_samples: int = 4
    generation_max_new_tokens: int = 64
    resume_from_checkpoint: Path | None = None
    split_layer: int | None = None
    loss_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    stop_after_steps: int | None = None
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.0
    seed: int = 1205
    gpus_per_process: int = 2
    optimizer_gpu_budget_gib: float = -1.0
    metrics_steps: int = 10
    supervised_logits_only: bool = True
    fused_optimizer: bool = True
    group_by_length: bool = False
    eval_batch_size: int = 2
    recovery_validation_limit: int = 64
    fast_validation_router: bool = True
    validation_cache_gib: float = 16.0
    balance_sources: bool = False
    sharding_strategy: str = "hybrid"


def collate_windows(samples: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
    tokens = [torch.tensor(sample["input_ids"], dtype=torch.long) for sample in samples]
    labels = [torch.tensor(sample["labels"], dtype=torch.long) for sample in samples]
    masks = [torch.ones_like(token) for token in tokens]
    return {
        "input_ids": pad_sequence(tokens, batch_first=True, padding_value=0),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        "attention_mask": pad_sequence(masks, batch_first=True, padding_value=0),
    }


def select_generation_positions(
    validation_data: Dataset,
    count: int,
    context_limit: int,
    max_new_tokens: int,
) -> list[tuple[int, int, str]]:
    selected = []
    for sample_number in range(min(count, len(validation_data))):
        requested_speech = sample_number % 4 != 3
        base = sample_number * len(validation_data) // min(count, len(validation_data))
        fallback = None
        for offset in range(len(validation_data)):
            index = (base + offset) % len(validation_data)
            sample = validation_data[index]
            candidates = []
            for start, label in enumerate(sample["labels"]):
                if start == 0 or label not in (ASSISTANT_BEGIN, CHUNK_END):
                    continue
                if (
                    label == CHUNK_END
                    and sample["input_ids"][start - 1] == ASSISTANT_END
                ):
                    continue
                end = sample["input_ids"].index(CHUNK_END, start)
                if (
                    end - start + 1 > max_new_tokens
                    or start + max_new_tokens > context_limit
                ):
                    continue
                candidates.append(start)
            if not candidates:
                continue
            history_minimum = min(512, len(sample["input_ids"]) // 2)
            with_history = [start for start in candidates if start >= history_minimum]
            if with_history:
                candidates = with_history
            matching = [
                start
                for start in candidates
                if (sample["labels"][start] == ASSISTANT_BEGIN) == requested_speech
            ]
            start = min(
                matching or candidates,
                key=lambda position: abs(position - context_limit // 2),
            )
            scenario = (
                "speech" if sample["labels"][start] == ASSISTANT_BEGIN else "silence"
            )
            if fallback is None:
                fallback = (index, start, scenario)
            if matching:
                selected.append((index, start, scenario))
                break
        else:
            if fallback is not None:
                selected.append(fallback)
    return selected


def scheduled_learning_rate(step: int, settings: ParallelSettings) -> float:
    warmup = math.ceil(settings.max_steps * settings.warmup_ratio)
    if step <= warmup:
        multiplier = step / max(warmup, 1)
    else:
        progress = (step - warmup) / max(settings.max_steps - warmup, 1)
        multiplier = 0.5 * (1 + math.cos(math.pi * progress))
    return settings.learning_rate * multiplier


class ParallelTrainer:
    def __init__(self, settings: ParallelSettings) -> None:
        if (
            settings.max_steps <= 0
            or settings.micro_batch_size <= 0
            or settings.accumulation_steps <= 0
            or settings.eval_batch_size <= 0
        ):
            raise ValueError(
                "Step count, batch size, and accumulation must be positive."
            )
        if (
            settings.eval_steps <= 0
            or settings.save_steps <= 0
            or settings.save_steps != settings.eval_steps
        ):
            raise ValueError(
                "Save and evaluation intervals must be equal and positive."
            )
        if (
            len(settings.loss_weights) != 4
            or any(
                not math.isfinite(weight) or weight < 0
                for weight in settings.loss_weights
            )
            or not any(settings.loss_weights)
        ):
            raise ValueError(
                "Four finite nonnegative loss weights with positive sum are required."
            )
        if not 0 <= settings.warmup_ratio <= 1 or settings.learning_rate <= 0:
            raise ValueError("Invalid learning rate or warmup ratio.")
        if (
            settings.validation_limit < 0
            or settings.recovery_validation_limit < 0
            or settings.generation_samples < 0
            or settings.generation_max_new_tokens <= 0
        ):
            raise ValueError("Invalid validation or generation budget.")
        if settings.stop_after_steps is not None and settings.stop_after_steps <= 0:
            raise ValueError("Stop step must be positive.")
        if settings.early_stopping_patience <= 0:
            raise ValueError("Early stopping patience must be positive.")
        if (
            not math.isfinite(settings.validation_cache_gib)
            or settings.validation_cache_gib < 0
        ):
            raise ValueError("Validation cache budget must be finite and nonnegative.")
        if settings.metrics_steps <= 0:
            raise ValueError("Metrics interval must be positive.")
        if (
            not math.isfinite(settings.early_stopping_min_delta)
            or settings.early_stopping_min_delta < 0
        ):
            raise ValueError("Early stopping min delta must be finite and nonnegative.")
        if settings.sharding_strategy not in ("hybrid", "full"):
            raise ValueError("Sharding strategy must be hybrid or full.")
        self.settings = settings
        self.rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", self.world_size))
        if settings.gpus_per_process not in (1, 2):
            raise ValueError("GPUs per process must be 1 or 2.")
        if local_world_size * settings.gpus_per_process != torch.cuda.device_count():
            raise ValueError(
                "Visible GPUs must equal LOCAL_WORLD_SIZE times GPUs per process."
            )
        first_device = local_rank * settings.gpus_per_process
        self.devices = (
            torch.device("cuda", first_device),
            torch.device("cuda", first_device + settings.gpus_per_process - 1),
        )
        torch.cuda.set_device(self.devices[0])
        dist.init_process_group("gloo")
        random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        torch.cuda.manual_seed_all(settings.seed)
        verify_shared_training_run(
            settings.model,
            settings.encoded_data,
            settings.output_dir,
            json.dumps(asdict(settings), sort_keys=True, default=str),
        )
        self.model, self.modules, layout = build_parallel_model(
            settings.model,
            self.devices,
            settings.split_layer,
            (
                local_world_size
                if settings.sharding_strategy == "hybrid"
                else self.world_size
            ),
        )
        self.shard_group = self.modules[0].weight.device_mesh.get_group(-1)
        with torch.cuda.device(self.devices[0]):
            self.input_group = dist.new_group(backend="nccl")
        with torch.cuda.device(self.devices[1]):
            self.output_group = dist.new_group(backend="nccl")
        self.optimizer = ShardedAdamW(
            self.model,
            gpu_budget_gib=settings.optimizer_gpu_budget_gib,
            fused=settings.fused_optimizer,
        )
        self.training_data = load_from_disk(str(settings.encoded_data / "train"))
        self.validation_data = load_from_disk(str(settings.encoded_data / "validation"))
        if not len(self.training_data) or not len(self.validation_data):
            raise ValueError("Training and validation caches must contain windows.")
        if settings.validation_limit:
            self.validation_data = self.validation_data.select(
                range(min(settings.validation_limit, len(self.validation_data)))
            )
        if settings.balance_sources:
            if settings.group_by_length:
                raise ValueError(
                    "Balanced source sampling cannot be combined with length grouping."
                )
            epoch_samples = len(
                BalancedSourceSampler(
                    self.training_data["source_id"],
                    self.world_size,
                    self.rank,
                    settings.micro_batch_size,
                    settings.accumulation_steps,
                    settings.seed,
                )
            )
        else:
            epoch_samples = len(self.training_data) // self.world_size
        batches_per_epoch = epoch_samples // settings.micro_batch_size
        minimum_steps = math.ceil(batches_per_epoch / settings.accumulation_steps)
        settings = replace(
            settings,
            max_steps=max(settings.max_steps, minimum_steps),
            stop_after_steps=(
                max(settings.stop_after_steps, minimum_steps)
                if settings.stop_after_steps is not None
                else None
            ),
        )
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.model, local_files_only=True
        )
        self.metrics = DuplexMetrics(
            self.devices[1], self.model.config.num_experts, self.output_group
        )
        self.collect_metrics = True
        self.progress: dict[str, int | float | str | None] = {
            "step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "best_loss": None,
            "best_checkpoint": None,
            "early_stop_bad_evals": 0,
        }
        manifest = (settings.encoded_data / "split_manifest.json").read_bytes()
        self.configuration = {
            "model": str(settings.model.resolve()),
            "model_config_sha256": hashlib.sha256(
                (settings.model / "config.json").read_bytes()
            ).hexdigest(),
            "split_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "split_layer": layout["split_layer"],
            "micro_batch_size": settings.micro_batch_size,
            "accumulation_steps": settings.accumulation_steps,
            "max_steps": settings.max_steps,
            "learning_rate": settings.learning_rate,
            "warmup_ratio": settings.warmup_ratio,
            "loss_weights": list(settings.loss_weights),
            "seed": settings.seed,
            "optimizer_betas": [0.9, 0.95],
            "optimizer_epsilon": 1e-8,
            "weight_decay": 0.1,
            "gpus_per_process": settings.gpus_per_process,
            "optimizer_gpu_budget_gib": settings.optimizer_gpu_budget_gib,
        }
        if layout["replica_count"] > 1:
            self.configuration["shard_group_size"] = layout["shard_group_size"]
        if settings.group_by_length:
            self.configuration["group_by_length"] = True
        if settings.balance_sources:
            self.configuration["sampling_version"] = "balanced-jsonl-windows-v1"
        if settings.resume_from_checkpoint is not None:
            self.progress = restore_checkpoint(
                settings.resume_from_checkpoint,
                self.model,
                self.optimizer,
                self.configuration,
                self.devices,
            )
        self.progress.setdefault("early_stop_bad_evals", 0)
        if self.rank == 0:
            settings.output_dir.mkdir(parents=True, exist_ok=True)
            configuration = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(settings).items()
            }
            configuration.update(
                {
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "world_size": self.world_size,
                    "local_world_size": local_world_size,
                    "gpus_per_replica": settings.gpus_per_process,
                    "global_batch_size": settings.micro_batch_size
                    * settings.accumulation_steps
                    * self.world_size,
                    "layout": layout,
                    "optimizer": "FP32 AdamW with optional optimizer state offload",
                    "cpu_offload": settings.optimizer_gpu_budget_gib >= 0,
                    "optimizer_betas": [0.9, 0.95],
                    "optimizer_epsilon": 1e-8,
                    "weight_decay": 0.1,
                }
            )
            (settings.output_dir / "run_config.json").write_text(
                json.dumps(configuration, ensure_ascii=False, indent=2)
            )
            with (settings.output_dir / "run_history.jsonl").open("a") as history:
                history.write(json.dumps(configuration, ensure_ascii=False) + "\n")
            print(json.dumps(configuration, ensure_ascii=False), flush=True)

    def loss(
        self,
        batch: dict[str, torch.Tensor],
        denominator: torch.Tensor | int,
        data_parallel_size: int,
    ) -> torch.Tensor:
        labels = batch["labels"].to(self.devices[1])
        if self.settings.supervised_logits_only:
            logits_to_keep = torch.nn.functional.pad(
                batch["labels"][:, 1:].ne(-100), (0, 1), value=False
            ).to(self.devices[1])
        else:
            logits_to_keep = 0
        output = self.model(
            input_ids=batch["input_ids"].to(self.devices[0]),
            attention_mask=batch["attention_mask"].to(self.devices[0]),
            use_cache=False,
            output_router_logits=True,
            logits_to_keep=logits_to_keep,
        )
        mask = batch["attention_mask"].to(self.devices[1]) * labels.ne(-100).any(
            dim=1, keepdim=True
        )
        expert_load = None
        if (
            not self.model.training
            and self.settings.fast_validation_router
            and output.aux_loss is not None
        ):
            output.aux_loss, expert_load = validation_router_statistics(
                output.router_logits,
                batch["attention_mask"],
                labels[:, 1:].ne(-100).sum(dim=1),
                self.model.config.num_experts,
                self.model.config.num_experts_per_tok,
            )
        elif (
            not self.model.training
            and labels.shape[0] > 1
            and output.aux_loss is not None
        ):
            sample_counts = labels[:, 1:].ne(-100).sum(dim=1)
            auxiliary_terms = []
            for index in range(labels.shape[0]):
                sample_router_logits = tuple(
                    layer_logits.reshape(*labels.shape, -1)[index]
                    for layer_logits in output.router_logits
                )
                auxiliary_terms.append(
                    load_balancing_loss_func(
                        sample_router_logits,
                        self.model.config.num_experts,
                        self.model.config.num_experts_per_tok,
                        batch["attention_mask"][index : index + 1],
                    ).to(self.devices[1])
                    * sample_counts[index]
                )
            output.aux_loss = torch.stack(
                auxiliary_terms
            ).sum() / sample_counts.sum().clamp_min(1)
        return weighted_causal_objective(
            output,
            labels,
            mask,
            self.settings.loss_weights,
            0.001,
            self.model.config.num_experts_per_tok,
            self.metrics if self.collect_metrics else None,
            denominator,
            data_parallel_size,
            expert_load=expert_load,
        )

    @torch.no_grad()
    def evaluate(self) -> float:
        started = time.monotonic()
        with validation_parameter_cache(
            self.model,
            self.devices,
            self.settings.validation_cache_gib,
            self.output_group,
        ) as cache_statistics:
            value = self.evaluate_windows(self.validation_data)
            recovery_path = self.settings.encoded_data / "validation_recovery"
            if (
                self.settings.recovery_validation_limit
                and (recovery_path / "_COMPLETE.json").is_file()
            ):
                recovery_data = load_from_disk(str(recovery_path))
                recovery_data = recovery_data.select(
                    range(
                        min(len(recovery_data), self.settings.recovery_validation_limit)
                    )
                )
                self.evaluate_windows(recovery_data, "recovery_")
            self.model.eval()
            self.generate(value)
            self.model.train()
        if self.rank == 0:
            print(
                json.dumps(
                    {
                        "step": self.progress["step"],
                        "validation_total_seconds": time.monotonic() - started,
                        **cache_statistics,
                    }
                ),
                flush=True,
            )
        return value

    @torch.no_grad()
    def evaluate_windows(
        self, validation_data: Dataset, metric_prefix: str = ""
    ) -> float:
        started = time.monotonic()
        self.collect_metrics = True
        self.model.eval()
        self.metrics.reset()
        totals = torch.zeros(2, device=self.devices[1], dtype=torch.float64)
        global_batch_size = self.world_size * self.settings.eval_batch_size
        total_batches = math.ceil(len(validation_data) / global_batch_size)
        report_interval = max(1, math.ceil(total_batches / 10))
        for batch_index, offset in enumerate(
            range(0, len(validation_data), global_batch_size), start=1
        ):
            indices = [
                offset + self.rank * self.settings.eval_batch_size + index
                for index in range(self.settings.eval_batch_size)
            ]
            batch = collate_windows(
                [
                    validation_data[min(index, len(validation_data) - 1)]
                    for index in indices
                ]
            )
            for row, index in enumerate(indices):
                if index >= len(validation_data):
                    batch["labels"][row].fill_(-100)
            loss_sum = self.loss(batch, 1, 1)
            count = batch["labels"][:, 1:].ne(-100).sum()
            totals += torch.stack(
                (loss_sum.double(), count.to(self.devices[1]).double())
            )
            if self.rank == 0 and (
                batch_index % report_interval == 0 or batch_index == total_batches
            ):
                elapsed = time.monotonic() - started
                print(
                    json.dumps(
                        {
                            "step": self.progress["step"],
                            "validation_progress": metric_prefix or "original",
                            "completed_batches": batch_index,
                            "total_batches": total_batches,
                            "elapsed_seconds": elapsed,
                            "eta_seconds": elapsed
                            * (total_batches - batch_index)
                            / batch_index,
                        }
                    ),
                    flush=True,
                )
        dist.all_reduce(totals, group=self.output_group)
        value = (totals[0] / totals[1]).item()
        scores = self.metrics.compute()
        scores = {f"{metric_prefix}{key}": score for key, score in scores.items()}
        scores.update(
            {
                "step": self.progress["step"],
                f"{metric_prefix}eval_loss": value,
                f"{metric_prefix}validation_seconds": time.monotonic() - started,
            }
        )
        if self.rank == 0:
            print(json.dumps(scores), flush=True)
            with (self.settings.output_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(scores) + "\n")
        self.model.train()
        self.metrics.reset()
        return value

    @torch.no_grad()
    def generate(self, validation_loss: float) -> None:
        started = time.monotonic()
        records = []
        context_limit = json.loads(
            (self.settings.encoded_data / "split_manifest.json").read_text()
        )["max_tokens"]
        selections = select_generation_positions(
            self.validation_data,
            self.settings.generation_samples,
            context_limit,
            self.settings.generation_max_new_tokens,
        )
        for index, start, scenario in selections:
            sample = self.validation_data[index]
            prefix = sample["input_ids"][:start]
            budget = min(
                self.settings.generation_max_new_tokens, context_limit - len(prefix)
            )
            reference = []
            for token in sample["input_ids"][start:]:
                reference.append(token)
                if token == CHUNK_END:
                    break
            ids = torch.tensor([prefix], device=self.devices[0])
            generated = []
            for _ in range(budget):
                output = self.model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    use_cache=False,
                    output_router_logits=False,
                    logits_to_keep=1,
                )
                token = output.logits[:, -1].argmax(dim=-1)
                dist.broadcast(token, src=0, group=self.output_group)
                generated.append(token.item())
                ids = torch.cat((ids, token[:, None].to(self.devices[0])), dim=1)
                if generated[-1] == CHUNK_END:
                    break
            records.append(
                {
                    "window_index": index,
                    "start_position": start,
                    "scenario": scenario,
                    "context_tokens": len(prefix),
                    "prompt_ids": prefix,
                    "reference_ids": reference,
                    "generated_ids": generated,
                    "reference_text": self.tokenizer.decode(
                        reference, skip_special_tokens=False
                    ),
                    "generated_text": self.tokenizer.decode(
                        generated, skip_special_tokens=False
                    ),
                    "ended": bool(generated and generated[-1] == CHUNK_END),
                }
            )
        if self.rank == 0:
            destination = self.settings.output_dir / "validation_inference"
            destination.mkdir(exist_ok=True)
            (destination / f"step-{self.progress['step']}.json").write_text(
                json.dumps(
                    {
                        "step": self.progress["step"],
                        "eval_loss": validation_loss,
                        "generation_seconds": time.monotonic() - started,
                        "samples": records,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            print(
                json.dumps(
                    {
                        "step": self.progress["step"],
                        "generation_seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )

    def train(self) -> None:
        if self.settings.balance_sources:
            sampler = BalancedSourceSampler(
                self.training_data["source_id"],
                self.world_size,
                self.rank,
                self.settings.micro_batch_size,
                self.settings.accumulation_steps,
                self.settings.seed,
            )
        elif self.settings.group_by_length:
            sampler = DistributedLengthGroupedSampler(
                batch_size=self.settings.micro_batch_size * self.world_size,
                lengths=list(self.training_data["lengths"]),
                num_replicas=self.world_size,
                rank=self.rank,
                seed=self.settings.seed,
                drop_last=True,
            )
        else:
            sampler = DistributedSampler(
                self.training_data,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                seed=self.settings.seed,
                drop_last=True,
            )
        loader = DataLoader(
            self.training_data,
            batch_size=self.settings.micro_batch_size,
            sampler=sampler,
            num_workers=0,
            collate_fn=collate_windows,
            drop_last=True,
        )
        if not len(loader):
            raise ValueError(
                "The training dataset is smaller than one global microbatch."
            )
        epoch = int(self.progress["epoch"])
        sampler.set_epoch(epoch)
        loader_rng = torch.get_rng_state()
        iterator = iter(loader)
        torch.set_rng_state(loader_rng)
        for _ in range(int(self.progress["batch_in_epoch"])):
            next(iterator)
        self.model.train()
        while int(self.progress["step"]) < min(
            self.settings.max_steps,
            self.settings.stop_after_steps or self.settings.max_steps,
        ):
            started = time.monotonic()
            batches = []
            for _ in range(self.settings.accumulation_steps):
                try:
                    batch = next(iterator)
                except StopIteration:
                    epoch += 1
                    sampler.set_epoch(epoch)
                    iterator = iter(loader)
                    self.progress["epoch"] = epoch
                    self.progress["batch_in_epoch"] = 0
                    batch = next(iterator)
                batches.append(batch)
                self.progress["batch_in_epoch"] = (
                    int(self.progress["batch_in_epoch"]) + 1
                )
            denominator = torch.tensor(
                sum(batch["labels"][:, 1:].ne(-100).sum().item() for batch in batches),
                device=self.devices[1],
            )
            dist.all_reduce(denominator, group=self.output_group)
            if denominator.item() == 0:
                raise ValueError("Accumulated batch has no supervised causal tokens.")
            self.optimizer.zero_grad()
            self.metrics.reset()
            self.collect_metrics = (
                int(self.progress["step"]) == 0
                or (int(self.progress["step"]) + 1) % self.settings.metrics_steps == 0
            )
            total_loss = torch.zeros((), device=self.devices[1])
            for micro_step, batch in enumerate(batches):
                for module in self.modules:
                    module.set_requires_all_reduce(
                        micro_step == len(batches) - 1, recurse=False
                    )
                loss = self.loss(batch, denominator, self.world_size)
                loss.backward()
                total_loss += loss.detach()
                del loss
            norm = clip_gradients(self.model, 1.0, self.devices[0], self.shard_group)
            if not math.isfinite(norm):
                raise FloatingPointError(
                    f"Nonfinite gradient norm at step {self.progress['step']}: {norm}"
                )
            step = int(self.progress["step"]) + 1
            learning_rate = scheduled_learning_rate(step, self.settings)
            self.optimizer.step(learning_rate)
            self.optimizer.zero_grad()
            self.progress["step"] = step
            dist.all_reduce(total_loss, group=self.output_group)
            if self.collect_metrics:
                training_scores = self.metrics.compute()
            else:
                training_scores = {}
            if self.rank == 0:
                print(
                    json.dumps(
                        {
                            **training_scores,
                            "step": step,
                            "max_steps": self.settings.max_steps,
                            "epoch": epoch + 1,
                            "epoch_percent": 100
                            * int(self.progress["batch_in_epoch"])
                            / len(loader),
                            "loss": total_loss.item() / self.world_size,
                            "learning_rate": learning_rate,
                            "grad_norm": norm,
                            "seconds": time.monotonic() - started,
                            "peak_memory_gib": [
                                torch.cuda.max_memory_allocated(device) / 2**30
                                for device in self.devices
                            ],
                        }
                    ),
                    flush=True,
                )
            validation_loss = None
            should_stop = False
            if step % self.settings.eval_steps == 0:
                validation_loss = self.evaluate()
                best_loss = self.progress["best_loss"]
                if (
                    best_loss is None
                    or validation_loss
                    < float(best_loss) - self.settings.early_stopping_min_delta
                ):
                    self.progress["best_loss"] = validation_loss
                    self.progress["best_checkpoint"] = f"checkpoint-{step}"
                    self.progress["early_stop_bad_evals"] = 0
                else:
                    self.progress["early_stop_bad_evals"] = (
                        int(self.progress["early_stop_bad_evals"]) + 1
                    )
                    should_stop = self.progress[
                        "early_stop_bad_evals"
                    ] >= self.settings.early_stopping_patience and (
                        epoch > 0 or int(self.progress["batch_in_epoch"]) >= len(loader)
                    )
            if (
                step % self.settings.save_steps == 0
                or validation_loss is not None
                or step == self.settings.stop_after_steps
                or step == self.settings.max_steps
                or should_stop
            ):
                save_started = time.monotonic()
                destination = (
                    self.settings.output_dir / "checkpoints" / f"checkpoint-{step}"
                )
                save_checkpoint(
                    destination,
                    self.model,
                    self.optimizer,
                    self.progress,
                    self.configuration,
                    self.devices,
                    checkpoint_eval_loss=validation_loss,
                )
                if self.rank == 0:
                    rotate_checkpoints(
                        destination.parent, self.progress["best_checkpoint"]
                    )
                dist.barrier()
                if self.rank == 0:
                    print(
                        json.dumps(
                            {
                                "step": step,
                                "checkpoint_seconds": time.monotonic() - save_started,
                            }
                        ),
                        flush=True,
                    )
            if should_stop:
                if self.rank == 0:
                    print(
                        json.dumps(
                            {
                                "early_stopping": True,
                                "step": step,
                                "best_loss": self.progress["best_loss"],
                                "patience": self.settings.early_stopping_patience,
                            }
                        ),
                        flush=True,
                    )
                break
        if self.progress["best_checkpoint"] is not None:
            best = (
                self.settings.output_dir
                / "checkpoints"
                / str(self.progress["best_checkpoint"])
            )
            self.optimizer.states.clear()
            restore_checkpoint(best, self.model, None, self.configuration, self.devices)
            if self.rank == 0:
                (self.settings.output_dir / "best_checkpoint.json").write_text(
                    json.dumps(
                        {
                            "checkpoint": str(best),
                            "eval_loss": self.progress["best_loss"],
                        },
                        indent=2,
                    )
                )
        dist.destroy_process_group()
