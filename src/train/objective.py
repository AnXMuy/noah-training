import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as functional
from datasets import Dataset
from swift.template import Template
from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from torch import nn
from torch.distributed.fsdp import FSDPModule
from transformers import (
    PreTrainedModel,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeCausalLMOutputWithPast,
)

from src.dataloader.special_tokens import (
    ASSISTANT_BEGIN,
    ASSISTANT_END,
    CHUNK_END,
)


def decision_scores(counts: list[list[float]]) -> dict[str, float]:
    scores = {}
    total = sum(sum(row) for row in counts)
    scores["decision_accuracy"] = (counts[0][0] + counts[1][1]) / max(total, 1)
    scores["decision_invalid_rate"] = sum(row[2] for row in counts) / max(total, 1)
    for index, name in enumerate(("silence", "speak")):
        true_positive = counts[index][index]
        predicted = sum(row[index] for row in counts)
        actual = sum(counts[index])
        precision = true_positive / max(predicted, 1)
        recall = true_positive / max(actual, 1)
        scores[f"{name}_precision"] = precision
        scores[f"{name}_recall"] = recall
        scores[f"{name}_f1"] = 2 * precision * recall / max(precision + recall, 1e-12)
        scores[f"{name}_count"] = actual
    scores["decision_macro_f1"] = (scores["silence_f1"] + scores["speak_f1"]) / 2
    scores["decision_balanced_accuracy"] = (
        scores["silence_recall"] + scores["speak_recall"]
    ) / 2
    return scores


class DuplexMetrics:
    def __init__(
        self,
        device: torch.device,
        num_experts: int,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self.group = group
        self.categories = torch.zeros(4, 3, device=device)
        self.text_positions = torch.zeros(2, 3, device=device)
        self.decisions = torch.zeros(2, 3, device=device)
        self.expert_load = torch.zeros(num_experts, device=device)
        self.auxiliary = torch.zeros(2, device=device)

    def update(
        self,
        token_losses: torch.Tensor,
        labels: torch.Tensor,
        predictions: torch.Tensor,
        category_masks: list[torch.Tensor],
        router_logits: tuple[torch.Tensor, ...] | None,
        attention_mask: torch.Tensor,
        auxiliary_loss: torch.Tensor | None,
        top_k: int,
        expert_load: torch.Tensor | None = None,
    ) -> None:
        with torch.no_grad():
            for category, mask in enumerate(category_masks):
                self.categories[category] += torch.stack(
                    (
                        token_losses[mask].sum(),
                        mask.sum(),
                        (predictions[mask] == labels[mask]).sum(),
                    )
                )
            previous_tokens = functional.pad(labels[:, :-1], (1, 0), value=-100)
            first_text = category_masks[0] & (previous_tokens == ASSISTANT_BEGIN)
            for index, mask in enumerate((first_text, category_masks[0] & ~first_text)):
                self.text_positions[index] += torch.stack(
                    (
                        token_losses[mask].sum(),
                        mask.sum(),
                        (predictions[mask] == labels[mask]).sum(),
                    )
                )
            positions = torch.arange(labels.shape[1], device=labels.device).expand_as(
                labels
            )
            valid_positions = positions.masked_fill(labels == -100, -1)
            previous_positions = functional.pad(
                valid_positions.cummax(dim=1).values[:, :-1], (1, 0), value=-1
            )
            previous_labels = labels.gather(1, previous_positions.clamp_min(0))
            previous_labels = previous_labels.masked_fill(previous_positions < 0, -100)
            decisions = (labels == ASSISTANT_BEGIN) | (
                (labels == CHUNK_END) & (previous_labels != ASSISTANT_END)
            )
            actual_speech = labels[decisions] == ASSISTANT_BEGIN
            predicted_tokens = predictions[decisions]
            predicted_class = torch.full_like(predicted_tokens, 2)
            predicted_class[predicted_tokens == CHUNK_END] = 0
            predicted_class[predicted_tokens == ASSISTANT_BEGIN] = 1
            self.decisions += (
                functional.one_hot(
                    actual_speech.long() * 3 + predicted_class, num_classes=6
                )
                .sum(dim=0)
                .reshape(2, 3)
            )
            if expert_load is not None:
                self.expert_load += expert_load.to(self.expert_load.device)
            elif router_logits is not None:
                mask = attention_mask.reshape(-1).float()
                for layer_logits in router_logits:
                    experts = (
                        layer_logits.detach()
                        .to(self.expert_load.device)
                        .topk(top_k, dim=-1)
                        .indices
                    )
                    self.expert_load.scatter_add_(
                        0, experts.reshape(-1), mask.repeat_interleave(top_k)
                    )
            if auxiliary_loss is not None:
                self.auxiliary += torch.stack(
                    (
                        auxiliary_loss.detach().to(labels.device)
                        * (labels != -100).sum(),
                        (labels != -100).sum(),
                    )
                )

    def compute(self) -> dict[str, float]:
        statistics = torch.cat(
            (
                self.categories.flatten(),
                self.decisions.flatten(),
                self.expert_load,
                self.auxiliary,
                self.text_positions.flatten(),
            )
        )
        if dist.is_initialized():
            dist.all_reduce(statistics, group=self.group)
        values = statistics.cpu().tolist()
        scores = {}
        for index, name in enumerate(
            ("text", "speech_begin", "speech_end", "chunk_end")
        ):
            loss_sum, count, correct = values[index * 3 : index * 3 + 3]
            scores[f"{name}_tokens"] = count
            if count:
                scores[f"{name}_loss"] = loss_sum / count
                scores[f"{name}_accuracy"] = correct / count
        scores["token_accuracy"] = sum(values[2:12:3]) / max(sum(values[1:12:3]), 1)
        scores.update(decision_scores([values[12:15], values[15:18]]))
        for index, name in enumerate(("text_first", "text_continuation")):
            loss_sum, count, correct = values[-6 + index * 3 :][:3]
            scores[f"{name}_tokens"] = count
            if count:
                scores[f"{name}_loss"] = loss_sum / count
                scores[f"{name}_accuracy"] = correct / count
        expert_load = statistics[18:-8]
        if values[-7]:
            scores["router_aux_loss"] = values[-8] / values[-7]
            mean_load = expert_load.mean()
            scores["expert_load_cv"] = (
                expert_load.std(unbiased=False) / mean_load.clamp_min(1)
            ).item()
            scores["expert_load_max_over_mean"] = (
                expert_load.max() / mean_load.clamp_min(1)
            ).item()
            for index, load in enumerate(expert_load.cpu().tolist()):
                scores[f"expert_{index}_fraction"] = load / max(sum(values[18:-8]), 1)
        return scores

    def reset(self) -> None:
        self.categories.zero_()
        self.text_positions.zero_()
        self.decisions.zero_()
        self.expert_load.zero_()
        self.auxiliary.zero_()


def weighted_causal_objective(
    outputs: Qwen4MoeCausalLMOutputWithPast,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    loss_weights: tuple[float, ...],
    auxiliary_coefficient: float,
    top_k: int,
    metrics: DuplexMetrics | None,
    num_items_in_batch: torch.Tensor | int | None = None,
    data_parallel_size: int = 1,
    expert_load: torch.Tensor | None = None,
) -> torch.Tensor:
    shifted_labels = functional.pad(labels[:, 1:], (0, 1), value=-100)
    valid = shifted_labels != -100
    selected_labels = shifted_labels[valid]
    if outputs.logits.ndim == 2:
        selected_logits = outputs.logits
    else:
        selected_logits = outputs.logits[valid]
    selected_losses = functional.cross_entropy(
        selected_logits.float(), selected_labels, reduction="none"
    )
    selected_weights = torch.full_like(selected_losses, loss_weights[0])
    for token, weight in zip(
        (ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END), loss_weights[1:], strict=True
    ):
        selected_weights = torch.where(
            selected_labels == token, weight, selected_weights
        )
    weighted_sum = (selected_losses * selected_weights).sum()
    local_count = valid.sum()
    if num_items_in_batch is None:
        denominator = local_count
    else:
        denominator = num_items_in_batch
    loss = weighted_sum / denominator
    if outputs.aux_loss is not None:
        loss = (
            loss
            + auxiliary_coefficient
            * outputs.aux_loss.to(loss.device)
            * local_count
            / denominator
        )
    if num_items_in_batch is not None:
        loss = loss * data_parallel_size
    if metrics is None:
        return loss
    token_losses = selected_losses.detach().new_zeros(shifted_labels.shape)
    token_losses[valid] = selected_losses.detach()
    predictions = torch.zeros_like(shifted_labels)
    predictions[valid] = selected_logits.detach().argmax(dim=-1)
    controls = [
        shifted_labels == token for token in (ASSISTANT_BEGIN, ASSISTANT_END, CHUNK_END)
    ]
    category_masks = [valid & ~(controls[0] | controls[1] | controls[2]), *controls]
    metrics.update(
        token_losses,
        shifted_labels,
        predictions,
        category_masks,
        outputs.router_logits,
        attention_mask,
        outputs.aux_loss,
        top_k,
        expert_load=expert_load,
    )
    return loss


class DuplexShardingCallback(TrainerCallback):
    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: nn.Module,
        **kwargs: object,
    ) -> TrainerControl:
        for name, module in model.named_modules():
            if isinstance(module, FSDPModule):
                # The PLE table must not overlap another layer's backward allocation.
                module.set_modules_to_backward_prefetch([module])
                if name.endswith("ngram_embedding"):
                    module.set_reshard_after_forward(False, recurse=False)
        if args.process_index == 0:
            parameter_dtypes: dict[str, int] = {}
            for parameter in model.parameters():
                if parameter.requires_grad:
                    dtype = str(parameter.dtype)
                    parameter_dtypes[dtype] = (
                        parameter_dtypes.get(dtype, 0) + parameter.numel()
                    )
            print(
                json.dumps({"trainable_parameter_dtypes": parameter_dtypes}), flush=True
            )
        return control


class DuplexTrainer(Seq2SeqTrainer):
    def __init__(
        self,
        model: PreTrainedModel,
        args: Seq2SeqTrainingArguments,
        template: Template,
        train_dataset: Dataset,
        eval_dataset: Dataset | None,
        loss_weights: list[float],
        generation_samples: int = 4,
        generation_max_new_tokens: int = 64,
    ) -> None:
        if (
            len(loss_weights) != 4
            or any(not math.isfinite(weight) or weight < 0 for weight in loss_weights)
            or not any(loss_weights)
        ):
            raise ValueError(
                "Four finite, nonnegative loss weights with a positive sum are required."
            )
        if (
            args.loss_type is not None
            or args.label_smoothing_factor
            or args.enable_dft_loss
            or args.enable_channel_loss
        ):
            raise ValueError("DuplexTrainer supplies its own weighted causal loss.")
        if template.sequence_parallel_size != 1 or template.padding_free:
            raise ValueError(
                "DuplexTrainer requires ordinary padded data parallel batches."
            )
        super().__init__(
            model=model,
            args=args,
            template=template,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )
        if generation_samples < 0 or generation_max_new_tokens <= 0:
            raise ValueError(
                "Generation samples must be nonnegative and token budget positive."
            )
        self.generation_samples = generation_samples
        self.generation_max_new_tokens = generation_max_new_tokens
        self.add_callback(DuplexShardingCallback())
        self.loss_weights = tuple(loss_weights)
        self.num_experts_per_token = model.config.text_config.num_experts_per_tok
        for mode in ("train", "eval"):
            self.custom_metrics[mode]["duplex"] = DuplexMetrics(
                args.device, model.config.text_config.num_experts
            )

    def evaluate(
        self,
        eval_dataset: Dataset | None = None,
        ignore_keys: list[str] | None = None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if self.generation_samples == 0 or dataset is None:
            return metrics
        model = self.model_wrapped
        was_training = model.training
        model.eval()
        records = []
        max_context = self.template.max_length
        if self.generation_max_new_tokens >= max_context:
            raise ValueError(
                "Generation budget must be smaller than the context window."
            )
        try:
            with torch.inference_mode():
                sample_count = min(self.generation_samples, len(dataset))
                for sample_number in range(sample_count):
                    index = sample_number * len(dataset) // sample_count
                    sample = dataset[index]
                    target_start = next(
                        position
                        for position, label in enumerate(sample["labels"])
                        if label != -100
                    )
                    prefix = sample["input_ids"][:target_start]
                    token_budget = min(
                        self.generation_max_new_tokens, max_context - len(prefix)
                    )
                    reference = []
                    for token in sample["input_ids"][target_start:]:
                        reference.append(token)
                        if token == CHUNK_END:
                            break
                    generated = []
                    input_ids = torch.tensor([prefix], device=self.args.device)
                    for _ in range(token_budget):
                        # Every FSDP rank executes the same forwards and stopping decision.
                        with self.compute_loss_context_manager():
                            output = model(
                                input_ids=input_ids,
                                attention_mask=torch.ones_like(input_ids),
                                use_cache=False,
                                output_router_logits=False,
                                logits_to_keep=1,
                            )
                        token = output.logits[:, -1].argmax(dim=-1)
                        if dist.is_initialized():
                            dist.broadcast(token, src=0)
                        del output
                        generated.append(token.item())
                        input_ids = torch.cat((input_ids, token[:, None]), dim=1)
                        if generated[-1] == CHUNK_END:
                            break
                    records.append(
                        {
                            "window_index": index,
                            "prompt_ids": prefix,
                            "reference_ids": reference,
                            "generated_ids": generated,
                            "reference_text": self.template.tokenizer.decode(
                                reference, skip_special_tokens=False
                            ),
                            "generated_text": self.template.tokenizer.decode(
                                generated, skip_special_tokens=False
                            ),
                            "ended": generated[-1] == CHUNK_END,
                        }
                    )
        finally:
            model.train(was_training)
        if self.is_world_process_zero():
            destination = Path(self.args.output_dir).parent / "validation_inference"
            destination.mkdir(parents=True, exist_ok=True)
            (destination / f"step-{self.state.global_step}.json").write_text(
                json.dumps(
                    {
                        "step": self.state.global_step,
                        "eval_loss": metrics[f"{metric_key_prefix}_loss"],
                        "samples": records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        return metrics

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Qwen4MoeCausalLMOutputWithPast]:
        labels = inputs.pop("labels")
        inputs.pop("compute_loss_func", None)
        inputs.pop("text_position_ids", None)
        inputs.pop("channel", None)
        outputs = model(**inputs)
        mode = "train" if self.model.training else "eval"
        loss = weighted_causal_objective(
            outputs,
            labels,
            inputs["attention_mask"],
            self.loss_weights,
            self.args.router_aux_loss_coef,
            self.num_experts_per_token,
            self.custom_metrics[mode]["duplex"],
            num_items_in_batch,
            (
                self.accelerator.num_processes
                if self.args.average_tokens_across_devices
                else 1
            ),
        )
        outputs.loss = loss
        return (loss, outputs) if return_outputs else loss
