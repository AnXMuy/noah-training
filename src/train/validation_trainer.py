from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule


@torch.no_grad()
def validation_router_statistics(
    router_logits: tuple[torch.Tensor, ...],
    attention_mask: torch.Tensor,
    supervised_counts: torch.Tensor,
    num_experts: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    layers_by_device: dict[torch.device, list[torch.Tensor]] = defaultdict(list)
    for layer_logits in router_logits:
        layers_by_device[layer_logits.device].append(layer_logits)
    batch_size, sequence_length = attention_mask.shape
    output_device = supervised_counts.device
    assignment_counts = torch.zeros(batch_size, num_experts, device=output_device)
    probability_sums = torch.zeros_like(assignment_counts)
    expert_load = torch.zeros(num_experts, device=output_device)
    for device, layers in layers_by_device.items():
        logits = torch.stack(layers).reshape(
            len(layers), batch_size, sequence_length, num_experts
        )
        mask = attention_mask.to(device=device, dtype=torch.float32)
        probabilities = logits.softmax(dim=-1)
        assignments = probabilities.topk(top_k, dim=-1).indices
        indices = assignments.permute(1, 0, 2, 3).reshape(batch_size, -1)
        assignment_weights = (
            mask[:, None, :, None]
            .expand(batch_size, len(layers), sequence_length, top_k)
            .reshape(batch_size, -1)
        )
        counts = torch.zeros(batch_size, num_experts, device=device)
        counts.scatter_add_(1, indices, assignment_weights)
        assignment_counts += counts.to(output_device)
        probability_sums += (
            (probabilities.float() * mask[None, :, :, None])
            .sum(dim=(0, 2))
            .to(output_device)
        )
        # Note (Codex): Softmax ties require raw-logit Top-k for unchanged diagnostics.
        raw_indices = logits.topk(top_k, dim=-1).indices
        raw_counts = torch.zeros_like(counts)
        raw_counts.scatter_add_(
            1,
            raw_indices.permute(1, 0, 2, 3).reshape(batch_size, -1),
            assignment_weights,
        )
        active = supervised_counts.to(device).gt(0).unsqueeze(1)
        expert_load += (raw_counts * active).sum(dim=0).to(output_device)
    rows = attention_mask.to(output_device).sum(dim=1) * len(router_logits)
    denominator = rows.clamp_min(1).float().unsqueeze(1)
    per_sample_loss = (
        assignment_counts / denominator * (probability_sums / denominator)
    ).sum(dim=1) * num_experts
    auxiliary_loss = (per_sample_loss * supervised_counts).sum() / (
        supervised_counts.sum().clamp_min(1)
    )
    return auxiliary_loss, expert_load


@contextmanager
def validation_parameter_cache(
    model: nn.Module,
    devices: tuple[torch.device, torch.device],
    budget_gib: float,
    group: dist.ProcessGroup | None,
) -> Iterator[dict[str, float | int]]:
    candidates = [
        module
        for module in model.modules()
        if isinstance(module, FSDPModule)
        and not any(
            isinstance(child, FSDPModule)
            for child in module.modules()
            if child is not module
        )
    ]
    if budget_gib <= 0 or not candidates:
        yield {"cached_modules": 0, "cached_parameter_gib": 0.0}
        return
    unique_devices = list(dict.fromkeys(devices))
    available = []
    for device in unique_devices:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        reclaimable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        available.append(
            min(budget_gib * 2**30, max(0, free_bytes + reclaimable - 8 * 2**30))
        )
    limits = torch.tensor(available, device=devices[-1], dtype=torch.float64)
    dist.all_reduce(limits, op=dist.ReduceOp.MIN, group=group)
    remaining = dict(zip(unique_devices, limits.cpu().tolist(), strict=True))
    sizes = {
        module: sum(
            parameter.numel() * parameter.element_size()
            for parameter in module.parameters()
        )
        for module in candidates
    }
    cached = []
    parameter_bytes = 0
    for module in sorted(candidates, key=sizes.__getitem__, reverse=True):
        device = next(module.parameters()).device
        size = sizes[module]
        if size <= remaining[device]:
            cached.append(module)
            remaining[device] -= size
            parameter_bytes += size
    try:
        for module in cached:
            module.set_reshard_after_forward(False, recurse=False)
        yield {
            "cached_modules": len(cached),
            "cached_parameter_gib": parameter_bytes / 2**30,
        }
    finally:
        for module in reversed(cached):
            module.reshard()
            module.set_reshard_after_forward(True, recurse=False)
