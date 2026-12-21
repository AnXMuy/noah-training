import json
import math
import random
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from src.train.parallel import local_tensor


class ShardedAdamW:
    def __init__(
        self,
        model: nn.Module,
        weight_decay: float = 0.1,
        gpu_budget_gib: float = -1,
        fused: bool = True,
    ) -> None:
        if not math.isfinite(gpu_budget_gib) or gpu_budget_gib < -1:
            raise ValueError("Optimizer GPU budget must be -1 or nonnegative GiB.")
        self.parameters = dict(model.named_parameters())
        self.weight_decay = weight_decay
        self.fused = fused
        self.step_tensors: dict[torch.device, torch.Tensor] = {}
        self.states: dict[str, dict[str, torch.Tensor]] = {}
        self.state_devices: dict[str, torch.device] = {}
        allocated: dict[torch.device, int] = {}
        for name, parameter in self.parameters.items():
            device = parameter.device
            state_bytes = local_tensor(parameter).numel() * 12
            used = allocated.get(device, 0)
            if gpu_budget_gib == -1 or used + state_bytes <= gpu_budget_gib * 2**30:
                self.state_devices[name] = device
                allocated[device] = used + state_bytes
            else:
                self.state_devices[name] = torch.device("cpu")
        self.step_number = 0

    @torch.no_grad()
    def step(self, learning_rate: float) -> None:
        self.step_number += 1
        beta1, beta2 = 0.9, 0.95
        correction1 = 1 - beta1**self.step_number
        correction2 = math.sqrt(1 - beta2**self.step_number)
        for step_tensor in self.step_tensors.values():
            step_tensor.fill_(self.step_number)
        for name, parameter in self.parameters.items():
            if parameter.grad is None:
                continue
            values = local_tensor(parameter).view(-1)
            gradient = local_tensor(parameter.grad).view(-1)
            if name not in self.states:
                device = self.state_devices[name]
                self.states[name] = {
                    "master": values.to(device=device, dtype=torch.float32, copy=True),
                    "first": torch.zeros(
                        values.shape, device=device, dtype=torch.float32
                    ),
                    "second": torch.zeros(
                        values.shape, device=device, dtype=torch.float32
                    ),
                }
            state = self.states[name]
            decay = self.weight_decay if parameter.ndim >= 2 else 0.0
            should_fuse = self.fused and state["master"].device.type == "cuda"
            if should_fuse and values.device not in self.step_tensors:
                self.step_tensors[values.device] = torch.tensor(
                    float(self.step_number), device=values.device
                )
            # Note (Codex): Larger resident chunks amortize launches with 64 MiB FP32 gradients.
            chunk_elements = 16777216 if should_fuse else 1048576
            for start in range(0, values.numel(), chunk_elements):
                stop = start + chunk_elements
                grad = gradient[start:stop].float()
                master = state["master"][start:stop].to(values.device)
                first = state["first"][start:stop].to(values.device)
                second = state["second"][start:stop].to(values.device)
                if should_fuse:
                    torch._fused_adamw_(
                        [master],
                        [grad],
                        [first],
                        [second],
                        [],
                        [self.step_tensors[values.device]],
                        amsgrad=False,
                        lr=learning_rate,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=decay,
                        eps=1e-8,
                        maximize=False,
                    )
                else:
                    first.lerp_(grad, 1 - beta1)
                    second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    denominator = second.sqrt().div_(correction2).add_(1e-8)
                    master.mul_(1 - learning_rate * decay)
                    master.addcdiv_(
                        first, denominator, value=-learning_rate / correction1
                    )
                values[start:stop].copy_(master)
                if state["master"].device != values.device:
                    state["master"][start:stop].copy_(master)
                    state["first"][start:stop].copy_(first)
                    state["second"][start:stop].copy_(second)

    def zero_grad(self) -> None:
        for parameter in self.parameters.values():
            parameter.grad = None


def save_checkpoint(
    directory: Path,
    model: nn.Module,
    optimizer: ShardedAdamW,
    progress: dict[str, int | float | str | None],
    configuration: dict[str, object],
    devices: tuple[torch.device, torch.device],
    checkpoint_eval_loss: float | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank()
    if rank == 0:
        (directory / "_COMPLETE.json").unlink(missing_ok=True)
    dist.barrier()
    state = {
        "parameters": {
            name: local_tensor(parameter).detach()
            for name, parameter in model.named_parameters()
        },
        "optimizer": optimizer.states,
        "step": optimizer.step_number,
        "rng": torch.get_rng_state(),
        "cuda_rng": [torch.cuda.get_rng_state(device) for device in devices],
        "python_rng": random.getstate(),
    }
    temporary = directory / f"rank-{rank}.pt.tmp"
    torch.save(state, temporary)
    temporary.replace(directory / f"rank-{rank}.pt")
    dist.barrier()
    if rank == 0:
        metadata = {
            "progress": progress,
            "configuration": configuration,
            "world_size": dist.get_world_size(),
            "checkpoint_eval_loss": checkpoint_eval_loss,
        }
        temporary = directory / "_COMPLETE.json.tmp"
        temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        temporary.replace(directory / "_COMPLETE.json")
    dist.barrier()


def restore_checkpoint(
    directory: Path,
    model: nn.Module,
    optimizer: ShardedAdamW | None,
    configuration: dict[str, object],
    devices: tuple[torch.device, torch.device],
) -> dict[str, int | float | str | None]:
    metadata = json.loads((directory / "_COMPLETE.json").read_text())
    if (
        metadata["world_size"] != dist.get_world_size()
        or metadata["configuration"] != configuration
    ):
        raise ValueError(
            "Checkpoint topology or training configuration does not match."
        )
    state = torch.load(
        directory / f"rank-{dist.get_rank()}.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            local_tensor(parameter).copy_(state["parameters"][name])
    if optimizer is not None:
        for name, moments in state["optimizer"].items():
            device = optimizer.state_devices[name]
            optimizer.states[name] = {
                key: value.to(device, copy=True) for key, value in moments.items()
            }
        optimizer.step_number = state["step"]
        torch.set_rng_state(state["rng"])
        random.setstate(state["python_rng"])
        for device, rng in zip(devices, state["cuda_rng"], strict=True):
            torch.cuda.set_rng_state(rng, device)
    dist.barrier()
    return metadata["progress"]


def rotate_checkpoints(root: Path, best: str | None, limit: int = 2) -> None:
    complete = sorted(
        (
            path
            for path in root.glob("checkpoint-*")
            if (path / "_COMPLETE.json").is_file()
        ),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    if len(complete) <= limit:
        return

    scored: list[tuple[float, int, Path]] = []
    for path in complete:
        metadata = json.loads((path / "_COMPLETE.json").read_text())
        loss = metadata.get("checkpoint_eval_loss")
        if loss is None:
            loss = math.inf
        scored.append((float(loss), int(path.name.rsplit("-", 1)[1]), path))
    scored.sort(key=lambda item: (item[0], item[1]))
    keep = {path for _, _, path in scored[:limit]}
    keep.add(complete[-1])
    for path in complete:
        if path not in keep:
            shutil.rmtree(path)
