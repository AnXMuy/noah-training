import json
import math
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM


class DecoderStage(nn.Module):
    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, **kwargs)
        return hidden_states


class EmbeddingPart(nn.Embedding):
    def forward(self, indices: torch.Tensor, dependency: torch.Tensor) -> torch.Tensor:
        # A differentiable input lets FSDP release this part immediately in backward.
        return super().forward(indices) + dependency * 0


class PartitionedEmbedding(nn.Module):
    def __init__(self, rows: int, dimension: int, parts: int) -> None:
        super().__init__()
        self.rows_per_part = math.ceil(rows / parts)
        self.parts = parts
        self.register_buffer("anchor", torch.empty(0), persistent=False)
        for index in range(parts):
            count = min(self.rows_per_part, rows - index * self.rows_per_part)
            self.add_module(
                f"shard_{index}",
                EmbeddingPart(count, dimension, device="meta", dtype=torch.bfloat16),
            )

    @property
    def weight(self) -> torch.Tensor:
        return self.anchor

    def add_part(
        self, output: torch.Tensor, indices: torch.Tensor, index: int
    ) -> torch.Tensor:
        embedding = self.get_submodule(f"shard_{index}")
        relative = indices - index * self.rows_per_part
        valid = (relative >= 0) & (relative < embedding.num_embeddings)
        values = embedding(
            relative.clamp(0, embedding.num_embeddings - 1), output
        ) * valid.unsqueeze(-1)
        return output + values

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        first = self.get_submodule("shard_0")
        output = torch.zeros(
            (*indices.shape, first.embedding_dim),
            device=indices.device,
            dtype=torch.bfloat16,
        )
        output.requires_grad_(torch.is_grad_enabled())
        for index in range(self.parts):
            output = self.add_part(output, indices, index)
        return output


def move_inputs(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(move_inputs(item, device) for item in value)
    if isinstance(value, dict):
        return {name: move_inputs(item, device) for name, item in value.items()}
    return value


def place_inputs(
    module: nn.Module,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    device: torch.device,
) -> tuple[tuple[object, ...], dict[str, object]]:
    return (
        tuple(move_inputs(value, device) for value in args),
        {name: move_inputs(value, device) for name, value in kwargs.items()},
    )


def balanced_split(model: Qwen4MoeForCausalLM) -> int:
    layer_sizes = [
        sum(p.numel() for p in layer.parameters()) for layer in model.model.layers
    ]
    first_size = sum(p.numel() for p in model.model.embed_tokens.parameters())
    last_size = sum(p.numel() for p in model.lm_head.parameters()) + sum(
        p.numel() for p in model.model.hyper_connection_mixer.parameters()
    )
    total = first_size + last_size + sum(layer_sizes)
    prefix_sizes = [
        first_size + sum(layer_sizes[:index]) for index in range(1, len(layer_sizes))
    ]
    return min(
        range(1, len(layer_sizes)),
        key=lambda index: abs(2 * prefix_sizes[index - 1] - total),
    )


def build_parallel_model(
    checkpoint: Path,
    devices: tuple[torch.device, torch.device],
    split_layer: int | None = None,
    shard_group_size: int | None = None,
) -> tuple[Qwen4MoeForCausalLM, list[FSDPModule], dict[str, object]]:
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True).text_config
    config._attn_implementation = "sdpa"
    config.output_router_logits = True
    config.use_cache = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    with init_empty_weights():
        model = Qwen4MoeForCausalLM(config).to(dtype=torch.bfloat16)
    for layer in model.model.layers:
        if layer.ple is not None:
            embedding = layer.ple.ple_embedding.ngram_embedding
            layer.ple.ple_embedding.ngram_embedding = PartitionedEmbedding(
                embedding.num_embeddings,
                embedding.embedding_dim,
                config.split_ngram_parts,
            )
    buffers = {name: buffer.clone() for name, buffer in model.named_buffers()}
    split = balanced_split(model) if split_layer is None else split_layer
    if not 0 < split < len(model.model.layers):
        raise ValueError("The split must leave decoder layers on both devices.")
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    shard_group_size = world_size if shard_group_size is None else shard_group_size
    if shard_group_size < 1 or world_size % shard_group_size:
        raise ValueError("Shard group size must divide the data parallel world size.")
    replica_count = world_size // shard_group_size
    shard_rank = rank % shard_group_size
    meshes = []
    for device in devices:
        with torch.cuda.device(device):
            if replica_count == 1:
                group = dist.new_group(backend="nccl")
                mesh = DeviceMesh.from_group(group, "cuda")
            else:
                shard_group = None
                replica_group = None
                for replica in range(replica_count):
                    ranks = list(
                        range(
                            replica * shard_group_size, (replica + 1) * shard_group_size
                        )
                    )
                    group = dist.new_group(ranks, backend="nccl")
                    if rank in ranks:
                        shard_group = group
                for offset in range(shard_group_size):
                    ranks = list(range(offset, world_size, shard_group_size))
                    group = dist.new_group(ranks, backend="nccl")
                    if rank in ranks:
                        replica_group = group
                mesh = DeviceMesh.from_group(
                    [replica_group, shard_group],
                    "cuda",
                    mesh=torch.arange(world_size).reshape(
                        replica_count, shard_group_size
                    ),
                    mesh_dim_names=("replicate", "shard"),
                )
            meshes.append(mesh)
    units = [("model.embed_tokens", model.model.embed_tokens, 0)]
    units.extend(
        (f"model.layers.{index}", layer, int(index >= split))
        for index, layer in enumerate(model.model.layers)
    )
    units.extend(
        [
            ("model.hyper_connection_mixer", model.model.hyper_connection_mixer, 1),
            ("lm_head", model.lm_head, 1),
        ]
    )
    mapping = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    sharded_modules = []
    parameter_counts = [0, 0]
    for name, module, stage in units:
        device = devices[stage]
        parameter_counts[stage] += sum(
            parameter.numel() for parameter in module.parameters()
        )
        module.register_forward_pre_hook(
            partial(place_inputs, device=device), with_kwargs=True
        )
        with torch.cuda.device(device):
            for child in module.modules():
                if isinstance(child, PartitionedEmbedding):
                    for embedding in child.children():
                        fully_shard(
                            embedding, mesh=meshes[stage], reshard_after_forward=True
                        )
                        embedding.set_modules_to_backward_prefetch([embedding])
                        sharded_modules.append(embedding)
            fully_shard(module, mesh=meshes[stage], reshard_after_forward=True)
            module.to_empty(device=device)
            module.set_modules_to_backward_prefetch([module])
        sharded_modules.append(module)
        for suffix, parameter in module.named_parameters():
            target = f"{name}.{suffix}"
            source = (
                target
                if target.startswith("lm_head.")
                else target.replace("model.", "model.language_model.", 1)
            )
            if not isinstance(parameter, DTensor):
                raise TypeError(f"Unsharded training parameter: {target}")
            local = parameter.to_local()
            rows = parameter.shape[0]
            chunk = math.ceil(rows / shard_group_size)
            start = shard_rank * chunk
            stop = min(start + local.shape[0], rows)
            with safe_open(
                checkpoint / mapping[source], framework="pt", device="cpu"
            ) as weights:
                values = weights.get_slice(source)[start:stop]
            with torch.no_grad():
                local.copy_(values.to(device=device, dtype=parameter.dtype))
    for name, buffer in buffers.items():
        parent, _, field = name.rpartition(".")
        device = devices[0]
        if name.startswith("model.layers."):
            index = int(name.split(".")[2])
            device = devices[int(index >= split)]
        elif name.startswith("model.hyper_connection_mixer"):
            device = devices[1]
        model.get_submodule(parent).register_buffer(
            field, buffer.to(device), persistent=field != "anchor"
        )
    stages = [
        DecoderStage(list(model.model.layers[:split])),
        DecoderStage(list(model.model.layers[split:])),
    ]
    for index, stage in enumerate(stages):
        stage.register_forward_pre_hook(
            partial(place_inputs, device=devices[index]), with_kwargs=True
        )
        with torch.cuda.device(devices[index]):
            fully_shard(stage, mesh=meshes[index], reshard_after_forward=True)
        sharded_modules.append(stage)
    model.model.layers = nn.ModuleList(stages)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for stage in stages:
        for layer in stage.layers:
            if layer.ple is not None:
                layer.gradient_checkpointing = False
    layout = {
        "split_layer": split,
        "shard_group_size": shard_group_size,
        "replica_count": replica_count,
        "stage_parameter_counts": parameter_counts,
        "devices": [str(device) for device in devices],
    }
    return model, sharded_modules, layout


def local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def clip_gradients(
    model: nn.Module, max_norm: float, device: torch.device, group: dist.ProcessGroup
) -> float:
    squared_norm = torch.zeros((), device=device)
    grouped_gradients: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient = local_tensor(parameter.grad)
        grouped_gradients.setdefault((gradient.device, gradient.dtype), []).append(
            gradient
        )
    for gradients in grouped_gradients.values():
        norms = torch._foreach_norm(gradients, 2, dtype=torch.float32)
        squared_norm += torch.stack(norms).square().sum().to(device)
    dist.all_reduce(squared_norm, group=group)
    norm = squared_norm.sqrt()
    factor = (max_norm / (norm + 1e-6)).clamp(max=1)
    for (gradient_device, _), gradients in grouped_gradients.items():
        torch._foreach_mul_(gradients, factor.to(gradient_device))
    return norm.item()
