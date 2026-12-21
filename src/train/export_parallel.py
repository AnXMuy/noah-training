import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_checkpoint(checkpoint: Path, base: Path, output: Path) -> None:
    metadata = json.loads((checkpoint / "_COMPLETE.json").read_text())
    split = metadata["configuration"]["split_layer"]
    shard_group_size = metadata["configuration"].get(
        "shard_group_size", metadata["world_size"]
    )
    if (
        not 1 <= shard_group_size <= metadata["world_size"]
        or metadata["world_size"] % shard_group_size
    ):
        raise ValueError("Invalid checkpoint shard group size.")
    states = [
        torch.load(
            checkpoint / f"rank-{rank}.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )["parameters"]
        for rank in range(metadata["world_size"])
    ]
    names = list(states[0])
    if any(set(state) != set(names) for state in states[1:]):
        raise ValueError("Checkpoint ranks contain different parameter sets.")
    for name in names:
        for rank in range(shard_group_size, len(states)):
            if not torch.equal(
                states[rank][name], states[rank % shard_group_size][name]
            ):
                raise ValueError(f"Replicated checkpoint shards differ for {name}.")
    output.mkdir(parents=True, exist_ok=False)
    for path in base.iterdir():
        if path.is_file() and path.name != "model.safetensors.index.json":
            (output / path.name).symlink_to(os.path.relpath(path, output))
    base_index = json.loads((base / "model.safetensors.index.json").read_text())
    mapping = base_index["weight_map"]
    block = {}
    block_bytes = 0
    shard_number = 0
    for position, name in enumerate(names):
        original = name
        for stage, offset in [(0, 0), (1, split)]:
            prefix = f"model.layers.{stage}.layers."
            if name.startswith(prefix):
                layer, suffix = name[len(prefix) :].split(".", 1)
                original = f"model.layers.{int(layer) + offset}.{suffix}"
        if not original.startswith("lm_head."):
            original = original.replace("model.", "model.language_model.", 1)
        if original not in mapping:
            raise ValueError(
                f"Parameter is absent from the base checkpoint: {original}"
            )
        tensor = torch.cat([state[name] for state in states[:shard_group_size]], dim=0)
        block[original] = tensor
        block_bytes += tensor.numel() * tensor.element_size()
        if block_bytes >= 2 * 2**30 or position == len(names) - 1:
            shard_number += 1
            filename = f"trained-text-{shard_number:05d}.safetensors"
            save_file(block, output / filename, metadata={"format": "pt"})
            mapping.update({key: filename for key in block})
            block = {}
            block_bytes = 0
    index = output / "model.safetensors.index.json"
    temporary = index.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(
            {"metadata": base_index["metadata"], "weight_map": mapping}, indent=2
        )
    )
    temporary.replace(index)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export native shards for standard inference."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    export_checkpoint(arguments.checkpoint, arguments.base, arguments.output)


if __name__ == "__main__":
    main()
