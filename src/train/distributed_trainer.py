import hashlib
import sys
import uuid
from pathlib import Path

import torch
import torch.distributed as dist


def verify_shared_training_run(
    model: Path, encoded_data: Path, output: Path, settings_json: str
) -> None:
    rank = dist.get_rank()
    output.mkdir(parents=True, exist_ok=True)
    tokens = [uuid.uuid4().hex if rank == 0 else ""]
    dist.broadcast_object_list(tokens, src=0)
    probe = output / f".distributed-probe-{tokens[0]}"
    probe.mkdir(exist_ok=True)
    own_marker = probe / f"rank-{rank}"
    own_marker.write_text(str(rank))
    dist.barrier()
    visible = all(
        (probe / f"rank-{index}").is_file() for index in range(dist.get_world_size())
    )
    code_digest = hashlib.sha256()
    project = Path(__file__).resolve().parents[2]
    for directory in ("train", "dataloader", "dataloader/utils"):
        for path in sorted((project / "src" / directory).glob("*.py")):
            code_digest.update(str(path.relative_to(project)).encode())
            code_digest.update(path.read_bytes())
    manifest = encoded_data / "split_manifest.json"
    payload = {
        "shared_output": visible,
        "settings": settings_json,
        "code_sha256": code_digest.hexdigest(),
        "split_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model_config_sha256": hashlib.sha256(
            (model / "config.json").read_bytes()
        ).hexdigest(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    observations: list[dict[str, str | bool] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(observations, payload)
    dist.barrier()
    own_marker.unlink()
    dist.barrier()
    if rank == 0 and visible:
        probe.rmdir()
    dist.barrier()
    if not all(observation["shared_output"] for observation in observations):
        raise ValueError(
            "All ranks must share the output directory so checkpoint shards and completion markers are visible."
        )
    if any(observation != payload for observation in observations):
        raise ValueError(
            "Training settings, code, data split, model, or runtime differ across ranks."
        )
