"""Export frozen BF16 replay weights from the pinned actor and audit their shards."""

import hashlib
import json
import os
from pathlib import Path


def enabled():
    return os.environ.get("TIM_CHECKPOINT_WEIGHT_ONLY_MILESTONES") == "1"


def export(actor, destination):
    from slime.backends.megatron_utils.hf_checkpoint_saver import save_hf_model_to_path

    save_hf_model_to_path(actor.args, destination, actor.model)


def _file_info(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def record(directory, completed_updates, weight_sha256):
    from safetensors import safe_open
    from .checkpoint_policy import atomic_json

    shards = sorted(directory.glob("*.safetensors"))
    if not shards or not (directory / "config.json").is_file():
        raise ValueError(f"Missing replay weights or config at {directory}")
    names = set()
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            keys = set(tensors.keys())
            if keys & names or any(tensors.get_slice(key).get_dtype() != "BF16" for key in keys):
                raise ValueError(f"Expected a unique BF16 weight for each tensor in {shard}")
            names |= keys
    if not names:
        raise ValueError(f"Empty BF16 replay checkpoint at {directory}")
    manifest = dict(completed_updates=completed_updates, format="hf-bf16",
                    source_weight_sha256=weight_sha256, tensor_count=len(names),
                    shards={p.name: _file_info(p) for p in shards})
    atomic_json(directory / "weight-milestone.json", manifest)


def validate(directory, completed_updates, *, verify_payload=False):
    directory = Path(directory)
    info = json.loads((directory / "weight-milestone.json").read_text())
    shards = info["shards"]
    if (info["completed_updates"] != completed_updates or info["format"] != "hf-bf16"
            or not info["source_weight_sha256"] or info["tensor_count"] <= 0
            or not shards or not (directory / "config.json").is_file()
            or {p.name for p in directory.glob("*.safetensors")} != shards.keys()):
        raise ValueError(f"Invalid replay milestone at update {completed_updates}")
    for name, expected in shards.items():
        path = directory / name
        if path.stat().st_size != expected["bytes"] or (verify_payload and _file_info(path) != expected):
            raise ValueError(f"Invalid replay weight shard {path}")
    return info
