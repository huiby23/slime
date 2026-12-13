"""Save the paired runs' common Megatron state before the first rollout."""

import fcntl
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

from .checkpoint_policy import atomic_json, set_rollout_save, set_trainer_save


def protocol(args):
    resume_step = int(os.environ.get("TIM_RESUME_COMPLETED", "0"))
    if resume_step:
        assert args.start_rollout_id == resume_step
    else:
        assert args.start_rollout_id in (None, 0)
    assert not args.use_critic and not args.release_train and not args.offload_train
    assert args.rollout_data_transport == "object-store"
    assert args.save_interval == args.eval_interval == 25
    assert not args.skip_eval_before_train and not args.async_save
    assert not args.no_save_optim and not args.no_save_rng


def spec(plan):
    config = plan["config"]
    return dict(
        model=plan["model"],
        datasets=plan["data"],
        training=config["training"],
        optimizer=config["optimizer"],
        deterministic_training=config["enable_deterministic_training"],
        slime_commit=plan["slime_commit"],
        source_bundle_sha256=plan["source_bundle_sha256"],
        image_id=plan["image_id"],
    )


def write_initial_model(actor, destination):
    import numpy as np
    import torch
    from megatron.core.tensor_parallel import get_cuda_rng_tracker

    previous = set_trainer_save(actor, destination)
    optimizer = actor.optimizer
    wrappers = getattr(optimizer, "chained_optimizers", (optimizer,))
    prior_states = []
    py_rng, np_rng = random.getstate(), np.random.get_state()
    tracker = get_cuda_rng_tracker()
    tracked_states = {name: state.clone() for name, state in tracker.get_states().items()}
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for wrapper in wrappers:
                inner = wrapper.optimizer
                prior_states.append((inner, {p: dict(values) for p, values in inner.state.items()}))
                # Megatron uses lazy fused-Adam state. Materialize zero moments
                # for serialization, then restore the live optimizer verbatim.
                wrapper.init_state_fn(inner, wrapper.config)
            actor.save_model(0, force_sync=True)
    finally:
        for inner, prior in prior_states:
            inner.state.clear()
            inner.state.update(prior)
        tracker.set_states(tracked_states)
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        set_trainer_save(actor, previous)


def record_snapshot(path, completed, iteration, cursor_step, *, write=True):
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    assert int((path / "latest_checkpointed_iteration.txt").read_text()) == iteration
    cursor = path / "rollout" / f"global_dataset_state_dict_{cursor_step}.pt"
    assert cursor.is_file()
    model = path / f"iter_{iteration:07d}"
    index = FileSystemReader(model).read_metadata()
    keys = index.state_dict_metadata
    for suffix in (".param", ".exp_avg", ".exp_avg_sq"):
        if not any(key.startswith("optimizer.") and key.endswith(suffix) for key in keys):
            raise RuntimeError(f"Missing checkpoint optimizer tensor {suffix} at update {completed}")
    assert any(key.startswith("rng_state") for key in keys)
    weights = {
        name for name, value in keys.items() if isinstance(value, TensorStorageMetadata)
        and name.startswith(("decoder.", "embedding.")) and name.endswith("weight")
    }
    assert weights and all(keys[name].properties.dtype == torch.bfloat16 for name in weights)
    weight_hash = hashlib.sha256()
    count = 0
    shards = sorted(model.glob("*.distcp"))
    assert shards
    for shard in shards:
        pieces = [(key, entry) for key, entry in index.storage_data.items()
                  if entry.relative_path == shard.name and key.fqn in weights]
        with shard.open("rb") as stream:
            for key, entry in sorted(pieces, key=lambda item: item[1].offset):
                count += 1
                weight_hash.update(json.dumps([key.fqn, list(key.offset), entry.length]).encode())
                stream.seek(entry.offset)
                remaining = entry.length
                while remaining:
                    block = stream.read(min(remaining, 8 * 2**20))
                    if not block:
                        raise EOFError(f"Incomplete checkpoint shard {shard}")
                    weight_hash.update(block)
                    remaining -= len(block)
    assert count == sum(len(keys[name].chunks) for name in weights)
    manifest = dict(
        completed=True, completed_updates=completed, megatron_iteration=iteration,
        cursor_rollout_id=cursor_step, weight_sha256=weight_hash.hexdigest(), weight_chunks=count,
        shards={str(shard.relative_to(path)): shard.stat().st_size for shard in shards},
        allocated_bytes=sum(item.stat().st_blocks * 512 for item in path.rglob("*")),
    )
    if write:
        atomic_json(path / "checkpoint-manifest.json", manifest)
    return manifest


def validate_reused(plan, args, *, verify_payload=False):
    import torch

    protocol(args)
    target = Path("/initial-checkpoint/step_0000000")
    assert args.load == str(target) and args.finetune and args.no_load_optim and args.no_load_rng
    expected = spec(plan)
    previous = json.loads((target / "initial-spec.json").read_text())
    for key, value in expected.items():
        if key != "source_bundle_sha256" and previous[key] != value:
            raise ValueError(f"Phase 3.5 initial checkpoint protocol mismatch: {key}")
    raw = (target / "checkpoint-manifest.json").read_bytes()
    manifest = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == plan["initial_checkpoint_identity"]["manifest_sha256"]
    assert manifest["completed"] and manifest["completed_updates"] == 0 and manifest["cursor_rollout_id"] == -1
    assert manifest["weight_sha256"] == plan["initial_checkpoint_identity"]["weight_sha256"]
    assert (target / "latest_checkpointed_iteration.txt").read_text().strip() == "0"
    assert manifest["shards"] and all((target / p).stat().st_size == n for p, n in manifest["shards"].items())
    cursor = torch.load(target / "rollout/global_dataset_state_dict_-1.pt", map_location="cpu", weights_only=False)
    assert all(cursor[key] == 0 for key in ("sample_offset", "epoch_id", "sample_group_index", "sample_index"))
    if verify_payload:
        measured = record_snapshot(target, 0, 0, -1, write=False)
        assert measured["weight_sha256"] == manifest["weight_sha256"]
    return dict(host_path=str(Path(plan["paths"]["initial_checkpoint_root"]) / target.name),
                fresh_optimizer_scheduler_rng=True, cursor_starts_at_zero=True, **manifest)


def save_shared(args, actor_model, rollout_manager):
    import ray
    import torch

    protocol(args)
    plan = json.loads(Path("/output/resolved-config.json").read_text())
    if os.environ.get("TIM_REUSE_INITIAL_CHECKPOINT") == "1":
        manifest = validate_reused(plan, args)
        atomic_json(Path(args.save).parent / "initial-checkpoint.json", manifest)
        return
    shared = Path("/initial-checkpoint")
    target = shared / "step_0000000"
    expected = spec(plan)
    with (shared / ".step-zero.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix=".step-zero-", dir=shared) as work:
                pending = Path(work)
                manager_root = ray.get(rollout_manager.__ray_call__.remote(set_rollout_save, work))
                try:
                    ray.get(rollout_manager.save.remote(-1))
                finally:
                    ray.get(rollout_manager.__ray_call__.remote(set_rollout_save, manager_root))
                cursor = torch.load(pending / "rollout/global_dataset_state_dict_-1.pt", weights_only=False)
                assert all(cursor[key] == 0 for key in ("sample_offset", "epoch_id", "sample_group_index", "sample_index"))
                (actor,) = actor_model._actor_handlers
                ray.get(actor.__ray_call__.remote(write_initial_model, work))
                manifest = record_snapshot(pending, 0, 0, -1)
                atomic_json(pending / "initial-spec.json", expected)
                pending.rename(target)
        else:
            if json.loads((target / "initial-spec.json").read_text()) != expected:
                raise RuntimeError("Shared initial checkpoint belongs to a different training protocol")
            manifest = json.loads((target / "checkpoint-manifest.json").read_text())
            assert manifest["completed"] and manifest["completed_updates"] == 0
        atomic_json(Path(args.save).parent / "initial-checkpoint.json", dict(
            host_path=str(Path(plan["paths"]["initial_checkpoint_root"]) / target.name),
            **manifest,
        ))


def wrap_create_training_models(create):
    def create_with_initial(args, pgs, rollout_manager):
        actor, critic = create(args, pgs, rollout_manager)
        assert critic is None and args.start_rollout_id == 0
        save_shared(args, actor, rollout_manager)
        return actor, critic

    return create_with_initial


def enabled():
    return os.environ.get("TIM_SHARED_INITIAL_CHECKPOINT") == "1"
