"""Lossless answer and trainer-input archives for the single-rank matrix runs."""
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from slime_plugins.tim.bf16.training_validation import optimizer_tree

ROOT = Path("/output/shadow")


def token_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def write_answers(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as stream:
        for sample in samples:
            cut = len(sample.tokens) - sample.response_length
            row = dict(sample_index=sample.index, group_index=sample.group_index, prompt=sample.prompt,
                       prompt_hash=token_hash(sample.tokens[:cut]), answer_hash=token_hash(sample.tokens[cut:]),
                       response=sample.response, response_length=sample.response_length, label=sample.label,
                       reward=sample.reward, status=sample.status.value, weight_versions=sample.weight_versions)
            # Training token IDs already live in the corresponding trainer batch.
            if path.parent.name == "evaluation":
                row["token_ids"] = sample.tokens
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def record_train_answers(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    if len(samples) != args.global_batch_size:
        raise ValueError("Unexpected training answer count")
    write_answers(ROOT / "answers" / f"train-{rollout_id+1:04d}.jsonl.gz", samples)
    return False


def record_eval_answers(args, rollout_id, clean, deployed):
    mode = os.environ["TIM_MATRIX_OBSERVATION"]
    step = rollout_id + 1 if rollout_id else 0  # first post-update eval is at 25
    a, b = (result.data["gsm8k"]["samples"] for result in (clean, deployed))
    if len(a) != 512 or any(x.index != y.index or x.prompt != y.prompt for x, y in zip(a, b, strict=True)):
        raise ValueError("Expected matching clean and served evaluations on all 512 questions")
    for name, samples in (("clean", a), (mode, b)):
        write_answers(ROOT / "evaluation" / f"{name}-{step:04d}.jsonl.gz", samples)


def host_value(value):
    if hasattr(value, "load"):
        value = value.load()
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return torch.as_tensor(value).detach().cpu().contiguous()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_batch(root, iterator, step, expected):
    data = iterator.rollout_data
    fields = ("tokens", "advantages", "raw_reward", "loss_masks", "rollout_mask_sums", "log_probs",
              "rollout_log_probs", "rollout_topk_token_ids", "rollout_topk_log_probs", "total_lengths",
              "response_lengths", "partition", "sample_indices", "truncated", "rollout_ids", "rewards")
    batch = {key: [host_value(x) for x in data[key]] for key in fields}
    batch["micro_batch_indices"] = [[int(i) for i in group] for group in iterator.micro_batch_indices]
    if sorted(i for mb in batch["micro_batch_indices"] for i in mb) != list(range(expected)):
        raise ValueError("Incomplete microbatch schedule")
    if sorted(map(int, batch["partition"])) != list(range(expected)) or any(len(batch[k]) != expected for k in fields):
        raise ValueError("Incomplete single-rank training batch")
    # raw_reward is global in Slime. All other per-answer tensors use local order.
    batch["local_raw_reward"] = [batch["raw_reward"][int(i)] for i in batch["partition"]]
    with gzip.open(root / "answers" / f"train-{step+1:04d}.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    answers = {row["sample_index"]: row for row in rows}
    if len(rows) != expected or len(answers) != expected:
        raise ValueError("Training answer IDs must be unique within the batch")
    for j, length in enumerate(batch["response_lengths"]):
        row = answers[int(batch["sample_indices"][j])]
        ids = batch["tokens"][j]
        cut = len(ids) - int(length)
        if (row["response_length"] != int(length) or token_hash(ids[:cut]) != row["prompt_hash"]
                or token_hash(ids[cut:]) != row["answer_hash"]):
            raise ValueError(f"Rollout and trainer token streams differ for sample {j}")
        length = int(length)
        for key in ("rollout_topk_token_ids", "rollout_topk_log_probs"):
            if tuple(batch[key][j].shape) != (length, 128):
                raise ValueError(f"Unexpected {key} shape in response {j}")
    batch.update(schema_version=1, pre_update=step, post_update=step+1)
    directory = root / "batches"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"batch-{step+1:04d}.pt"
    temp = path.with_suffix(".tmp")
    torch.save(batch, temp)
    temp.replace(path)


def save_replay_state(actor, pending, rollout_id):
    """Name the flat native optimizer shards and keep the post-update scheduler."""
    dist_opt, = [o for o in optimizer_tree(actor.optimizer) if hasattr(o, "shard_fp32_from_float16_groups")]
    group_by_master = {id(p): idx for idx, group in enumerate(dist_opt.optimizer.param_groups) for p in group["params"]}
    groups = [{k: v for k, v in group.items() if k != "params"} for group in dist_opt.optimizer.param_groups]
    group_by_model = {p: group_by_master[id(m)] for originals, masters in
                      zip(dist_opt.model_float16_groups, dist_opt.shard_fp32_from_float16_groups, strict=True)
                      for p, m in zip(originals, masters, strict=True)}
    names = {p: n for n, p in actor.model[0].named_parameters() if p.requires_grad}
    layout = {}
    for param, name in names.items():
        buffer_index, dtype, bucket = dist_opt.model_param_gbuf_map[param]
        span = dist_opt._get_model_param_range_map(param)["gbuf_world_in_bucket"]
        if span.end - span.start != param.numel():
            raise RuntimeError(f"Incomplete single-rank optimizer span for {name}")
        layout[name] = dict(shape=list(param.shape), buffer=int(buffer_index), dtype=str(dtype),
                            bucket=int(bucket), group=group_by_model[param], start=int(span.start), end=int(span.end))
    from . import matrices, observe
    if not observe.cumulative:
        raise RuntimeError("Missing shadow accumulator at checkpoint")
    torch.save(dict(start=matrices.cumulative_start, completed_updates=rollout_id+1,
                    vectors=observe.cumulative), Path(pending) / "shadow-cumulative.pt")
    path = Path(pending) / "shadow-replay.pt"
    torch.save(dict(completed_updates=rollout_id+1, scheduler=actor.opt_param_scheduler.state_dict(),
                    optimizer_layout=layout, optimizer_groups=groups), path)


def check_checkpoint(pending, rollout_id):
    from torch.distributed.checkpoint import FileSystemReader

    keys = FileSystemReader(Path(pending) / f"iter_{rollout_id:07d}").read_metadata().state_dict_metadata
    for suffix in (".param", ".exp_avg", ".exp_avg_sq"):
        if not any(k.startswith("optimizer.") and k.endswith(suffix) for k in keys):
            raise RuntimeError(f"Missing native optimizer field {suffix}")
    if not any(k.startswith("rng_state") for k in keys) or not (Path(pending) / "shadow-replay.pt").is_file():
        raise RuntimeError("Missing checkpoint RNG or replay state")


def check_run(root, config, *, checkpoint_interval=None):
    root = Path(root)
    step_count = config["training"]["updates"]
    eval_interval = config["evaluation"]["interval"]
    evaluation_steps = range(eval_interval, step_count + 1, eval_interval)
    pin_interval = eval_interval if checkpoint_interval is None else checkpoint_interval
    periodic_steps = list(range(pin_interval, step_count + 1, pin_interval)) if pin_interval else []
    shadow = root / "shadow"
    for step in range(1, step_count+1):
        paths = (shadow / "answers" / f"train-{step:04d}.jsonl.gz",
                 shadow / "batches" / f"batch-{step:04d}.pt", shadow / f"update-{step:04d}.npz")
        if any(not path.is_file() or not path.stat().st_size for path in paths):
            raise ValueError(f"Missing matrix or rollout archive for step {step}")
    checkpoints = root / "checkpoints"
    retained = {step: checkpoints / "periodic" / f"step_{step:07d}" for step in periodic_steps}
    for name in ("best", "last"):
        path = checkpoints / name
        step = int((path / "latest_checkpointed_iteration.txt").read_text()) + 1
        if not 1 <= step <= step_count or (name == "last" and step != step_count):
            raise ValueError(f"Invalid {name} checkpoint at completed update {step}")
        if step in retained and not path.samefile(retained[step]):
            raise ValueError(f"Checkpoint {name} and step {step} point to different snapshots")
        retained[step] = path
    for step, path in retained.items():
        if int((path / "latest_checkpointed_iteration.txt").read_text()) != step-1:
            raise ValueError(f"Checkpoint {step} points to the wrong model version")
        check_checkpoint(path, step-1)
    for step in [0, *evaluation_steps]:
        for mode in ("clean", config["rollout"]["precision"]):
            path = shadow / "evaluation" / f"{mode}-{step:04d}.jsonl.gz"
            with gzip.open(path, "rt") as stream:
                if sum(1 for _ in stream) != config["data"]["eval_questions"]:
                    raise ValueError(f"Incomplete evaluation {path}")
    return dict(training_batches=step_count, matrix_updates=step_count, retained_checkpoints=sorted(retained),
                periodic_checkpoints=periodic_steps, paired_evaluations=len(evaluation_steps)+1)
