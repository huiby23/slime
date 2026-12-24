"""Single-rank Phase 5 replay on the pre-update actor. Never step the live optimizer here."""
import math
import os

import torch

from .common import ARMS, BATCH, REPEATS, ROOT, coefficients, digest, read, regions, vocabulary, write
from .directions import finish, prepare

# One synchronous actor per process. Only detached measurements survive until its real update.
_pending = None


def probe_batch(rows, device, vocab):
    if len(rows) != BATCH or len({r["seed"] for r in rows}) != BATCH:
        raise ValueError("Expected independent 16 x 8 clean samples")
    data = {k: [] for k in ("tokens", "response_lengths", "total_lengths", "loss_masks",
                            "rollout_mask_sums", "advantages", "rollout_log_probs")}
    seen = set()
    for i in range(0, BATCH, REPEATS):
        group = rows[i:i + REPEATS]
        key = group[0]["question"]
        if key in seen or any(r["question"] != key or digest(r["prompt"]) != key for r in group):
            raise ValueError("Mismatched probe question group")
        seen.add(key)
        for r, a in zip(group, coefficients([r["pre"] for r in group]), strict=True):
            n = r["score_end"]
            parts = regions(r["ids"], vocab)
            if any(r[k] != v for k, v in parts.items()) or not 0 < n <= len(r["ids"]):
                raise ValueError("Invalid prefix boundary")
            ids = r["prompt"] + r["ids"][:n]
            data["tokens"].append(torch.tensor(ids, dtype=torch.long, device=device))
            data["response_lengths"].append(n)
            data["total_lengths"].append(len(ids))
            data["loss_masks"].append(torch.ones(n, dtype=torch.int, device=device))
            data["rollout_mask_sums"].append(torch.tensor(n, device=device, dtype=torch.float32))
            data["advantages"].append(torch.full((n,), a, device=device, dtype=torch.float32))
            data["rollout_log_probs"].append(torch.tensor(r["logp"][:n], device=device, dtype=torch.float32))
    return data


def train_records(data, vocab):
    records = []
    for i, size in enumerate(data["response_lengths"]):
        n = int(size)
        if any(tuple(data[k][i].shape) != (n, 128) for k in ("rollout_topk_token_ids", "rollout_topk_log_probs")):
            raise ValueError("Missing Top-128 metadata")
        tokens = data["tokens"][i].tolist()
        ids = tokens[-n:]
        parts = regions(ids, vocab)
        cap = bool(data["truncated"][i])
        if cap == bool(parts["eos"]) and n != 1024:
            raise ValueError("Unexpected response termination")
        records.append(dict(sample=int(data["sample_indices"][i]), question=digest(tokens[:-n]),
                            ids=ids, reward=float(data["raw_reward"][int(data["partition"][i])]),
                            advantage=float(data["advantages"][i][0]), capped=cap, **parts))
    if len({r["sample"] for r in records}) != BATCH:
        raise ValueError("Missing or duplicated native answers")
    return records


def sc_loss(args, batch, logits, reducer):
    from slime.backends.megatron_utils.loss import get_score_centering_terms

    terms = get_score_centering_terms(args, batch, logits)
    c = terms["sc_correction"]
    arm = args._length_arm
    if arm == "sc":
        sums = [terms[k].detach().sum() for k in ("sc_sampler_head_mass", "sc_train_head_mass")]
        args._length_metrics.append(torch.stack([*sums, c.new_tensor(c.numel())]))
    else:
        ids = batch["unconcat_tokens"][0][-c.numel():].tolist()
        r = regions(ids, vocabulary(args.hf_checkpoint))
        mask = torch.zeros_like(c)
        if arm == "pre_sc":
            mask[:r["pre"]] = 1
        elif arm == "post_sc":
            start = r["pre"] + r["box"]
            mask[start:start + r["post"]] = 1
        else:
            raise ValueError(arm)
        c = c * mask
    # Unchanged native per-answer reducer. Do not renormalize by the selected positions.
    return reducer(torch.cat(batch["advantages"]).detach() * c), {}


def length_loss(args, batch, logits, reducer):
    from slime.backends.megatron_utils.loss import get_log_probs_and_entropy

    _, result = get_log_probs_and_entropy(
        logits, args=args, unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"], response_lengths=batch["response_lengths"],
    )
    lp, = result["log_probs"]
    gap = (lp.detach() - batch["rollout_log_probs"][0]).abs()
    args._length_metrics.append(torch.stack((gap.sum(), gap.new_tensor(gap.numel()))))
    # Megatron supplies 1/128 once. Sum the score up to closure/EOS, without dividing by n.
    return -(lp * batch["advantages"][0]).sum(), {}


def replay(args, model, optimizer, iterators, step, forward_backward):
    from slime.backends.megatron_utils.data import DataIterator

    global _pending
    if (_pending is not None or len(model) != 1 or len(iterators) != 1 or torch.distributed.get_world_size() != 1
            or args.global_batch_size != BATCH or args.micro_batch_size != 1 or args.use_score_centering
            or args.use_tis or args.use_rs or args.calculate_per_token_loss or args.loss_type != "policy_loss"
            or args.hidden_dropout or args.attention_dropout or args.use_rollout_logprobs):
        raise RuntimeError("Length replay requires the synchronous, uncorrected 16x8 PPO protocol")
    it = iterators[0]
    indices = it.micro_batch_indices
    if it.offset or len(indices) != BATCH or sorted(map(list, indices)) != [[i] for i in range(BATCH)]:
        raise RuntimeError("Expected one native update with 128 single-response microbatches")
    mode = os.environ["TIM_LENGTH_OBSERVATION"]
    probe = read(ROOT / f"probe-{step+1:04d}.json.gz")
    if probe["step"] != step + 1 or probe["mode"] != mode:
        raise ValueError("Inconsistent probe metadata")
    rows = probe["rows"]
    vocab = vocabulary(args.hf_checkpoint)
    train = train_records(it.rollout_data, vocab)
    device = it.rollout_data["tokens"][0].device
    extra = probe_batch(rows, device, vocab)
    stats = dict(step=step + 1, mode=mode, probe_pre=sum(r["pre"] for r in rows) / BATCH,
                 train_pre=sum(r["pre"] for r in train) / BATCH,
                 train_through=sum(r["pre"] + r["box"] for r in train) / BATCH,
                 train_reward=sum(r["reward"] for r in train) / BATCH,
                 train_cap=sum(r["capped"] for r in train) / BATCH,
                 train_no_box_cap=sum(r["capped"] and not r["box"] for r in train) / BATCH,
                 train_correct_stop=sum(r["reward"] > 0 and r["eos"] for r in train) / BATCH,
                 probe_no_box=sum(not r["box"] for r in rows) / BATCH,
                 train_post=sum(r["post"] for r in train) / BATCH,
                 coverage={k: sum(r[k] for r in train) for k in ("pre", "box", "post", "eos")})
    write(ROOT / f"train-{step+1:04d}.json.gz", dict(step=step+1, mode=mode, rows=train))
    saved = args.loss_type, args.custom_loss_function_path
    grads = {}
    try:
        args.loss_type = "custom_loss"
        for arm in ("length", *ARMS[1:]):
            args._length_arm, args._length_metrics = arm, []
            args.custom_loss_function_path = __name__ + (".length_loss" if arm == "length" else ".sc_loss")
            data = extra if arm == "length" else it.rollout_data
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                forward_backward([DataIterator(data, indices)], BATCH)
            grads[arm] = {name: p.main_grad.detach().flatten().to("cpu", copy=True)
                          for name, p in model[0].named_parameters() if p.requires_grad}
            if arm in ("length", "sc"):
                sums = torch.stack(args._length_metrics).double().sum(0).tolist()
                if arm == "length":
                    stats["probe_logp_mae"] = sums[0] / sums[1]
                else:
                    stats.update(sampler_head_mass=sums[0] / sums[2], train_head_mass=sums[1] / sums[2])
            model[0].zero_grad_buffer()
            optimizer.zero_grad()
    finally:
        args.loss_type, args.custom_loss_function_path = saved
        for key in ("_length_arm", "_length_metrics"):
            vars(args).pop(key, None)
        model[0].zero_grad_buffer()
        optimizer.zero_grad()
    if it.offset:
        raise RuntimeError("Diagnostic replay advanced native data")
    _pending = (stats, grads)


@torch.no_grad()
def before_update(args, model, optimizer):
    global _pending
    from slime_plugins.tim.shadow.observe import named_masters, hypothetical_step

    stats, grads = _pending
    _pending = None
    rows, fused = named_masters(model, optimizer)
    code = os.getenv("TIM_PHASE51_ARM")
    diagnostic = os.getenv("TIM_PHASE51") == "1" and code in (None, "XA")
    sc = grads["sc"].copy() if code or diagnostic else None
    tx = None
    if code:
        from ..history.online import begin
        tx = begin(args, rows, fused, sc, stats["step"])
    observation = prepare(stats, grads, rows, args.clip_grad, fused, hypothetical_step, tx=tx)
    if diagnostic:
        from ..history.stream import before
        observation["history"] = before(args, rows, sc, observation["scales"], stats["step"])
    if tx:
        tx.select(sc)
        observation["online"] = tx
    return observation


@torch.no_grad()
def after_update(args, observation, step, success, grad_norm):
    if not success or observation["stats"]["step"] != step + 1:
        raise RuntimeError("Unexpected native optimizer step")
    if "online" in observation:
        from ..history.online import finish as finish_online
        observation["stats"]["online"] = finish_online(args, observation.pop("online"))
    stats = finish(observation)
    if not math.isclose(float(grad_norm), stats["arms"][observation["current"]]["gradient"]["norm"], rel_tol=5e-4, abs_tol=1e-6):
        raise ValueError("Selected preclip gradient disagrees with optimizer grad norm")
    if "history" in observation:
        from ..history.stream import after
        stats["history"] = after(args, *observation.pop("history"))
    stats["optimizer_grad_norm"] = float(grad_norm)
    write(ROOT / f"step-{step+1:04d}.json", stats)
