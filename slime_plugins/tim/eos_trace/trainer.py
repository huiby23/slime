"""Pair rollout-side observations with the exact native training forward."""

import json
import os

import numpy as np
import torch

from . import MODEL_STOP_IDS, logit_cache, paired_stop_probabilities, top1_sc_enabled
from .archive import append_json, atomic_npz, encode_json, root
from .curvature import FIELDS, row_statistics
from .probability import eos_logprob, reference_error
from .rollout import natural_stop

_samples = {}
_curvature = {}
_update = None
_reference_error = None
_stop_rows = None
_top1 = {}


def begin(rollout_id, step_id):
    global _update
    if step_id != 0 or _samples or _curvature or _top1 or _stop_rows is not None:
        raise RuntimeError("EOS trace requires one optimizer step per rollout")
    _update = rollout_id + 1


def apply_stop_sc(args, batch, logits, log_probs, get_responses):
    from .stop_sc import StopMargin, load_batch, proxy
    from . import top1_sc

    global _stop_rows
    top1 = top1_sc_enabled()
    if _stop_rows is None:
        _stop_rows = load_batch(args, _update, top1=top1)
    responses = get_responses(logits, args=args, unconcat_tokens=batch["unconcat_tokens"],
                              total_lengths=batch["total_lengths"], response_lengths=batch["response_lengths"])
    margins, q, stop_margins, training_heads = [], [], [], []
    for sample_id, tokens, (rows, actions) in zip(batch["sample_indices"], batch["unconcat_tokens"], responses, strict=True):
        expected, logq, target = _stop_rows.pop(sample_id)
        if not np.array_equal(expected, tokens.detach().cpu().numpy()) or len(logq) != len(actions):
            raise ValueError(f"Trainer/sampler prefix mismatch for sample {sample_id}")
        if top1:
            if (target < 0).any() or (target >= rows.shape[-1]).any():
                raise ValueError(f"Top-1 target outside the training vocabulary for sample {sample_id}")
            ids = torch.from_numpy(target).to(device=rows.device, dtype=torch.long)
            margins.append(top1_sc.Top1Margin.apply(rows, ids))
            stop_margins.append(StopMargin.apply(rows.detach()))
            training_heads.append(rows.detach().argmax(-1).to(torch.int32).cpu().numpy())
        else:
            margins.append(StopMargin.apply(rows))
        q.append(torch.from_numpy(logq).to(device=rows.device))
    margin = torch.cat(margins)
    logq = torch.cat(q)
    if top1:
        adjusted, logp = top1_sc.proxy(log_probs, margin, logq)
        blocks = np.split(logp.cpu().numpy(), np.cumsum(batch["response_lengths"])[:-1])
        for sample_id, ids, block in zip(batch["sample_indices"], training_heads, blocks, strict=True):
            _top1[sample_id] = (ids, block)
        margin = torch.cat(stop_margins)
    else:
        adjusted = proxy(log_probs, margin, logq.exp())
    if _update == 1 and not torch.equal(adjusted.detach(), log_probs.detach()):
        raise ValueError("Stop SC changed the first batch's native PPO input values")
    return adjusted, -torch.nn.functional.softplus(-margin.detach())


def observe(args, batch, logits, log_probs, masks, get_responses, *, stop_logp=None):
    global _reference_error
    if not log_probs.requires_grad:
        raise RuntimeError("EOS trace requires the actual differentiable policy loss")
    lengths = batch["response_lengths"]
    sample_ids = batch["sample_indices"]
    paired_stops = paired_stop_probabilities()
    if paired_stops != (stop_logp is not None):
        raise ValueError("Stop probabilities must come from the same correction forward")
    per_response_stop = stop_logp.split(lengths) if paired_stops else [None] * len(lengths)
    responses = get_responses(
        logits.detach(), args=args, unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"], response_lengths=lengths,
    )
    for sample_id, tokens, length, (z, response), advantage, mask, denominator, p_stop in zip(
        sample_ids, batch["unconcat_tokens"], lengths, responses,
        batch["advantages"], masks, batch["rollout_mask_sums"], per_response_stop, strict=True,
    ):
        if sample_id in _samples or len(response) != length or len(z) != length:
            raise ValueError("Unexpected trainer response alignment")
        p = eos_logprob(z)
        if _reference_error is None:
            _reference_error = reference_error(z, p)
            append_json(root(args) / "trainer-reference.jsonl", dict(update=_update, max_abs_error=_reference_error))
        values = [p, advantage.detach().float()]
        if paired_stops:
            values.append(p_stop)
        elif os.environ.get("TIM_PHASE55"):
            values.append(eos_logprob(z, MODEL_STOP_IDS[1]))
        values = torch.stack(values).cpu().numpy()
        _samples[sample_id] = (tokens.detach().cpu().numpy(), mask.detach().cpu().numpy(),
                               int(denominator), values)
        if logit_cache.enabled():
            cached = logit_cache.read(sample_id, len(tokens) - length, response.detach().cpu().numpy())
            stats = []
            for start in range(0, length, 16):
                center = z[start : start + 16].double()
                raw = np.array(cached["logits"][start : start + 16], copy=True)
                observed = torch.from_numpy(raw).to(device=center.device, dtype=torch.float64)
                stats.append(row_statistics(center, observed - center).cpu().numpy())
            values = np.concatenate(stats, axis=1).astype("<f4")
            if values.shape != (len(FIELDS), length) or not np.isfinite(values).all():
                raise ValueError(f"Invalid curvature statistics for sample {sample_id}")
            _curvature[sample_id] = values

    def record_native_gradient(gradient):
        # A tensor hook sees the native scored, masked and reduced backward.
        # Returning None leaves the gradient sent to the model unchanged.
        coefficient = -gradient.detach().float().cpu().numpy()
        offset = 0
        for sample_id, length in zip(sample_ids, lengths, strict=True):
            row = _samples[sample_id]
            if len(row) != 4:
                raise RuntimeError("Native policy gradient reported twice")
            _samples[sample_id] = (*row, coefficient[offset : offset + length])
            offset += length
        if len(coefficient) != offset:
            raise ValueError("Unexpected native policy gradient length")

    log_probs.register_hook(record_native_gradient)


def finish(args, step_global_batch_size):
    global _stop_rows
    output = root(args)
    pending = output / f"sampler-{_update:04d}.npz"
    with np.load(pending, allow_pickle=False) as raw:
        data = dict(raw)
    metadata = json.loads(data["metadata"].tobytes())
    rows = metadata["samples"]
    sizes = [row["response_length"] for row in rows]
    stopped = paired_stop_probabilities()
    top1 = top1_sc_enabled()
    if stopped:
        if _stop_rows != {}:
            raise ValueError("SC must consume every sampler response exactly once")
        _stop_rows = None
    data["response_offsets"] = np.asarray([0, *np.cumsum(sizes)], dtype="<i4")
    if os.environ["TIM_EOS_TRACE_MODE"] != "pilot-control":
        if len(_samples) != len(rows) or len(rows) != step_global_batch_size:
            raise ValueError("Trainer and sampler disagree on the number of samples")
        masks, values = [], []
        for i, row in enumerate(rows):
            tokens, mask, denominator, observed, coefficient = _samples[row["sample_id"]]
            start, end = data["token_offsets"][i : i + 2]
            if (not np.array_equal(tokens, data["token_ids"][start:end])
                    or mask.shape != (sizes[i],) or observed.shape != (3 if stopped or os.environ.get("TIM_PHASE55") else 2, sizes[i])
                    or coefficient.shape != (sizes[i],) or not np.isfinite(coefficient).all()
                    or not np.isfinite(observed).all() or (observed[0] > 0).any()):
                raise ValueError("Trainer and sampler do not match on valid decision positions")
            masks.append(mask.astype(np.uint8))
            values.append(np.vstack((observed, coefficient)))
            row["reducer_denominator"] = denominator
            row["native_loss_mask_sum"] = int(mask.sum())
        data["loss_mask"] = np.concatenate(masks)
        keys = ["eos_logp_p", "advantage"]
        if stopped:
            keys.append("stop_logp_p")
        elif os.environ.get("TIM_PHASE55"):
            keys.append("backup_logp_p")
        keys.append("native_logprob_ascent")
        data.update(zip(keys, np.concatenate(values, axis=1), strict=True))
        if os.environ.get("TIM_PHASE55"):
            data["stop_logp_p"] = np.minimum(np.logaddexp(data["eos_logp_p"], data["backup_logp_p"]), 0.)
            metadata.update(phase55=os.environ["TIM_PHASE55"], completed_updates=_update - 1)
        if len(data["eos_logp_q"]) != data["response_offsets"][-1]:
            raise ValueError("Missing sampler decision positions")
        if logit_cache.enabled():
            values = np.concatenate([_curvature[row["sample_id"]] for row in rows], axis=1)
            data.update(zip(FIELDS, values, strict=True))
            metadata["curvature"] = dict(center="trainer_logits", direction="deployed_minus_trainer",
                                         negative_point="synthetic_logit_reflection")
    metadata["step_global_batch_size"] = step_global_batch_size
    if stopped:
        from .stop_metrics import annotate

        if top1:
            ids, logp = zip(*(_top1[row["sample_id"]] for row in rows), strict=True)
            data.update(train_top1_token_ids=np.concatenate(ids), top1_logp_p=np.concatenate(logp))
            _top1.clear()
        summary = annotate(args, data, metadata)
        metadata["top1_sc" if top1 else "stop_sc"] = dict(strength=1., pg_proxy_forward_unchanged=True)
    data["metadata"] = encode_json(metadata)
    atomic_npz(output / f"step-{_update:04d}.npz", **data)
    pending.unlink()
    if stopped:
        append_json(output / ("top1-sc-steps.jsonl" if top1 else "stop-sc-steps.jsonl"), summary)
    if logit_cache.enabled():
        for row in rows:
            logit_cache.sample_path(row["sample_id"]).unlink()
        _curvature.clear()
    _samples.clear()
    count = len(rows)
    append_json(output / "training.jsonl", dict(
        update=_update, samples=count, positions=sum(sizes),
        mean_length=sum(sizes) / count, reward=sum(row["reward"] for row in rows) / count,
        truncated=sum(row["finish"]["type"] == "length" for row in rows),
        natural_stop=sum(natural_stop(row["finish"]) for row in rows),
        correct_natural_stop=sum(row["reward"] == 1 and natural_stop(row["finish"]) for row in rows),
    ))
