"""Binary stopping-score correction on the native untruncated PPO path."""

import json

import numpy as np
import torch

from . import MODEL_STOP_IDS
from .archive import root

ALT, EOS = sorted(MODEL_STOP_IDS)
CONTINUE = (slice(None, ALT), slice(ALT + 1, EOS), slice(EOS + 1, None))
BLOCK_ROWS = 32


class StopMargin(torch.autograd.Function):
    """Use group log partitions and bound the full-vocabulary workspace."""

    @staticmethod
    def forward(ctx, logits):
        stop_parts, continue_parts = [], []
        for rows in logits.split(BLOCK_ROWS):
            rows = rows.float()
            stop_parts.append(torch.logaddexp(rows[:, ALT], rows[:, EOS]))
            left, middle, right = (rows[:, part].logsumexp(-1) for part in CONTINUE)
            continue_parts.append(torch.logaddexp(torch.logaddexp(left, middle), right))
        stop_lse, continue_lse = torch.cat(stop_parts), torch.cat(continue_parts)
        ctx.save_for_backward(logits, stop_lse, continue_lse)
        return stop_lse - continue_lse

    @staticmethod
    def backward(ctx, incoming):
        logits, stop_lse, continue_lse = ctx.saved_tensors
        gradient = torch.empty_like(logits)
        for start in range(0, len(logits), BLOCK_ROWS):
            section = slice(start, start + BLOCK_ROWS)
            raw = logits[section].float()
            d = incoming[section]
            for part in CONTINUE:
                gradient[section, part] = -d[:, None] * (raw[:, part] - continue_lse[section, None]).exp()
            for token in MODEL_STOP_IDS:
                gradient[section, token] = d * (raw[:, token] - stop_lse[section]).exp()
        return gradient


def proxy(native_logprob, margin, q_stop):
    """Give the original PPO scalar its native value and the corrected score."""
    delta = margin.detach().sigmoid() - q_stop.detach()
    return apply_correction(native_logprob, margin, delta)


def apply_correction(native_logprob, margin, delta):
    return native_logprob + (delta * (margin - margin.detach())).to(native_logprob.dtype)


def load_batch(args, update, *, top1=False):
    path = root(args) / f"sampler-{update:04d}.npz"
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].tobytes())
        if meta["update"] != update:
            raise ValueError("Sampler update does not match the trainer update")
        tokens = data["token_ids"]
        offsets = data["token_offsets"]
        q = data["top1_logp_q" if top1 else "stop_logp_q"]
        target = data["top1_token_ids"] if top1 else None
        if target is not None and (target.shape != q.shape or target.dtype != np.dtype("<i4")):
            raise ValueError("Invalid rollout top-1 token IDs")
        rows, offset = {}, 0
        for i, sample in enumerate(meta["samples"]):
            length = sample["response_length"]
            version = sample["weight_versions"]
            if sample["sample_id"] in rows or version != [str(update)] or length <= 0:
                raise ValueError(f"Incorrect sample identity or deployment weight version at update {update}")
            position = slice(offset, offset + length)
            rows[sample["sample_id"]] = (tokens[offsets[i]:offsets[i + 1]], q[position],
                                          target[position] if target is not None else None)
            offset += length
        if offset != len(q) or not np.isfinite(q).all() or (q > 0).any():
            raise ValueError("Invalid deployed SC probabilities")
    return rows
