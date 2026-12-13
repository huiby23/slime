"""Score centering for the deployed top-1 token at each response position."""

import math

import torch
from torch.nn import functional as F

from .stop_sc import BLOCK_ROWS, apply_correction


def _margin_parts(logits, token_ids):
    selected, remaining = [], []
    for rows, ids in zip(logits.split(BLOCK_ROWS), token_ids.split(BLOCK_ROWS), strict=True):
        block = rows.to(dtype=torch.float32, copy=True)
        index = ids[:, None]
        selected.append(block.gather(-1, index).squeeze(-1))
        block.scatter_(-1, index, -torch.inf)
        remaining.append(block.logsumexp(-1))
    return torch.cat(selected), torch.cat(remaining)


class Top1Margin(torch.autograd.Function):
    """Compute each selected-token margin using a bounded FP32 workspace."""

    @staticmethod
    def forward(ctx, logits, token_ids):
        selected, remaining = _margin_parts(logits, token_ids)
        ctx.save_for_backward(logits, token_ids, remaining)
        return selected - remaining

    @staticmethod
    def backward(ctx, incoming):
        logits, token_ids, remaining = ctx.saved_tensors
        gradient = torch.empty_like(logits)
        for start in range(0, len(logits), BLOCK_ROWS):
            section = slice(start, start + BLOCK_ROWS)
            rows = logits[section].to(dtype=torch.float32, copy=True)
            ids = token_ids[section, None]
            scale = incoming[section, None]
            rows.scatter_(-1, ids, -torch.inf)
            rows.sub_(remaining[section, None]).exp_().mul_(-scale)
            rows.scatter_(-1, ids, scale)
            gradient[section] = rows
        return gradient, None


@torch.no_grad()
def deployed_top1(logits):
    token_ids = logits.argmax(-1)  # PyTorch returns the first index for ties.
    selected, remaining = _margin_parts(logits, token_ids)
    return token_ids, -F.softplus(remaining - selected)


def proxy(native_logprob, margin, rollout_logp):
    train_logp = -F.softplus(-margin.detach())
    rollout_logp = rollout_logp.detach()
    near_one = (train_logp > -math.log(2.0)) & (rollout_logp > -math.log(2.0))
    delta = torch.where(near_one, train_logp.expm1() - rollout_logp.expm1(),
                        train_logp.exp() - rollout_logp.exp())
    return apply_correction(native_logprob, margin, delta), train_logp
