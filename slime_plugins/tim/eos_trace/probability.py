"""Stable full-vocabulary log probabilities for the canonical EOS token."""

import torch
from torch.nn import functional as F

from . import EOS_ID


@torch.no_grad()
def eos_logprob(logits, eos_id=EOS_ID):
    # Chunk the response rows to bound scratch memory on the colocated actor.
    # Excluding EOS before the reduction preserves tiny non-EOS tail masses.
    result = []
    for block in logits.detach().split(32):
        block = block.float()
        rest = torch.logaddexp(
            block[:, :eos_id].logsumexp(dim=-1), block[:, eos_id + 1 :].logsumexp(dim=-1)
        )
        result.append(-F.softplus(rest - block[:, eos_id]))
    return torch.cat(result)


@torch.no_grad()
def reference_error(logits, logprob, eos_id=EOS_ID):
    """Compare sampled rows with a detached double-precision full-vocab calculation."""
    z = logits[:3].detach().double().clone()
    eos = z[:, eos_id].clone()
    z[:, eos_id] = -torch.inf
    ref = -F.softplus(z.logsumexp(dim=-1) - eos)
    observed = logprob[: len(ref)].double()
    torch.testing.assert_close(observed, ref, rtol=2e-5, atol=1e-37)
    return float((observed - ref).abs().max())
