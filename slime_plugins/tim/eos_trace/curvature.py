"""Full-vocabulary, row-wise EOS statistics along one fixed logit direction."""

import torch
from torch.nn import functional as F

from . import EOS_ID


FIELDS = (
    "curvature_p_e", "curvature_d_e", "curvature_mu", "curvature_v",
    "curvature_s_e", "curvature_predicted", "curvature_exact",
)


def _eos_logprob(logits, eos_id):
    tail = torch.logaddexp(logits[:, :eos_id].logsumexp(-1), logits[:, eos_id + 1:].logsumexp(-1))
    return -F.softplus(tail - logits[:, eos_id])


def _probability_difference(left, right):
    # Keep small differences when both EOS probabilities round to one.
    magnitude = torch.maximum(left, right).exp() * (-torch.expm1(-(left - right).abs()))
    return torch.where(left >= right, magnitude, -magnitude)


@torch.no_grad()
def row_statistics(center, direction, eos_id=EOS_ID):
    """Return FIELDS for softmax(center) and the exact points center ± direction."""
    if center.ndim != 2 or center.shape != direction.shape or not 0 <= eos_id < center.shape[1]:
        raise ValueError("Expected aligned full-vocabulary logit rows and a valid EOS coordinate")
    center, direction = center.double(), direction.double()
    probabilities = center.softmax(-1)
    d_e = direction[:, eos_id]
    relative = direction - d_e[:, None]
    mean_relative = (probabilities * relative).sum(-1)
    mu = d_e + mean_relative
    v = (probabilities * (relative - mean_relative[:, None]).square()).sum(-1)
    s_e = mean_relative.square()
    log_p_e = _eos_logprob(center, eos_id)
    p_e = log_p_e.exp()
    predicted = 0.5 * p_e * (s_e - v)
    exact = 0.5 * (
        _probability_difference(_eos_logprob(center + direction, eos_id), log_p_e)
        + _probability_difference(_eos_logprob(center - direction, eos_id), log_p_e)
    )
    return torch.stack((p_e, d_e, mu, v, s_e, predicted, exact))
