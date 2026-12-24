"""Chunked FP32 inner products. All stored vectors are ascent directions or parameter deltas."""
import math

import torch

from .common import ARMS

BLOCK = 4 * 1024 * 1024
LAYERS = ("gradient", "adamw", "bf16")


def spans(n):
    for i in range(0, n, BLOCK):
        yield slice(i, min(i + BLOCK, n))


def measurements(length, vec):
    return torch.stack((torch.dot(length, vec), torch.dot(vec, vec))).double()


def gradients(p, grads, name, span):
    raw = p.main_grad.detach().flatten()[span]
    yield "raw", raw
    for arm in ARMS[1:]:
        yield arm, raw + grads[arm][name][span].to(raw.device)


def delta_stats(length, current, start):
    u = current - start
    b = current.bfloat16().float() - start.bfloat16().float()
    return torch.cat((measurements(length, u), measurements(length, b), b.count_nonzero().double().view(1)))


@torch.no_grad()
def prepare(stats, grads, rows, clip, fused, hypothetical_step, tx=None):
    """Compute shadows before the native step. Only native start + length survive the step."""
    device = rows[0][2].device
    length_sq = torch.zeros((), dtype=torch.double, device=device)
    sums = {arm: torch.zeros(7, dtype=torch.double, device=device) for arm in ARMS}
    for name, p, master, _ in rows:
        if p.main_grad.dtype != torch.float32 or master.numel() != p.numel():
            raise ValueError("Expected full, single-rank, FP32 accumulated gradients")
        for span in spans(master.numel()):
            length = -grads["length"][name][span].to(device)
            length_sq += torch.dot(length, length).double()
            for arm, loss_grad in gradients(p, grads, name, span):
                sums[arm][:2] += measurements(length, -loss_grad)
    norms = {arm: math.sqrt(float(sums[arm][1])) for arm in ARMS}
    stats["length_grad_norm"] = math.sqrt(float(length_sq))
    if not all(math.isfinite(x) for x in (*norms.values(), stats["length_grad_norm"])):
        raise FloatingPointError("Nonfinite diagnostic gradient")
    scales = {arm: min(1., clip / (n + 1.e-6)) if clip > 0 else 1. for arm, n in norms.items()}
    current = tx.current if tx else "raw"
    if tx and tx.write != current:
        if not math.isclose(scales[tx.write], tx.scale, rel_tol=5e-4):
            raise ValueError("Write norm inconsistent with global gradient")
        scales[tx.write] = tx.scale
    live = []
    for name, p, master, group in rows:
        start = master.detach().flatten()
        for span in spans(start.numel()):
            length = -grads["length"][name][span].to(device)
            for arm, loss_grad in gradients(p, grads, name, span):
                if arm == current:
                    continue
                # The shared helper clones parameters, optimizer state, group and step counter.
                params = {"collect":tx.collect} if tx and arm == tx.write else {}
                new = hypothetical_step(fused, group, master, loss_grad * scales[arm], span, **params)
                sums[arm][2:] += delta_stats(length, new, start[span])
        live.append((master, start.to("cpu", copy=True), grads["length"].pop(name)))
        for arm in ARMS[1:]:
            del grads[arm][name]
    if any(grads.values()):
        raise ValueError("Unmatched diagnostic parameters")
    return dict(stats=stats, live=live, scales=scales, sums=sums, current=current)


@torch.no_grad()
def finish(observation):
    """Use the actual committed displacement for the selected arm, including its true clip, decay and rounding."""
    stats, sums = observation["stats"], observation["sums"]
    size = 0
    for master, start, loss_length in observation["live"]:
        size += master.numel()
        for span in spans(master.numel()):
            length = -loss_length[span].to(master.device)
            sums[observation["current"]][2:] += delta_stats(length, master.detach().flatten()[span], start[span].to(master.device))
    observation["live"].clear()
    stats["arms"] = {}
    for arm in ARMS:
        values = sums[arm].tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f"Invalid projections: {arm}")
        row = dict(clip=observation["scales"][arm], bf16_changed_fraction=values[-1]/size)
        for i, layer in enumerate(LAYERS):
            dot, squared = values[2*i:2*i+2]
            norm = math.sqrt(squared)
            denom = stats["length_grad_norm"] * norm
            row[layer] = dict(projection=dot, norm=norm, cosine=dot / denom if denom else None)
        stats["arms"][arm] = row
    stats["contrasts"] = {}
    for layer in LAYERS:
        proj = {arm: stats["arms"][arm][layer]["projection"] for arm in ARMS}
        diff = {arm: proj["raw"] - proj[arm] for arm in ARMS[1:]}
        # Only at the gradient layer is this a pure box + EOS residual.
        stats["contrasts"][layer] = dict(raw_minus=diff, residual=diff["sc"] - diff["pre_sc"] - diff["post_sc"])
    return stats
