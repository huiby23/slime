"""Phase 5.1. Detached host-side AdamW statistics, one complete single-rank actor."""

import math
import time
from pathlib import Path

import torch

from ..length.common import read, write

ROOT = Path("/output/history")
TARGETS = (50, 100)
BLOCK = 262144
MOMENTS = "mr mc vr vc same newer_m newer_v early_m early_v late_v".split()
MAIN = "m B I xt xe diag newM newV parallel scalarB scalarI".split()
SPLIT = "mE mL BE BL IEL ILE".split()
_live = None


def exposure(t, horizon, beta):
    return sum((1 - beta) * beta ** (k - t) / (1 - beta**k) for k in range(t + 1, horizon + 1))


def factors(s, r, t, a, b, eps):
    # Read t-1 state with an identical native contribution at t in every arm.
    z, y = 1 - a**t, 1 - b**t
    M = (a * s["mr"] + (1 - a) * r) / z
    D = (a / z) * (s["mr"] - s["mc"])
    current = (1 - b) * r.square()
    v = ((b * s["vr"] + current) / y).sqrt()
    u = ((b * s["vc"] + current) / y).sqrt()
    p, q = (v + eps).reciprocal(), (u + eps).reciprocal()
    return M, D, current, v, u, p, p - q


class Stream:
    def __init__(self, layout, targets=TARGETS, block=BLOCK):
        # Keys and order checked each step. No live optimizer/model references survive.
        self.layout, self.targets, self.block = layout, targets, block
        self.t = 0
        self.n = sum(n for name, n, *_ in layout)
        self.fields = MAIN + SPLIT + [f"repeat{k}" for k in targets]
        self.data = {
            k: torch.zeros(self.n, device="cpu", dtype=torch.float64 if k in MOMENTS else torch.float32)
            for k in MOMENTS + self.fields + ["expected"]
        }

    def pieces(self, inputs):
        offset = 0
        for (name, n, lr, wd, a, b, eps), (raw, correction, master) in zip(self.layout, inputs, strict=True):
            for start in range(0, n, self.block):
                stop = min(n, start + self.block)
                sl = slice(offset + start, offset + stop)
                s = {k: v[sl] for k, v in self.data.items()}
                yield s, raw[start:stop], correction[start:stop], master[start:stop], lr, wd, a, b, eps
            offset += n

    def advance(self, inputs, scales):
        self.t += 1
        t = self.t
        if t > self.targets[-1]:
            raise RuntimeError("History horizon exceeded")
        # Global least squares, never normalize per layer or per block.
        stats = torch.zeros(7, dtype=torch.double, device="cpu")
        for s, raw, corr, _, lr, wd, a, b, eps in self.pieces(inputs):
            r = (-scales["raw"] * raw).double()
            M, D, _, _, _, p, gap = factors(s, r, t, a, b, eps)
            stats += torch.stack([M @ M, M @ D, D @ D, p @ p, p @ gap, gap @ gap, corr.double().square().sum()])
        mm, md, dd, pp, pg, gg, cc = stats.tolist()
        alpha, gamma = md / mm if mm else 0.0, pg / pp if pp else 0.0
        checks = torch.zeros(4, dtype=torch.double, device="cpu")
        mass = {k: exposure(t, k, self.layout[0][4]) for k in self.targets if k >= t}
        for s, raw, corr, master, lr, wd, a, b, eps in self.pieces(inputs):
            r = (-scales["raw"] * raw).double()
            c = (-scales["sc"] * (raw + corr)).double()
            M, D, current, v, u, p, gap = factors(s, r, t, a, b, eps)
            z, y = 1 - a**t, 1 - b**t
            C = torch.where(v + u > 0, -p / ((v + u) * (u + eps)), 0.0)
            dm, dv = a * (s["mr"] - s["mc"]), b * (s["vr"] - s["vc"])
            coeff = (a * b / (z * y)) * C
            checks += torch.stack(
                [
                    (gap - C * dv / y).square().sum(),
                    gap.square().sum(),
                    (D * gap - coeff * (s["same"] + s["newer_m"] + s["newer_v"])).square().sum(),
                    (D * gap).square().sum(),
                ]
            )
            decay = 1 - lr * wd

            def add(key, value):
                s[key].copy_(s[key].double() * decay + lr * value)

            s["expected"].copy_(master.double() * decay + lr * M * p)
            add("m", D * p)
            add("B", M * gap)
            add("I", D * gap)
            # Contrast the online arms against their frozen-gradient counterparts on XA.
            c2 = (1 - b) * c.square()
            for label, mkey, vkey in (("xt", "mr", "vr"), ("xe", "mc", "vc")):
                mc = (a * s[mkey] + (1 - a) * c) / z
                vc = (b * s[vkey] + c2) / y
                add(label, M * p - mc / (vc.sqrt() + eps))
            add("parallel", alpha * M * gap)
            add("scalarB", gamma * M * p)
            add("scalarI", gamma * D * p)
            for field, moment in zip(("diag", "newM", "newV"), ("same", "newer_m", "newer_v")):
                add(field, coeff * s[moment])
            d, e = r - c, r.square() - c.square()
            for k, weight in mass.items():
                add(f"repeat{k}", weight * p * d)
            # Non-overlapping writes, with independent positive squared EMAs.
            early = t <= self.targets[-1] // 2
            de = a * s["early_m"] / z
            dl = D - de
            ge, gl = (
                p - ((((b * s[key] + current) / y).sqrt() + eps).reciprocal()) for key in ("early_v", "late_v")
            )
            add("mE", de * p)
            add("mL", dl * p)
            add("BE", M * ge)
            add("BL", M * gl)
            add("IEL", de * gl)
            add("ILE", dl * ge)

            # Only now write batch t. Cross terms use the discounted old EMAs.
            s["same"].mul_(a * b).addcmul_(d, e, value=(1 - a) * (1 - b))
            s["newer_m"].mul_(a * b).addcmul_(d, dv, value=1 - a)
            s["newer_v"].mul_(a * b).addcmul_(dm, e, value=1 - b)
            s["early_m"].mul_(a).add_(d, alpha=1 - a if early else 0.0)
            for key, x in (("mr", r), ("mc", c)):
                s[key].mul_(a).add_(x, alpha=1 - a)
            for key, x in (("vr", r), ("vc", c), ("early_v", c if early else r), ("late_v", r if early else c)):
                s[key].mul_(b).addcmul_(x, x, value=1 - b)
        ge2, g2, ie2, i2 = checks.tolist()
        if not torch.isfinite(stats).all() or not torch.isfinite(checks).all():
            raise FloatingPointError("Nonfinite history diagnostics")
        return dict(
            step=t,
            mm=mm,
            md=md,
            dd=dd,
            alpha=alpha,
            gamma=gamma,
            gap_sq=gg,
            correction_norm=math.sqrt(cc),
            clip_raw=scales["raw"],
            clip_sc=scales["sc"],
            rational_error=math.sqrt(ge2),
            gap_norm=math.sqrt(g2),
            split_error=math.sqrt(ie2),
            interaction_norm=math.sqrt(i2),
        )


def save_endpoint(args, rows, state, t):
    from slime.backends.megatron_utils.megatron_to_hf.qwen2 import convert_qwen2_to_hf

    folder = ROOT / f"t{t:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for _, p, _, _ in rows) if state is None else state.n
    sizes = {}
    fields = ["native"]
    if state is not None and t:
        fields += MAIN + [f"repeat{t}"]
    if state is not None and t == TARGETS[-1]:
        fields += SPLIT
    for field in fields:
        offset, out = 0, {}
        for name, p, master, _ in rows:
            n = p.numel()
            v = master.detach().cpu() if field == "native" else state.data[field][offset : offset + n]
            offset += n
            for key, x in convert_qwen2_to_hf(args, name, v.view(p.shape)):
                if key in out:
                    raise ValueError(key)
                # Avoid serializing the storage of the entire flat vector per tensor.
                out[key] = x.clone(memory_format=torch.contiguous_format)
        if sum(x.numel() for x in out.values()) != n_params or "lm_head.weight" in out:
            raise ValueError("Expected a tied Qwen3 head with complete parameter coverage")
        tmp = folder / (field + ".tmp")
        torch.save(out, tmp)
        path = folder / (field + ".pt")
        tmp.replace(path)
        sizes[path.name] = path.stat().st_size
    write(folder / "complete.json", dict(step=t, parameters=n_params, files=sizes))


def before(args, rows, sc, scales, step):
    global _live
    started = time.monotonic()
    layout = [
        (name, p.numel(), float(g["lr"]), float(g["weight_decay"]), *map(float, g["betas"]), float(g["eps"]))
        for name, p, _, g in rows
    ]
    if step == 1:
        if _live is not None or any(
            (a, b, eps) != (0.9, 0.98, 1e-8) or not math.isclose(lr, 3e-6, rel_tol=1e-6)
            for _, _, lr, wd, a, b, eps in layout
        ):
            raise ValueError("Unexpected AdamW initialization")
        _live = Stream(layout, targets=TARGETS)
        write(ROOT / "layout.json", layout)
        save_endpoint(args, rows, _live, 0)
    if _live is None or _live.t + 1 != step or _live.layout != layout:
        raise RuntimeError("Missing state, changed optimizer groups, or non-sequential update")
    inputs = [
        (p.main_grad.detach().flatten().cpu(), sc[name], master.detach().flatten().cpu())
        for name, p, master, _ in rows
    ]
    info = _live.advance(inputs, scales)
    return rows, info, started


def after(args, rows, info, started):
    offset = 0
    error_sq = 0.0
    mismatch = 0
    for _, p, master, _ in rows:
        actual = master.detach().flatten().cpu()
        expected = _live.data["expected"][offset : offset + p.numel()]
        for start in range(0, p.numel(), BLOCK):
            sl = slice(start, start + BLOCK)
            error_sq += float((actual[sl] - expected[sl]).double().square().sum())
            mismatch += int((actual[sl].bfloat16() != expected[sl].bfloat16()).count_nonzero())
        offset += p.numel()
    if _live.t in TARGETS:
        save_endpoint(args, rows, _live, _live.t)
    info.update(
        native_error_norm=math.sqrt(error_sq),
        bf16_disagreement=mismatch / offset,
        seconds=time.monotonic() - started,
    )
    write(ROOT / f"step-{_live.t:04d}.json", info)
    return info


def verify(folder, t):
    path = folder / f"t{t:04d}"
    record = read(path / "complete.json")
    if record["step"] != t or any((path / k).stat().st_size != n for k, n in record["files"].items()):
        raise ValueError(f"Incomplete endpoint {t}")
    return record
