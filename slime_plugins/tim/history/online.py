"""Independent online arms. Read with one gradient, persist the history of another."""

import hashlib
import math
import os

import torch

from ..length.common import read
from .stream import TARGETS, save_endpoint, verify

RULES = {"XA": ("raw", "raw"), "XT": ("sc", "raw"), "XB": ("raw", "sc"), "XE": ("sc", "sc")}
MOMENTS = ("exp_avg", "exp_avg_sq")


def scale_for_write(rows, fused, sc, write, clip):
    # Same order, FP32 tensors and world-size-one norm kernel as the live optimizer.
    from megatron.core.optimizer.clip_grads import get_grad_norm_fp32

    grads = {}
    for name, p, master, _ in rows:
        grad = p.main_grad.detach().view(-1)
        if write == "sc":
            grad = grad + sc[name].to(grad.device)
        grads[id(master)] = grad
    ordered = [grads[id(p)] for group in fused.param_groups for p in group["params"]]
    norm = get_grad_norm_fp32(ordered)
    scale = clip / (norm + 1.0e-6)
    if not math.isfinite(float(norm)):
        raise FloatingPointError("Non-finite write norm")
    return min(1.0, float(scale))


class Transition:
    def __init__(self, code, rows, fused, step):
        self.code, self.rows, self.fused, self.step = code, rows, fused, step
        self.current, self.write = RULES[code]
        self.pending = {}
        self.count = 0
        if self.current != self.write:
            for _, _, master, _ in rows:
                self.pending[id(master)] = [
                    torch.empty(master.numel(), dtype=torch.float32, device="cpu") for _ in MOMENTS
                ]

    def collect(self, master, span, state):
        # Private fused replica started from the exact same t-1 moments.
        for dst, key in zip(self.pending[id(master)], MOMENTS, strict=True):
            dst[span].copy_(state[key].detach().flatten())
        self.count += self.pending[id(master)][0][span].numel()

    def select(self, sc):
        if self.pending and self.count != sum(m.numel() for _, _, m, _ in self.rows):
            raise RuntimeError("Incomplete independent moment write")
        if self.current == "sc":
            for name, p, _, _ in self.rows:
                grad = p.main_grad.detach().view(-1)
                grad.add_(sc[name].to(grad.device))

    def commit(self):
        # Live optimizer has already advanced the master, BF16 copy and step counter once.
        # Keep those, replacing ONLY m and v in-place before the next rollout or checkpoint.
        fingerprints = {key: hashlib.sha256() for key in ("master", *MOMENTS)}
        for _, _, master, group in self.rows:
            state = self.fused.state[master]
            if int(group.get("step", state.get("step", -1))) != self.step:
                raise RuntimeError("AdamW step counter mismatch")
            for i, key in enumerate(MOMENTS):
                dst = state[key]
                if dst.dtype != torch.float32 or dst.numel() != master.numel():
                    raise ValueError("Expected full FP32 AdamW moments")
                if self.pending:
                    dst.copy_(self.pending[id(master)][i].view_as(dst))
            if self.step in (1, 2, *TARGETS):
                for key, hasher in fingerprints.items():
                    x = master if key == "master" else state[key]
                    values = x.detach().view(-1).cpu()
                    if not torch.isfinite(values).all() or (key == "exp_avg_sq" and (values < 0).any()):
                        raise FloatingPointError(key)
                    hasher.update(values.numpy().data)
        self.pending.clear()
        evidence = dict(arm=self.code, current=self.current, write=self.write, step=self.step)
        if self.step in (1, 2, *TARGETS):
            evidence["sha256"] = {k: v.hexdigest() for k, v in fingerprints.items()}
        return evidence


def begin(args, rows, fused, sc, step):
    tx = Transition(os.environ["TIM_PHASE51_ARM"], rows, fused, step)
    if step == 1 and tx.code != "XA":
        save_endpoint(args, rows, None, 0)
    if tx.current != tx.write:
        tx.scale = scale_for_write(rows, fused, sc, tx.write, args.clip_grad)
    return tx


def finish(args, tx):
    evidence = tx.commit()
    if tx.code != "XA" and tx.step in TARGETS:
        save_endpoint(args, tx.rows, None, tx.step)
    return evidence


def check_online(root, code):
    for t in range(1, 101):
        row = read(root / "length" / f"step-{t:04d}.json")
        logged = row["online"]
        if logged["arm"] != code or logged["step"] != t or (logged["current"], logged["write"]) != RULES[code]:
            raise ValueError("Wrong online intervention")
        if t in (1, 2, *TARGETS) and set(logged["sha256"]) != {"master", *MOMENTS}:
            raise ValueError("Missing optimizer fingerprints")
    return [verify(root / "history", t) for t in (0, *TARGETS)]


def cpu_transition_check(code):
    """Compare the real routing and private-clone path to an explicit independent recurrence."""
    from types import SimpleNamespace

    from ..length.directions import finish as finish_directions
    from ..length.directions import prepare
    from ..shadow.observe import hypothetical_step

    class Adam(torch.optim.AdamW):
        def __init__(self, params, adam_w_mode=True, **kwargs):
            super().__init__(params, **kwargs)

    master = torch.nn.Parameter(torch.tensor([0.13, -0.18, 0.07, 1.0], device="cpu"))
    opt = Adam([master], lr=0.003, betas=(0.9, 0.98), weight_decay=0.01, eps=1e-8)
    current, write = RULES[code]
    ref = master.detach().double().clone()
    m = torch.zeros_like(ref)
    v = torch.zeros_like(ref)
    for t in range(1, 6):
        g = torch.tensor([0.5, -0.4 * t, 0.3, 1.4], device="cpu")
        delta = torch.tensor([-0.2, 0.45 * t, -0.5, -1.1], device="cpu")
        p = SimpleNamespace(main_grad=g.clone(), numel=master.numel)
        rows = [("x", p, master, opt.param_groups[0])]
        grads = {k: {"x": delta.clone()} for k in ("sc", "pre_sc", "post_sc", "length")}
        sc = grads["sc"].copy()
        tx = Transition(code, rows, opt, t)
        values = {"raw": g, "sc": g + delta}
        factors = {k: min(1.0, 1 / (float(x.norm()) + 1e-6)) for k, x in values.items()}
        tx.scale = factors[write]
        obs = prepare({}, grads, rows, 1.0, opt, hypothetical_step, tx=tx)
        tx.select(sc)
        torch.testing.assert_close(p.main_grad, values[current])
        master.grad = p.main_grad.clone()
        torch.nn.utils.clip_grad_norm_([master], 1.0)
        opt.step()
        tx.commit()
        info = finish_directions(obs)
        read_g = values[current].double() * factors[current]
        write_g = values[write].double() * factors[write]
        mt = (0.9 * m + 0.1 * read_g) / (1 - 0.9**t)
        vt = (0.98 * v + 0.02 * read_g.square()) / (1 - 0.98**t)
        old = ref
        ref = ref * (1 - 0.003 * 0.01) - 0.003 * mt / (vt.sqrt() + 1e-8)
        m = 0.9 * m + 0.1 * write_g
        v = 0.98 * v + 0.02 * write_g.square()
        for actual, expected in [
            (master, ref),
            (opt.state[master]["exp_avg"], m),
            (opt.state[master]["exp_avg_sq"], v),
        ]:
            torch.testing.assert_close(actual.detach().double(), expected, rtol=2e-5, atol=3e-7)
        assert abs(info["arms"][current]["adamw"]["norm"] - float((old - ref).norm())) < 4e-7
    return dict(arm=code, committed=current, write=write, online_transition_steps=5)
