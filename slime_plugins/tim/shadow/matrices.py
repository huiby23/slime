"""Per-matrix gradient geometry and weight-rounding measurements for Qwen3."""
import hashlib
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from slime_plugins.int8_sim.recipe import quantize_per_row
from . import observe

COUNTS = ("elements", "master_changed", "bf16_changed", "served_changed",
          "quantized_elements", "codes_changed", "quantized_rows", "scales_changed")


def canonical_spans(args, name, shape):
    """Use the pinned weight loader on row labels, including grouped QKV order."""
    from slime.backends.megatron_utils.megatron_to_hf.qwen2 import convert_qwen2_to_hf

    if not name.endswith(("linear_qkv.weight", "linear_fc1.weight")):
        [(key, _)] = convert_qwen2_to_hf(args, name, torch.empty(shape, device="meta"))
        return [(key, 0, math.prod(shape))]
    rows, width = shape
    # The converter only reshapes rows. A single marker per row also works for
    # the two non-contiguous Q head groups without building a dense index map.
    labels = torch.arange(rows).reshape(rows, 1)
    layout = SimpleNamespace(hidden_size=1, kv_channels=args.kv_channels or args.hidden_size//args.num_attention_heads,
                             num_attention_heads=args.num_attention_heads, num_query_groups=args.num_query_groups)
    spans = []
    for key, mapped in convert_qwen2_to_hf(layout, name, labels):
        ids = mapped.flatten().numpy()
        for run in np.split(ids, np.nonzero(np.diff(ids) != 1)[0] + 1):
            spans.append((key, int(run[0])*width, (int(run[-1])+1)*width))
    spans.sort(key=lambda item: item[1])
    if [s for _, s, _ in spans] != [0] + [e for _, _, e in spans[:-1]] or spans[-1][2] != rows*width:
        raise ValueError(f"Incomplete packed row mapping for {name}")
    return spans


def rounded_updates(old, real, shadow, width, quantized, delta):
    """Reconstruct weight operands before/after the real and shadow update."""
    bf = [v.to(torch.bfloat16).float() for v in (old, real, shadow)]
    codes_changed = scales_changed = rows = 0
    if quantized:
        codes, scales = zip(*(quantize_per_row(v.reshape(-1, width)) for v in bf), strict=True)
        served = [(q.float()*s).flatten() for q, s in zip(codes, scales, strict=True)]
        codes_changed = (codes[0] != codes[1]).sum()
        scales_changed = (scales[0] != scales[1]).sum()
        rows = scales[0].numel()
    elif delta is not None:
        served = [(v+delta).to(torch.bfloat16).float() for v in bf]
    else:
        served = bf
    count = (old.numel(), (old != real).sum(), (bf[0] != bf[1]).sum(), (served[0] != served[1]).sum(),
             old.numel() if quantized else 0, codes_changed, rows, scales_changed)
    counts = torch.stack([torch.as_tensor(c, device=old.device, dtype=torch.int64) for c in count])
    # Each pair is (actual displacement, actual minus SC displacement).
    changes = torch.stack((bf[1]-bf[0], bf[1]-bf[2], served[1]-served[0], served[1]-served[2]))
    return changes, counts


cumulative_start = 0


def restore_cumulative(step):
    global cumulative_start
    start = int(os.environ.get("TIM_RESUME_COMPLETED", "0"))
    if not start or step != start or observe.cumulative:
        return
    state_file = Path("/restore/shadow-cumulative.pt")
    if state_file.is_file():
        state = torch.load(state_file, mmap=True, map_location="cpu", weights_only=True)
        if state["completed_updates"] != start:
            raise ValueError("Shadow accumulator checkpoint mismatch")
        observe.cumulative.update(state["vectors"])
        cumulative_start = state["start"]
    else:
        cumulative_start = start


@torch.no_grad()
def record_update(args, observation, step, grad_norm, mode, root):
    restore_cumulative(step)
    norm, scale, base_norm, records = observation
    if not math.isclose(float(grad_norm), base_norm, rel_tol=5e-4, abs_tol=1e-6):
        raise ValueError(f"Native gradient norm {grad_norm} differs from shadow observer {base_norm}")
    blocks = {}
    witness = 0.
    for name, shape, master, initial, alternative, g0, d, predicted_real in records:
        current = master.detach().flatten()
        witness = max(witness, float((current[:predicted_real.numel()].cpu()-predicted_real).abs().max()))
        if name not in observe.cumulative:
            observe.cumulative[name] = torch.zeros(2, initial.numel())
        cumulative = observe.cumulative[name]
        direction = observe.noise_coordinates(args, name, shape) if mode == "fixed_noise" else None
        width = int(shape[-1])
        stride = max(1, observe.CHUNK//width)*width
        for key, start, end in canonical_spans(args, name, shape):
            if key not in blocks:
                blocks[key] = dict(gram=np.zeros((4, 4)), sketch=np.zeros((4, observe.DIM), dtype=np.float32),
                                   cumulative_sq=np.zeros(2), rounded_gram=np.zeros((4, 4)),
                                   counts=np.zeros(len(COUNTS), dtype=np.int64), noise_dot=np.zeros(4))
            b = blocks[key]
            quantized = mode == "int8_sim" and len(shape) == 2
            for off in range(start, end, stride):
                sl = slice(off, min(off+stride, end))
                old = initial[sl].to(master.device)
                real = current[sl]
                alt = alternative[sl].to(master.device)
                du = real - alt
                sums = cumulative[:, sl]
                sums[0].add_(d[sl])
                sums[1].add_(du.cpu())
                b["cumulative_sq"] += sums.norm(dim=1).double().square().numpy()
                x = torch.stack((g0[sl].to(real.device), d[sl].to(real.device), real-old, du))
                seed = int.from_bytes(hashlib.sha256(f"{name}:{off}".encode()).digest()[:8], "little")
                b["gram"] += (x @ x.T).cpu().numpy()
                b["sketch"] += observe.project(x, seed).cpu().numpy()
                delta = direction[sl].to(real.device) if direction is not None else None
                if delta is not None:
                    b["noise_dot"] += (x @ delta).cpu().numpy()
                rounded, counts = rounded_updates(old, real, alt, width, quantized, delta)
                b["rounded_gram"] += (rounded @ rounded.T).cpu().numpy()
                b["counts"] += counts.cpu().numpy()
    if witness > max(1e-7, args.lr*.05):
        raise ValueError(f"Replay of the real AdamW kernel disagrees by {witness}")
    keys = sorted(blocks)
    if len(keys) != 11*args.num_layers + 2:
        raise ValueError(f"Unexpected trainable matrix coverage: {len(keys)}")
    saved = {field: np.stack([blocks[k][field] for k in keys]) for field in blocks[keys[0]]}
    saved["cumulative_start_updates"] = cumulative_start
    if cumulative_start:
        saved["segment_cumulative_sq"] = saved["cumulative_sq"]
        saved["cumulative_sq"] = np.full_like(saved["segment_cumulative_sq"], np.nan)
    if mode == "int8_sim":
        del saved["noise_dot"]
    if not np.isclose(saved["gram"][:,0,0].sum(), float(grad_norm)**2, rtol=.002, atol=1e-9):
        raise ValueError("Sum of matrix gradient energies differs from native total")
    path = root / f"update-{step+1:04d}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **saved, schema_version=2, completed_updates=step+1, mode=mode, blocks=keys,
             fields=observe.FIELDS, rounded_fields=("bf16_u0", "bf16_du", "served_u0", "served_du"),
             count_fields=COUNTS, real_grad_norm=float(grad_norm), shadow_grad_norm=norm, shadow_clip=scale,
             real_clip=min(1., args.clip_grad/(base_norm+1e-6)) if args.clip_grad > 0 else 1.,
             real_kernel_witness_error=witness, seconds=time.monotonic()-args._shadow_started,
             peak_cuda_bytes=torch.cuda.max_memory_allocated())
    tmp.replace(path)


def cpu_checks():
    from slime.backends.megatron_utils.megatron_to_hf.qwen2 import convert_qwen2_to_hf

    args = SimpleNamespace(hidden_size=4, num_attention_heads=4, num_query_groups=2, kv_channels=2)
    for suffix, shape in (("self_attention.linear_qkv.weight", (16, 4)), ("mlp.linear_fc1.weight", (12, 4))):
        name = "module.module.decoder.layers.2." + suffix
        tensor = torch.arange(math.prod(shape)).reshape(shape)
        spans = canonical_spans(args, name, shape)
        for key, reference in convert_qwen2_to_hf(args, name, tensor):
            got = torch.cat([tensor.flatten()[a:b] for k, a, b in spans if k == key])
            torch.testing.assert_close(got, reference.flatten())
    # All codes identical across a scale-only change. The effective weights move.
    old = torch.tensor([1., -1., 0., 0.])
    real = old*2
    rounded, counts = rounded_updates(old, real, old, 2, True, None)
    assert counts.tolist() == [4, 2, 2, 2, 4, 0, 2, 1]
    torch.testing.assert_close(rounded[2], real-old)
    torch.testing.assert_close(rounded[3], real-old)
    return {"packed_rows_match_loader": True, "int8_scale_only_change": True}
