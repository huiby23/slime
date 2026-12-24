"""Single-rank BF16 observation on the frozen noise protocol."""
import copy
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from slime_plugins.tim.bf16.training_validation import optimizer_tree
from slime_plugins.tim.fixed_noise.bank import FixedNoiseBank

DIM = 512
CHUNK = 1024 * 1024
ROOT = Path("/output/shadow")
FIELDS = ("g0", "D", "u0", "du")
cumulative = {}
directions = {}
bins = {}
corrections = {}
attribution = []
selected = None


def correction_loss(args, batch, logits, reducer):
    from slime.backends.megatron_utils.loss import get_score_centering_terms

    terms = get_score_centering_terms(args, batch, logits)
    advantage = torch.cat(batch["advantages"]).detach()
    if os.environ.get("TIM_MATRIX_OBSERVATION"):
        return reducer(advantage * terms["sc_correction"]), {}
    mask = torch.cat(batch["loss_masks"]).bool()
    n = mask.numel()
    sign = int(advantage[0].sign())
    mismatch = torch.cat(batch["rollout_log_probs"]) - torch.cat(batch["log_probs"])
    if selected is not None:
        t = selected
        weight = torch.zeros_like(advantage)
        weight[t] = advantage[t]
        return reducer(weight * terms["sc_correction"]), {}
    for i in range(3):
        span = slice(i*n//3, (i+1)*n//3)
        m = mask[span]
        values = [m.any(), m.sum(), m.sum()/max(1, int(batch["rollout_mask_sums"][0])),
                  advantage[span][m].sum(), mismatch[span][m].sum(),
                  terms["sc_sampler_head_mass"][span][m].sum()]
        key = f"{sign}/{i}/{int(batch['truncated'][0])}"
        current = torch.stack(values).detach()
        bins[key] = bins.get(key, 0) + current
    return reducer(advantage * terms["sc_correction"]), {}


def replay(args, model, optimizer, iterators, step, forward_backward):
    global selected
    from . import probes
    from slime.backends.megatron_utils.data import DataIterator
    if torch.distributed.get_world_size() != 1 or len(model) != 1 or args.use_score_centering:
        raise RuntimeError("Shadow replay requires one uncentered, single-rank actor")
    assert not args.use_tis and not args.use_rs and args.hidden_dropout == args.attention_dropout == 0
    args._shadow_started = time.monotonic()
    ROOT.mkdir(exist_ok=True)
    matrix_mode = os.environ.get("TIM_MATRIX_OBSERVATION")
    if matrix_mode:
        from .archive import save_batch
        save_batch(ROOT, iterators[0], step, args.global_batch_size)
    if matrix_mode != "int8_sim":
        args._shadow_noise_scale = json.loads(args.sglang_json_model_override_args)["fixed_noise_scale"]
    if not matrix_mode and step in (0, 149, 224):
        data = iterators[0].rollout_data
        fields = ("tokens","advantages","raw_reward","loss_masks","rollout_mask_sums","log_probs",
                  "rollout_log_probs","rollout_topk_token_ids","rollout_topk_log_probs","total_lengths",
                  "response_lengths","partition","sample_indices","truncated")
        def detached(v):
            if hasattr(v, "load"):
                v = v.load()
            if isinstance(v,(np.ndarray,torch.Tensor)):
                return torch.as_tensor(v).detach().to("cpu",copy=True)
            return v
        snapshot = {key:[detached(v) for v in data[key]] for key in fields}
        path = ROOT/f"batch-{step+1:04d}.pt"
        torch.save(snapshot, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        del snapshot
    if not matrix_mode:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            probes.before_step(args, model[0], iterators[0].rollout_data, step)
    offsets = [it.offset for it in iterators]
    original = args.loss_type, args.custom_loss_function_path
    bins.clear()
    try:
        args.loss_type = "custom_loss"
        args.custom_loss_function_path = __name__ + ".correction_loss"
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            forward_backward(iterators, args.global_batch_size)
        for name, p in model[0].named_parameters():
            if p.requires_grad:
                corrections[name] = p.main_grad.detach().to("cpu", copy=True).reshape(-1)
        if matrix_mode:
            return  # finally restores the real iterator and gradient buffers
        # One uniformly selected response and one token per third. Native loss
        # scaling is 128/128 and a one-microbatch schedule divides by one.
        # Stratum width is the inverse token selection probability.
        data = iterators[0].rollout_data
        rng = np.random.default_rng(513 + step)
        j = int(rng.integers(len(data["tokens"])))
        n = int(data["response_lengths"][j])
        attribution.clear()
        for third in range(3):
            lo, hi = third*n//3, (third+1)*n//3
            if hi <= lo:
                continue
            selected = int(rng.integers(lo,hi))
            model[0].zero_grad_buffer()
            optimizer.zero_grad()
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                forward_backward([DataIterator(data, [[j]])], 1)
            dots = []
            for name, p in model[0].named_parameters():
                direction = noise_coordinates(args,name,p.shape)
                dots.append(torch.dot(direction, p.main_grad.detach().flatten().cpu()))
            estimate = float(torch.stack(dots).sum()) * (hi-lo)
            attribution.append([j,third,selected,hi-lo,float(data["advantages"][j][selected]),
                                int(data["truncated"][j]),estimate,abs(estimate)])
    finally:
        selected = None
        args.loss_type, args.custom_loss_function_path = original
        for it, offset in zip(iterators, offsets, strict=True):
            it.offset = offset
        model[0].zero_grad_buffer()
        optimizer.zero_grad()


def named_masters(model, optimizer):
    names = {id(p): n for n, p in model[0].named_parameters() if p.requires_grad}
    distributed, = [o for o in optimizer_tree(optimizer) if hasattr(o, "shard_fp32_from_float16_groups")]
    fused = distributed.optimizer
    groups = {id(p): g for g in fused.param_groups for p in g["params"]}
    rows = []
    for originals, masters in zip(distributed.model_float16_groups, distributed.shard_fp32_from_float16_groups, strict=True):
        for original, master in zip(originals, masters, strict=True):
            assert original.numel() == master.numel() and master.dtype == torch.float32
            rows.append((names[id(original)], original, master, groups[id(master)]))
    assert len(rows) == len(names) == len(groups)
    return rows, fused


def hypothetical_step(fused, group, master, gradient, span, *, collect=None):
    """Run the same fused kernel on private FP32 parameters and moments."""
    p = torch.nn.Parameter(master.detach().flatten()[span].clone())
    p.grad = gradient
    replica = type(fused)([p], lr=group["lr"], betas=group["betas"], eps=group["eps"],
                          weight_decay=group["weight_decay"], adam_w_mode=True)
    for key, value in group.items():
        if key != "params":
            replica.param_groups[0][key] = value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
    if master in fused.state:
        for key, value in fused.state[master].items():
            if torch.is_tensor(value):
                value = (value.flatten()[span] if value.numel() == master.numel() else value).clone()
            replica.state[p][key] = value
    replica.step()
    if collect is not None:
        collect(master, span, replica.state[p])
    return p.detach()


@torch.no_grad()
def before_update(args, model, optimizer):
    rows, fused = named_masters(model, optimizer)
    norms = []
    base_norms = []
    for name, p, master, group in rows:
        g = p.main_grad.flatten()
        base_norms.append(g.norm())
        norms.append((g + corrections[name].to(g.device)).norm())
    norm = float(torch.stack(norms).norm())
    scale = min(1., args.clip_grad / (norm + 1.e-6)) if args.clip_grad > 0 else 1.
    base_norm = float(torch.stack(base_norms).norm())
    base_scale = min(1., args.clip_grad / (base_norm+1.e-6))
    records = []
    for name, p, master, group in rows:
        actual = p.main_grad.flatten().detach()
        g0 = (-actual).cpu()
        d = corrections.pop(name)
        initial = master.detach().flatten().cpu().clone()
        alternative = torch.empty_like(initial)
        for off in range(0, initial.numel(), CHUNK):
            span = slice(off, off + CHUNK)
            grad_sc = (actual[span] + d[span].to(actual.device)) * scale
            alternative[span] = hypothetical_step(fused, group, master, grad_sc, span).cpu()
        witness = slice(0, min(master.numel(), 256))
        predicted_real = hypothetical_step(fused, group, master, actual[witness]*base_scale, witness).cpu()
        records.append((name, p.shape, master, initial, alternative, g0, d, predicted_real))
    return norm, scale, base_norm, records


def noise_coordinates(args, name, shape):
    from slime.backends.megatron_utils.megatron_to_hf.qwen2 import convert_qwen2_to_hf
    if name not in directions:
        bank = getattr(noise_coordinates, "bank", None)
        if bank is None:
            bank = FixedNoiseBank("/noise-bank/manifest.json", args._shadow_noise_scale)
            noise_coordinates.bank = bank
        # Convert an index map only for packed QKV and gate/up; simple aliases
        # preserve the native coordinate order.
        packed = name.endswith(("linear_qkv.weight", "linear_fc1.weight"))
        template = torch.arange(math.prod(shape)).reshape(shape) if packed else torch.empty(shape, device="meta")
        mapped = convert_qwen2_to_hf(args, name, template)
        result = torch.empty(math.prod(shape)) if packed else None
        for key, indices in mapped:
            _, delta, _ = bank.delta(key, indices.shape)
            if packed:
                result[indices.flatten()] = delta.flatten()
            else:
                result = delta.flatten()
        directions[name] = result
    return directions[name]


def project(matrix, seed):
    """CountSketch shared across steps and all columns; private RNG."""
    gen = torch.Generator(device=matrix.device).manual_seed(seed)
    codes = torch.randint(2*DIM, (matrix.shape[1],), generator=gen, device=matrix.device)
    signed = matrix * (1 - 2*(codes >= DIM).to(matrix.dtype))
    return matrix.new_zeros(matrix.shape[0], DIM).scatter_add_(1, (codes % DIM).expand_as(matrix), signed)


@torch.no_grad()
def after_update(args, observation, step, success, grad_norm):
    if not success:
        raise RuntimeError("Shadow record requires a successful real optimizer update")
    if mode := os.environ.get("TIM_MATRIX_OBSERVATION"):
        from .matrices import record_update
        record_update(args, observation, step, grad_norm, mode, ROOT)
        return
    args._shadow_noise_scale = json.loads(args.sglang_json_model_override_args)["fixed_noise_scale"]
    norm, scale, base_norm, records = observation
    if not math.isclose(float(grad_norm), base_norm, rel_tol=5e-4, abs_tol=1e-6):
        raise ValueError(f"Shadow preclip norm {base_norm} disagrees with native {grad_norm}")
    witness_error = 0.
    blocks = defaultdict(lambda: [np.zeros((4,4)), np.zeros(4), np.zeros((4,DIM), np.float32)])
    total = torch.zeros(2, dtype=torch.float64)
    for name, shape, master, initial, alternative, g0, d, predicted_real in records:
        witness_error = max(witness_error, float((master.flatten()[:predicted_real.numel()].cpu()-predicted_real).abs().max()))
        block = name.removeprefix("module.module.").rsplit(".", 2)[0]
        if name not in cumulative:
            cumulative[name] = torch.zeros(2, initial.numel())
        direction = noise_coordinates(args, name, shape)
        for off in range(0, initial.numel(), CHUNK):
            span = slice(off, off+CHUNK)
            current = master.detach().flatten()[span].cpu()
            du = current - alternative[span]
            sums = cumulative[name][:,span]
            sums[0].add_(d[span])
            sums[1].add_(du)
            total += sums.norm(dim=1).double().square()
            x = torch.stack((g0[span], d[span], current-initial[span], du)).to(master.device)
            seed = int.from_bytes(hashlib.sha256(f"{name}:{off}".encode()).digest()[:8], "little")
            gram, dot, sketch = blocks[block]
            gram += (x @ x.T).cpu().numpy()
            dot += (x @ direction[span].to(x.device)).cpu().numpy()
            sketch += project(x, seed).cpu().numpy()
    names = sorted(blocks)
    path = ROOT / f"update-{step+1:04d}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, blocks=names, fields=FIELDS, gram=[blocks[k][0] for k in names],
             noise_dot=[blocks[k][1] for k in names], sketch=[blocks[k][2] for k in names],
             real_kernel_witness_error=witness_error, observation_and_training_seconds=time.monotonic()-args._shadow_started,
             peak_cuda_bytes=torch.cuda.max_memory_allocated(), cumulative_norm=total.sqrt().numpy(), real_grad_norm=float(grad_norm),
             shadow_grad_norm=norm, shadow_clip=scale, real_clip=min(1.,args.clip_grad/(float(grad_norm)+1e-6)),
             sampled_token_delta_dot=attribution, bin_keys=sorted(bins), bin_sums=[bins[k].cpu().tolist() for k in sorted(bins)])
    tmp.replace(path)
    if witness_error > max(1e-7, args.lr*.05):
        raise ValueError(f"Shadow AdamW witness disagrees with real update by {witness_error}")


def cpu_checks():
    """Check the correction sign and a paired AdamW step without a GPU."""
    from slime.utils.score_centering import score_centering_correction

    z = torch.tensor([0.3,-0.2,1.1],requires_grad=True)
    logp = z.log_softmax(0)
    q = torch.tensor([0.45,0.3,0.25])
    ids = torch.tensor([0,2])
    correction,_,_ = score_centering_correction(logp[ids][None], q[ids].log()[None], mode="none")
    d, = torch.autograd.grad(correction.sum(), z, retain_graph=True)
    g0, = torch.autograd.grad(logp[0],z)
    torch.testing.assert_close(g0-d, torch.tensor([1.,0.,0.])-q)
    class Adam(torch.optim.AdamW):
        def __init__(self, params, adam_w_mode=True, **kw):
            super().__init__(params, **kw)
    real = torch.nn.Parameter(torch.arange(3.).float())
    optim = Adam([real],lr=.003)
    real.grad = g0.clone()
    optim.step()
    frozen = {k:v.clone() for k,v in optim.state[real].items()}
    before = real.detach().clone()
    grad = -(g0-d)
    predicted = hypothetical_step(optim,optim.param_groups[0],real,grad,slice(None))
    torch.testing.assert_close(real,before)
    for k,v in frozen.items():
        torch.testing.assert_close(v,optim.state[real][k])
    real.grad = grad
    optim.step()
    torch.testing.assert_close(real,predicted)
    x = torch.arange(80.).reshape(4,20)
    torch.testing.assert_close(project(x,101)+project(-x,101),torch.zeros(4,DIM))
    return {"passed":True,"correction_sign":True,"private_adam_state":True,"linear_sketch":True}
