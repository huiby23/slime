"""Route complete native and SC loss gradients on one single-rank Qwen3 batch."""
import re
from contextlib import contextmanager

import torch

from .audit import before_train_step

NATIVE_TIS = "examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp"
LAYERS = 28
# Match the frozen endpoint interventions: pure MLP, or attention with its input norm.
PARTS = {
    "mlp": ("mlp.linear_fc1.weight", "mlp.linear_fc2.weight"),
    "attn": ("self_attention.linear_qkv.weight", "self_attention.linear_proj.weight",
             "self_attention.linear_qkv.layer_norm_weight",
             "self_attention.q_layernorm.weight", "self_attention.k_layernorm.weight"),
    "other": ("mlp.linear_fc1.layer_norm_weight",),
}
SHARED = ("embedding.word_embeddings.weight", "decoder.final_layernorm.weight")


def partition(model, scope):
    if scope not in ("mlp", "attn"):
        raise ValueError(f"Unknown SC scope: {scope}")
    named = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        name = re.sub(r"^(?:module\.)+", "", name)
        if name in named:
            raise ValueError(f"Duplicate trainable tensor: {name}")
        named[name] = param
    groups = {key: [f"decoder.layers.{i}.{part}" for i in range(LAYERS) for part in parts]
              for key, parts in PARTS.items()}
    expected = set(SHARED).union(*groups.values())
    if named.keys() != expected:
        raise ValueError(f"Unexpected Qwen3 trainable tensor layout: {sorted(expected ^ named.keys())}")
    selected = set(groups[scope])
    return ([p for name, p in named.items() if name in selected],
            [p for name, p in named.items() if name not in selected])


def configure(args, rollout, step, models, optimizer, scheduler, scope):
    if len(models) != 1 or torch.distributed.get_world_size() != 1:
        raise RuntimeError("Layer routing requires one actor rank and one model chunk")
    if args.hidden_dropout or args.attention_dropout or args.use_tis or args.use_rs:
        raise ValueError("Layer routing requires dropout, TIS and rejection sampling off")
    before_train_step(args, rollout, step, models, optimizer, scheduler)
    args._tim_sc_scope = scope


def mlp_before(*args):
    configure(*args, scope="mlp")


def attn_before(*args):
    configure(*args, scope="attn")


@contextmanager
def native_objective(args):
    keys = ("use_score_centering", "pg_loss_type", "get_mismatch_metrics", "custom_tis_function_path")
    original = tuple(getattr(args, k) for k in keys)
    if original != (True, "reinforce", False, None):
        raise ValueError(f"Unexpected full SC loss configuration: {original}")
    try:
        for key, value in zip(keys, (False, "ppo", True, NATIVE_TIS), strict=True):
            setattr(args, key, value)
        yield
    finally:
        for key, value in zip(keys, original, strict=True):
            setattr(args, key, value)


def mixed_backward(schedule, args, optimizer, first_forward, *, model, data_iterator, forward_step_func, **kwargs):
    """Two derivatives of one batch, then one merged gradient before any clipping or AdamW."""
    selected, native = partition(model[0], args._tim_sc_scope)
    offsets = [it.offset for it in data_iterator]
    device = selected[0].device
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), native_objective(args):
            schedule(forward_step_func=first_forward, model=model, data_iterator=data_iterator, **kwargs)
        native_grads = [p.main_grad.detach().to("cpu", copy=True) for p in native]
        native_end = [it.offset for it in data_iterator]
    finally:
        for it, offset in zip(data_iterator, offsets, strict=True):
            it.offset = offset
        model[0].zero_grad_buffer()
        optimizer.zero_grad()
    losses = schedule(forward_step_func=forward_step_func, model=model, data_iterator=data_iterator, **kwargs)
    if native_end != [it.offset for it in data_iterator]:
        raise RuntimeError("Native and SC schedules consumed different microbatch counts")
    with torch.no_grad():
        for p, grad in zip(native, native_grads, strict=True):
            p.main_grad.copy_(grad)
    optimizer._tim_sc_context["routing"] = dict(scope=args._tim_sc_scope, sc_tensors=len(selected),
        native_tensors=len(native), microbatches=native_end[0]-offsets[0])
    return losses
