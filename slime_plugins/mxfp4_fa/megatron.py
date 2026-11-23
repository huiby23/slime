"""Dense Qwen3 linear QAT, preserving native TE Parameters and FP32 main_grad."""

import copy
from types import MethodType

import torch

from slime_plugins.nvfp4_fa.megatron import PackedAttention, get_spec as base_spec

from .operands import MXFP4Operands, MXFP8Operands
from .recipe import MXFP4Recipe, arithmetic_settings, linear


class MXFP4PackedAttention(PackedAttention):
    operands = MXFP4Operands


class MXFP8PackedAttention(PackedAttention):
    operands = MXFP8Operands


def _spec(args, config, vp_stage, attention_type):
    spec = base_spec(args, config, vp_stage)
    spec.submodules.self_attention.submodules.core_attention.module = attention_type
    return spec


def get_spec(args, config, vp_stage=None):
    return _spec(args, config, vp_stage, MXFP4PackedAttention)


def get_c8v32_spec(args, config, vp_stage=None):
    return _spec(args, config, vp_stage, MXFP8PackedAttention)


_TRAIN_SPECS = {
    "get_spec": ("W4A4C4V16", MXFP4PackedAttention),
    "get_c8v32_spec": ("W4A4C8V32", MXFP8PackedAttention),
}


def _forward(self, x):
    if hasattr(self, "layer_norm_weight"):
        if self.normalization != "RMSNorm":
            raise ValueError("MXFP4 Qwen3 requires RMSNorm")
        gamma = self.layer_norm_weight.float()
        if self.zero_centered_gamma:
            gamma = gamma + 1
        x = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps) * gamma).to(x.dtype)
    bias = getattr(self, "bias", None) if self.use_bias else None
    result = linear(x, self.weight, None if self.te_return_bias else bias, recipe=self._mxfp4_recipe)
    self.is_first_microbatch = False
    return result, bias if self.te_return_bias else None


def install(model):
    from megatron.core.extensions.transformer_engine import TELinear, TELayerNormColumnParallelLinear

    arithmetic_settings()
    names = []
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] not in ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"):
            continue
        if hasattr(module, "_mxfp4_recipe"):
            raise RuntimeError("MXFP4 already installed at " + name)
        if not isinstance(module, (TELinear, TELayerNormColumnParallelLinear)):
            raise TypeError("MXFP4 supports dense TE projections only: " + name)
        if (
            getattr(module, "tp_size", 1) != 1
            or getattr(module, "sequence_parallel", False)
            or getattr(module, "delay_wgrad_compute", False)
        ):
            raise ValueError("MXFP4 requires TP=1 and synchronous non-sequence-parallel gradients")
        module._mxfp4_recipe = MXFP4Recipe()
        module.forward = MethodType(_forward, module)
        names.append(name)
    expected = {
        f"decoder.layers.{index}.{projection}"
        for index in range(len(model.decoder.layers))
        for projection in (
            "self_attention.linear_qkv",
            "self_attention.linear_proj",
            "mlp.linear_fc1",
            "mlp.linear_fc2",
        )
    }
    if len(model.decoder.layers) != 36 or set(names) != expected:
        raise RuntimeError("Expected four MXFP4 projections on each of the 36 decoder layers")
    model._mxfp4_modules = tuple(names)
    return model


def model_provider(pre_process=True, post_process=True, vp_stage=None):
    from megatron.training import get_args
    from slime.backends.megatron_utils.model_provider import _get_model_provider_func

    args = get_args()
    if args.num_experts or any(
        getattr(args, name, 1) != 1
        for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size")
    ):
        raise ValueError("MXFP4 QAT supports dense TP=PP=CP=1")
    if any(
        getattr(args, name, None)
        for name in ("fp4", "fp8", "sequence_parallel", "delay_wgrad_compute", "tp_comm_overlap")
    ):
        raise ValueError("Native low precision and delayed/overlapped TE GEMMs must be disabled")
    if not args.spec or len(args.spec) != 2 or args.spec[0] != __name__ or args.spec[1] not in _TRAIN_SPECS:
        raise ValueError("Select a supported W4A4 attention spec")
    base = copy.copy(args)
    base.custom_model_provider_path = None
    provider = _get_model_provider_func(base)
    return install(provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage))


def trainer_coverage(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    from pathlib import Path
    from torch import distributed as dist
    from slime_plugins.nvfp4_fa.records import trainer_coverage as base_coverage, write_json

    if not getattr(optimizer, "_fa_checked", False):
        modules = [m for chunk in model for m in chunk.modules()]
        projections = sum(hasattr(m, "_mxfp4_recipe") for m in modules)
        precision, attention_type = _TRAIN_SPECS[args.spec[1]]
        attention_layers = sum(isinstance(m, attention_type) for m in modules)
        if (projections, attention_layers) != (144, 36):
            raise RuntimeError(f"Incomplete {precision} trainer coverage")
        write_json(
            Path(args.save).parent / "coverage" / f"mxfp4_{dist.get_rank()}.json",
            {"projections": projections, "attention_layers": attention_layers, "precision": precision},
        )
    base_coverage(args, rollout_id, step_id, model, optimizer, opt_param_scheduler)
