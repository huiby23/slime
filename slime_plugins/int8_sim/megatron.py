"""Dense TP1 Megatron adapter; keep native parameters and checkpoint keys."""

import copy
import logging
import os
from types import MethodType

import torch
import torch.nn.functional as F

from .recipe import INT8Recipe, int8_linear

PROJECTIONS = ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2")
logger = logging.getLogger(__name__)


def _forward(self, x):
    if hasattr(self, "layer_norm_weight"):
        gamma = self.layer_norm_weight
        if self.zero_centered_gamma:
            gamma = gamma.float() + 1
        if self.normalization == "RMSNorm":
            x = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps) * gamma.float()).to(x.dtype)
        elif self.normalization == "LayerNorm":
            x = F.layer_norm(x, (x.shape[-1],), gamma, self.layer_norm_bias, self.eps)
        else:
            raise ValueError("Unsupported normalization: " + self.normalization)
    bias = self.bias if self.use_bias else None
    result = int8_linear(x, self.weight, None if self.te_return_bias else bias, recipe=self._int8_recipe)
    self.is_first_microbatch = False
    return result, bias if self.te_return_bias else None


def _output_forward(self, input_, weight=None, runtime_gather_output=None):
    weight = self.weight if weight is None else weight
    if weight is None:
        raise ValueError("The tied LM head requires the original embedding weight")
    result = int8_linear(input_, weight, None if self.skip_bias_add else self.bias, recipe=self._int8_recipe)
    return result, self.bias if self.skip_bias_add else None


def install(model, recipe=None, *, include_output_layer=True):
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear, TELinear
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from .training_audit import write_install_audit

    recipe = recipe if recipe is not None else INT8Recipe()
    names = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in PROJECTIONS and not (include_output_layer and leaf == "output_layer"):
            continue
        output = leaf == "output_layer" and isinstance(module, ColumnParallelLinear)
        if not output and not isinstance(module, (TELinear, TELayerNormColumnParallelLinear)):
            raise TypeError("Expected a dense TE linear at " + name)
        if getattr(module, "tp_size", 1) != 1 or getattr(module, "sequence_parallel", False):
            raise ValueError("INT8 recipe requires TP1 and no sequence parallelism")
        if hasattr(module, "_int8_recipe"):
            raise RuntimeError("INT8 recipe is already installed at " + name)
        module._int8_recipe = recipe
        module.forward = MethodType(_output_forward if output else _forward, module)
        names.append(name)
    expected = len(model.decoder.layers) * len(PROJECTIONS) + int(include_output_layer and model.post_process)
    if len(names) != expected:
        raise RuntimeError("INT8 linear coverage mismatch: expected %d, got %d" % (expected, len(names)))
    model._int8_recipe, model._int8_modules = recipe, tuple(names)
    write_install_audit(names, recipe)
    logger.warning("INT8 recipe installed on %d linears, including all FPROP/DGRAD/WGRAD GEMMs", len(names))
    return model


def model_provider(pre_process=True, post_process=True, vp_stage=None):
    from megatron.training import get_args
    from slime.backends.megatron_utils.model_provider import _get_model_provider_func

    args = get_args()
    for key in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size", "expert_model_parallel_size"):
        if getattr(args, key, 1) != 1:
            raise ValueError("INT8 recipe requires " + key + "=1")
    if getattr(args, "num_experts", None):
        raise ValueError("INT8 recipe adapter targets dense Qwen3")
    for key in ("fp4", "fp8", "sequence_parallel", "delay_wgrad_compute", "tp_comm_overlap", "use_te_activation_func"):
        if getattr(args, key, None):
            raise ValueError("Disable " + key + " for the INT8 recipe")
    base_args = copy.copy(args)
    base_args.custom_model_provider_path = None
    provider = _get_model_provider_func(base_args)
    model = provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    return install(model, INT8Recipe(backend=os.environ.get("INT8_SIM_GEMM_BACKEND", "native")), include_output_layer=True)
