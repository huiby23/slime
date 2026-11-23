"""Qwen3-4B rollout: MXFP4 projections and Cube, BF16 Vector and paged KV."""

import torch
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention

from slime_plugins.nvfp4_fa.sglang_models.qwen3 import NVFP4FAQwen3ForCausalLM
from ..operands import MXFP4Operands
from ..recipe import MXFP4Recipe, arithmetic_settings, linear


class MXFP4LinearMethod(UnquantizedLinearMethod):
    def __init__(self):
        super().__init__()
        self.recipe = MXFP4Recipe()

    @torch.no_grad()
    def apply(self, layer, x, bias=None):
        # Read the live BF16 weight on every call, including after sync/offload.
        return linear(x, layer.weight, bias, recipe=self.recipe)


class MXFP4W4A4C4V16Qwen3ForCausalLM(NVFP4FAQwen3ForCausalLM):
    operands = MXFP4Operands

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        arithmetic_settings()
        projections = {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}
        installed = {name: 0 for name in projections}
        for name, module in self.named_modules():
            if isinstance(module, RadixAttention):
                module.fa_operands = self.operands
            leaf = name.rsplit(".", 1)[-1]
            if leaf in projections:
                if not isinstance(module.quant_method, UnquantizedLinearMethod):
                    raise ValueError(f"Expected BF16 rollout projection at {name}")
                module.quant_method = MXFP4LinearMethod()
                installed[leaf] += 1
        if set(installed.values()) != {config.num_hidden_layers}:
            raise ValueError(f"Incomplete MXFP4 rollout projection coverage: {installed}")


EntryClass = MXFP4W4A4C4V16Qwen3ForCausalLM
