"""INT8 SGLang projections while retaining canonical BF16 loader weights.

The native recipe uses actual INT8 GEMMs. BF16 master weights are deliberately
kept on each layer so Slime's ordinary BF16 synchronization stays unchanged.
"""

import torch
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod, UnquantizedLinearMethod

from .recipe import int8_gemm, quantize_per_row


class INT8LinearMethod(UnquantizedLinearMethod):
    def __init__(self, recipe, cache_weights=True):
        self.recipe = recipe
        self.cache_weights = cache_weights
        self.fprop_calls = 0
        self.native_gemm_calls = 0
        self.use_a16 = False
        self.a16_calls = 0
        self.weight_quantizations = 0
        self.cache_hits = 0
        self.invalidate_weight_cache()

    def invalidate_weight_cache(self):
        self._weight_key = self._weight_cache = None
        self.forward_since_invalidation = False
        self._w8_float = None

    def apply(self, layer, x, bias=None):
        if x.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16:
            raise ValueError("INT8 projections require BF16 master weights and BF16 inputs")
        if layer.weight.ndim != 2 or x.ndim < 1 or x.shape[-1] != layer.weight.shape[1]:
            raise ValueError("Invalid INT8 projection dimensions")
        matrix = x.reshape(-1, x.shape[-1])
        if matrix.shape[0] == 0:
            return x.new_empty((*x.shape[:-1], layer.weight.shape[0]))
        with torch.no_grad():
            try:
                version = layer.weight._version
            except RuntimeError:  # SGLang can use inference tensors without a version counter.
                version = None
            key = (
                id(layer.weight), layer.weight.data_ptr(), version,
                layer.weight.device, layer.weight.dtype, tuple(layer.weight.shape), tuple(layer.weight.stride()),
            )
            if not self.cache_weights or key != self._weight_key:
                self._w8_float = None
                quantized = quantize_per_row(layer.weight)
                self.weight_quantizations += 1
                if self.cache_weights:
                    self._weight_key, self._weight_cache = key, quantized
            else:
                quantized = self._weight_cache
                self.cache_hits += 1
            qw, sw = quantized
            if self.use_a16:
                if bias is not None or qw.shape != (1024, 3072):
                    raise ValueError("Unexpected Phase 5.5 down projection")
                if self._w8_float is None:
                    self._w8_float = qw.float() * sw
                output = torch.nn.functional.linear(matrix.float(), self._w8_float)
                self.fprop_calls += 1
                self.a16_calls += 1
                self.forward_since_invalidation = True
                return output.bfloat16().reshape(*x.shape[:-1], 1024)
            qx, sx = quantize_per_row(matrix)
            output = int8_gemm(qx, sx, qw, sw, output_dtype=x.dtype, backend=self.recipe.backend)
            if bias is not None:
                output = (output.float() + bias.float()).to(x.dtype)
            self.recipe.record("fprop")
            self.recipe.record(self.recipe.backend + "_gemm")
            self.fprop_calls += 1
            self.native_gemm_calls += int(self.recipe.backend == "native")
            self.forward_since_invalidation = True
            return output.reshape(*x.shape[:-1], layer.weight.shape[0])


class INT8EmbeddingLinearMethod(UnquantizedEmbeddingMethod):
    """BF16 embedding lookup and INT8 output projection on a tied BF16 weight."""

    def __init__(self, recipe, cache_weights=True):
        INT8LinearMethod.__init__(self, recipe, cache_weights=cache_weights)

    apply = INT8LinearMethod.apply
    invalidate_weight_cache = INT8LinearMethod.invalidate_weight_cache
