"""W4A4 QAT: E2M1 / 32-element E8M0 blocks, with high precision STE backward.

Scale selection is the OCP v1.0 section 6.3 example (max exponent minus 2),
also used by microsoft/microxcaling's max-shared-exponent implementation.
Payload conversion saturates and rounds ties to the even E2M1 encoding.
No global FP32 scale, NVFP4 scale, Hadamard transform, or FP4 gradient cast.
BF16 stores decoded MXFP4 operands exactly for this simulation on A100.
"""

from collections import Counter
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from slime_plugins.nvfp4_sim.recipe import round_e2m1

BLOCK = 32


@dataclass
class MXFP4Tensor:
    values: torch.Tensor
    scale_codes: torch.Tensor
    shape: tuple

    def dequantize(self):
        rows, width = self.shape
        scale = torch.exp2(self.scale_codes.float() - 127)
        result = self.values.float().reshape(rows, self.scale_codes.shape[1], BLOCK) * scale[..., None]
        return result.reshape(rows, self.values.shape[1])[:, :width]


@torch.no_grad()
def quantize(matrix):
    """Independent eager reference, with actual uint8 E8M0 scale encodings."""
    if matrix.ndim != 2 or matrix.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("MXFP4 requires a floating point matrix")
    if not torch.isfinite(matrix).all():
        raise ValueError("MXFP4 reference input must be finite")
    rows, width = matrix.shape
    padded_width = ((width + BLOCK - 1) // BLOCK) * BLOCK
    values = F.pad(matrix.float(), (0, padded_width - width))
    blocks = values.reshape(rows, padded_width // BLOCK, BLOCK)
    amax = blocks.abs().amax(-1)
    # frexp avoids log2 rounding across a power-of-two boundary for FP32 inputs.
    _, exponent = torch.frexp(amax)
    exponent = (exponent - 3).clamp(-127, 127)
    exponent = torch.where(amax == 0, torch.zeros_like(exponent), exponent)
    codes = (exponent + 127).to(torch.uint8)
    scale = torch.exp2(exponent.float())
    payload = round_e2m1(blocks / scale[..., None])
    return MXFP4Tensor(payload.reshape(rows, padded_width).bfloat16(), codes, (rows, width))


@torch.no_grad()
def fake_quantize(matrix):
    """QDQ along the last axis; fused CUDA implementation has the same values."""
    if matrix.ndim != 2 or matrix.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("MXFP4 requires a floating point matrix")
    if matrix.numel() == 0:
        return matrix.clone()
    if matrix.is_cuda:
        from .qdq_cuda import fake_quantize_cuda

        return fake_quantize_cuda(matrix)
    return quantize(matrix).dequantize().to(matrix.dtype)


def mm_fp32(left, right):
    """BF16 tensor-core operands, FP32 accumulation and FP32 result on CUDA."""
    if left.is_cuda and left.dtype == right.dtype == torch.bfloat16:
        return torch.mm(left, right, out_dtype=torch.float32)
    return left.float() @ right.float()


def arithmetic_settings():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


@dataclass
class MXFP4Recipe:
    counters: Counter = field(default_factory=Counter)

    def activation(self, x):
        self.counters["activation_mxfp4"] += 1
        return fake_quantize(x)

    def weight(self, w):
        self.counters["weight_mxfp4"] += 1
        return fake_quantize(w)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, recipe):
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError("MXFP4 QAT expects BF16 inputs and model Parameters")
        if weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
            raise ValueError("Invalid MXFP4 linear dimensions")
        matrix = x.reshape(-1, x.shape[-1])
        qx, qw = recipe.activation(matrix), recipe.weight(weight)
        result = mm_fp32(qx, qw.T)
        if bias is not None:
            result.add_(bias.float())
        ctx.save_for_backward(matrix, weight)
        ctx.recipe, ctx.input_shape, ctx.parameter = recipe, x.shape, weight
        ctx.bias_dtype = None if bias is None else bias.dtype
        recipe.counters["fprop"] += 1
        return result.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        g = grad_output.reshape(-1, grad_output.shape[-1]).bfloat16()
        recipe = ctx.recipe
        dx = dw = db = None
        # STE through forward QDQ: G is not quantized to FP4. Recompute the
        # exact forward operand orientation, rather than recasting W.T in MXFP4.
        if ctx.needs_input_grad[0]:
            dx = mm_fp32(g, recipe.weight(weight)).to(x.dtype).reshape(ctx.input_shape)
            recipe.counters["dgrad_bf16"] += 1
        if ctx.needs_input_grad[1]:
            dw = mm_fp32(g.T, recipe.activation(x))
            recipe.counters["wgrad_fp32"] += 1
            parameter = ctx.parameter
            if hasattr(parameter, "main_grad") and hasattr(parameter, "grad_added_to_main_grad"):
                parameter.main_grad.add_(dw)
                parameter.grad_added_to_main_grad = True
                dw = torch.zeros_like(parameter)
            else:
                dw = dw.to(weight.dtype)
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            db = g.float().sum(0).to(ctx.bias_dtype)
        return dx, dw, db, None


def linear(x, weight, bias=None, *, recipe):
    return _Linear.apply(x, weight, bias, recipe)
