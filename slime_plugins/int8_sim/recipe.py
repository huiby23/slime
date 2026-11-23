"""Explicit W8A8 recipe for all three linear GEMMs.

Weights, activations and backward operands use independent symmetric per-row
scales, signed payloads in [-127, 127], and ties-to-even rounding. Forward rows
are individual tokens, so quantization never depends on future tokens.

The CUDA backend calls SGLang's INT8 x INT8 / INT32-accumulating kernel. It never
silently substitutes a floating-point GEMM. ``reference`` is an explicit CPU
test backend, not the experiment's CUDA execution path.
"""

from collections import Counter
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


@torch.no_grad()
def quantize_per_row(tensor):
    """Return contiguous INT8 payload and contiguous FP32 scale [rows, 1]."""
    if tensor.ndim != 2 or tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("INT8 quantization requires a two-dimensional floating-point matrix")
    values = tensor.float()
    if values.shape[0] == 0 or values.shape[1] == 0:
        return values.to(torch.int8).contiguous(), values.new_ones((values.shape[0], 1))
    amax = values.abs().amax(dim=1, keepdim=True)
    # Preserve zero exactly and avoid division by a subnormal encode scale.
    scale = (amax / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.where(amax == 0, torch.ones_like(scale), scale)
    payload = torch.round(values / scale).clamp(-127, 127).to(torch.int8)
    return payload.contiguous(), scale.contiguous()


@torch.no_grad()
def int8_gemm(a_q, a_scale, b_q, b_scale, *, output_dtype=torch.bfloat16, backend="native"):
    """Compute (Aq @ Bq.T) * As * Bs.T; B is supplied in row-major form.

    Only native CUDA dispatch transposes B into the column-major layout required
    by the kernel. Padding is zero in the integer domain and never changes amax.
    """
    if backend not in ("native", "reference"):
        raise ValueError("Unknown INT8 GEMM backend: " + str(backend))
    if a_q.ndim != 2 or b_q.ndim != 2 or a_q.dtype != torch.int8 or b_q.dtype != torch.int8:
        raise ValueError("INT8 GEMM operands must be two-dimensional INT8 payloads")
    if a_q.device != b_q.device or a_q.shape[1] != b_q.shape[1]:
        raise ValueError("INT8 GEMM operand devices/reduction dimensions differ")
    m, k = a_q.shape
    n = b_q.shape[0]
    if a_scale.shape != (m, 1) or b_scale.shape != (n, 1):
        raise ValueError("INT8 GEMM scales must have shapes [M,1] and [N,1]")
    if any(s.dtype != torch.float32 or s.device != a_q.device for s in (a_scale, b_scale)):
        raise ValueError("INT8 GEMM scales must be FP32 on the operand device")
    if backend == "native" and a_q.device.type != "cuda":
        raise RuntimeError("The native INT8 GEMM requires CUDA; choose reference explicitly for CPU tests")
    if backend == "reference" and a_q.device.type != "cpu":
        raise RuntimeError("The explicit INT8 reference backend is restricted to CPU")
    if backend == "native" and output_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("The native INT8 kernel supports FP16/BF16 outputs")
    if m == 0 or n == 0 or k == 0:
        return torch.zeros((m, n), dtype=output_dtype, device=a_q.device)
    if backend == "reference":
        # Small CPU reference matrices accumulate integer products exactly in
        # FP64, then follow the kernel's FP32 rescaling and output conversion.
        accumulated = (a_q.double() @ b_q.double().T).float()
        return (accumulated * a_scale * b_scale.T).to(output_dtype)
    from sgl_kernel import int8_scaled_mm

    pad_k, pad_n = (-k) % 16, (-n) % 8
    left = F.pad(a_q, (0, pad_k)).contiguous() if pad_k else a_q.contiguous()
    right = F.pad(b_q, (0, pad_k, 0, pad_n)).contiguous() if pad_k or pad_n else b_q.contiguous()
    scales_b = F.pad(b_scale, (0, 0, 0, pad_n), value=1.0) if pad_n else b_scale
    output = int8_scaled_mm(left, right.T, a_scale.contiguous(), scales_b.contiguous(), output_dtype)
    return output[:, :n].contiguous() if pad_n else output


@dataclass
class INT8Recipe:
    backend: str = "native"
    counters: Counter = field(default_factory=Counter)

    def __post_init__(self):
        if self.backend not in ("native", "reference"):
            raise ValueError("Unknown INT8 GEMM backend: " + str(self.backend))

    def record(self, path, **kwargs):
        self.counters[path] += 1


def _gemm(left, right, recipe, path, output_dtype):
    a_q, a_scale = quantize_per_row(left)
    b_q, b_scale = quantize_per_row(right)
    output = int8_gemm(a_q, a_scale, b_q, b_scale, output_dtype=output_dtype, backend=recipe.backend)
    recipe.record(path)
    recipe.record(recipe.backend + "_gemm")
    return output


class _INT8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, recipe):
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError("The training recipe requires BF16 parameters and activations")
        if weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
            raise ValueError("Linear dimensions differ")
        matrix = x.reshape(-1, x.shape[-1])
        output = _gemm(matrix, weight, recipe, "fprop", x.dtype)
        if bias is not None:
            output = (output.float() + bias.float()).to(x.dtype)
        ctx.recipe, ctx.input_shape = recipe, x.shape
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.save_for_backward(matrix, weight)
        return output.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        matrix, weight = ctx.saved_tensors
        gradient = grad_output.reshape(-1, grad_output.shape[-1]).to(torch.bfloat16)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = _gemm(gradient, weight.T.contiguous(), ctx.recipe, "dgrad", matrix.dtype).reshape(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            dw = _gemm(gradient.T.contiguous(), matrix.T.contiguous(), ctx.recipe, "wgrad", weight.dtype)
        if ctx.needs_input_grad[2]:
            db = gradient.float().sum(0).to(ctx.bias_dtype)
        return dx, dw, db, None


def int8_linear(x, weight, bias=None, *, recipe=None):
    return _INT8Linear.apply(x, weight, bias, recipe if recipe is not None else INT8Recipe())
