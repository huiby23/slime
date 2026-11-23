"""Operand and Vector policies for the W4A4 attention variants."""

import torch
import torch.nn.functional as F

from slime_plugins.nvfp4_fa.attention import bf
from slime_plugins.nvfp4_sim.recipe import round_e4m3

from .recipe import BLOCK, fake_quantize


class _QuantizeRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return fake_quantize(x.reshape(-1, x.size(-1))).reshape_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class _MXFP8Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # A100 W16A16C8V32 uses the max-exponent E8M0 rule for each 32 values.
        width = x.size(-1)
        groups = F.pad(x.float(), (0, -width % BLOCK)).unflatten(-1, (-1, BLOCK))
        peaks = groups.abs().amax(-1, keepdim=True)
        _, exponents = torch.frexp(peaks)
        scales = torch.ldexp(torch.ones_like(peaks), (exponents - 9).clamp(-127, 127))
        scales = torch.where(peaks == 0, 1.0, scales)
        scaled = groups / scales
        payload = torch.copysign(round_e4m3(scaled.abs()), scaled)
        return (payload * scales).flatten(-2)[..., :width]

    @staticmethod
    def backward(ctx, grad):
        return grad


class _MXOperands:
    block = BLOCK

    @classmethod
    def values(cls, slabs):
        # Group each V feature along logical key positions.
        return cls.rows(slabs.transpose(-1, -2)).transpose(-1, -2)


class MXFP4Operands(_MXOperands):
    rows = staticmethod(_QuantizeRows.apply)
    vector = staticmethod(bf)


class MXFP8Operands(_MXOperands):
    rows = staticmethod(_MXFP8Rows.apply)
    vector = staticmethod(torch.Tensor.float)
