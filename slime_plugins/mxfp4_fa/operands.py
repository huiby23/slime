"""MXFP4 on the contraction axis of QK and PV; shared BF16 vector boundaries."""

import torch

from .recipe import BLOCK, fake_quantize


class _QuantizeRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return fake_quantize(x.reshape(-1, x.size(-1))).reshape_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class MXFP4Operands:
    block = BLOCK
    rows = staticmethod(_QuantizeRows.apply)

    @staticmethod
    def values(slabs):
        # [..., 32 logical keys, features]; each V feature has its own scale.
        return _QuantizeRows.apply(slabs.transpose(-1, -2)).transpose(-1, -2)
