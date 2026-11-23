"""Fused software E2M1/E8M0 QDQ; no native FP4 instructions or host sync."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _qdq(
    X,
    Y,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE0: tl.constexpr,
    STRIDE1: tl.constexpr,
    GROUPS: tl.constexpr,
):
    groups_per_row: tl.constexpr = triton.cdiv(WIDTH, 32)
    group = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    row = group // groups_per_row
    col = (group % groups_per_row)[:, None] * 32 + tl.arange(0, 32)[None, :]
    valid = (row[:, None] < ROWS) & (col < WIDTH)
    x = tl.load(X + row[:, None] * STRIDE0 + col * STRIDE1, valid, 0).to(tl.float32)
    magnitude = tl.abs(x)
    bad = tl.sum(((magnitude == float("inf")) | (x != x)).to(tl.int32), 1) != 0
    maximum = tl.max(magnitude, 1)
    exponent = ((maximum.to(tl.int32, bitcast=True) >> 23) & 255) - 127 - 2
    exponent = tl.maximum(-127, tl.minimum(127, exponent))
    exponent = tl.where(maximum == 0, 0, exponent)
    # ldexp avoids reciprocal overflow for the smallest E8M0 scales.
    magnitude_bits = magnitude.to(tl.int32, bitcast=True)
    subnormal = (magnitude_bits & 2139095040) == 0
    subnormal_scaled = libdevice.ldexp((magnitude_bits & 8388607).to(tl.float32), -149 - exponent[:, None])
    scaled = tl.where(subnormal, subnormal_scaled, libdevice.ldexp(magnitude, -exponent[:, None]))
    payload = tl.where(
        scaled > 5.0,
        6.0,
        tl.where(
            scaled >= 3.5,
            4.0,
            tl.where(
                scaled > 2.5,
                3.0,
                tl.where(
                    scaled >= 1.75,
                    2.0,
                    tl.where(scaled > 1.25, 1.5, tl.where(scaled >= 0.75, 1.0, tl.where(scaled > 0.25, 0.5, 0.0))),
                ),
            ),
        ),
    )
    result = libdevice.ldexp(payload, exponent[:, None])
    # CUDA libdevice may flush denormal arguments/results. E2M1 half-units
    # allow constructing these exact subnormal decoded values as integer bits.
    small_output = ((exponent[:, None] == -127) & (payload < 2.0)) | (
        (exponent[:, None] == -126) & (payload < 1.0)
    )
    shift = tl.maximum(0, tl.minimum(23, exponent[:, None] + 148))
    subnormal_bits = (payload * 2.0).to(tl.int32) << shift
    result = tl.where(small_output, subnormal_bits.to(tl.float32, bitcast=True), result)
    result = (result.to(tl.int32, bitcast=True) | (x.to(tl.int32, bitcast=True) & -2147483648)).to(
        tl.float32, bitcast=True
    )
    result = tl.where(bad[:, None], float("nan"), result)
    tl.store(Y + row[:, None] * WIDTH + col, result, valid)


def fake_quantize_cuda(matrix):
    rows, width = matrix.shape
    result = torch.empty((rows, width), dtype=matrix.dtype, device=matrix.device)
    if not result.numel():
        return result
    groups = rows * triton.cdiv(width, 32)
    with torch.cuda.device(matrix.device):
        _qdq[(triton.cdiv(groups, 32),)](
            matrix,
            result,
            rows,
            width,
            matrix.stride(0),
            matrix.stride(1),
            32,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return result
