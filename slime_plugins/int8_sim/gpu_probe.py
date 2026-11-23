"""Validate native INT8 training GEMMs on one explicitly exposed CUDA GPU.

Run with ``python -m slime_plugins.int8_sim.gpu_probe --output REPORT.json``.
This probe fails on a CPU-only environment, even if CUDA_VISIBLE_DEVICES=0.
It is a numerical/runtime probe, not a throughput benchmark or RL experiment.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import torch

from .recipe import INT8Recipe, int8_gemm, int8_linear, quantize_per_row


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _indices(length, extras=()):
    return sorted({index for index in (0, 1, 2, length // 3, length // 2, length - 2, length - 1, *extras)
                   if 0 <= index < length})


def _bf16_spacing(value):
    # BF16 has seven fraction bits; its subnormal spacing is 2**-133.
    exponent = torch.floor(torch.log2(value.float().abs().clamp_min(2.0**-126)))
    return torch.pow(2.0, exponent - 7).clamp_min(2.0**-133)


def _sample_reference(a_q, a_scale, b_q, b_scale, rows, columns):
    """Independent CPU INT64 dot products; do not invoke the recipe GEMM."""
    a = a_q.index_select(0, torch.tensor(rows, device=a_q.device)).to(device="cpu", dtype=torch.int64)
    b = b_q.index_select(0, torch.tensor(columns, device=b_q.device)).to(device="cpu", dtype=torch.int64)
    sa = a_scale.index_select(0, torch.tensor(rows, device=a_scale.device)).float().cpu()
    sb = b_scale.index_select(0, torch.tensor(columns, device=b_scale.device)).float().cpu()
    integer_dot = a @ b.T
    maximum = int(integer_dot.abs().max()) if integer_dot.numel() else 0
    if maximum > torch.iinfo(torch.int32).max:
        raise RuntimeError("Sampled integer reference exceeds the native INT32 accumulator range")
    result = (integer_dot.float() * sa * sb.T).to(torch.bfloat16)
    return result, maximum


def _sample_output(output, rows, columns):
    return output.index_select(0, torch.tensor(rows, device=output.device)).index_select(
        1, torch.tensor(columns, device=output.device)
    ).cpu()


def _compare_bf16(actual, expected):
    if actual.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16:
        raise RuntimeError("Probe comparison requires BF16 outputs")
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        raise RuntimeError("Nonfinite result in native/reference comparison")
    error = (actual.float() - expected.float()).abs()
    ulps = error / _bf16_spacing(expected)
    maximum = float(ulps.max()) if ulps.numel() else 0.0
    # Integer accumulation is exact for sampled, non-overflowing inputs. The
    # CUDA epilogue may order FP32 scale multiplications differently, allowing
    # an adjacent BF16 value at a rounding boundary, but no larger deviation.
    if maximum > 1.01:
        raise RuntimeError("Native INT8 result exceeds one BF16 ULP: %.6g" % maximum)
    return dict(max_abs_error=float(error.max()) if error.numel() else 0.0,
                max_error_bf16_ulps=maximum, allowed_bf16_ulps=1.0,
                comparison_elements=actual.numel())


class _NativeCalls:
    def __init__(self, original):
        self.original = original
        self.calls = []

    def __call__(self, a, b, sa, sb, dtype, bias=None):
        if not (a.is_cuda and b.is_cuda and a.dtype == b.dtype == torch.int8):
            raise RuntimeError("Native kernel did not receive CUDA INT8 operands")
        if sa.dtype != torch.float32 or sb.dtype != torch.float32 or not sa.is_cuda or not sb.is_cuda:
            raise RuntimeError("Native kernel did not receive CUDA FP32 scales")
        if a.stride(1) != 1 or b.stride(0) != 1 or a.shape[1] % 16 or b.shape[1] % 8:
            raise RuntimeError("Native kernel layout/alignment contract was violated")
        value = self.original(a, b, sa, sb, dtype, bias=bias)
        if not value.is_cuda or value.dtype != torch.bfloat16:
            raise RuntimeError("Native INT8 kernel did not return CUDA BF16 output")
        self.calls.append(dict(a_shape=list(a.shape), b_shape=list(b.shape), a_dtype=str(a.dtype),
                               b_dtype=str(b.dtype), a_stride=list(a.stride()), b_stride=list(b.stride()),
                               scale_dtype=str(sa.dtype), output_dtype=str(value.dtype)))
        return value


def _matrix_case(name, left, right, native_calls):
    torch.cuda.synchronize()
    began = time.perf_counter()
    a, sa = quantize_per_row(left)
    b, sb = quantize_per_row(right)
    torch.cuda.synchronize()
    quantized_at = time.perf_counter()
    if not (a.is_cuda and b.is_cuda and a.dtype == b.dtype == torch.int8):
        raise RuntimeError("Quantization did not produce CUDA INT8 payloads")
    ranges = [int(a.min()), int(a.max()), int(b.min()), int(b.max())]
    if min(ranges) < -127 or max(ranges) > 127:
        raise RuntimeError("Payload exceeds the declared symmetric INT8 range")
    if not bool(torch.isfinite(sa).all() and torch.isfinite(sb).all() and (sa > 0).all() and (sb > 0).all()):
        raise RuntimeError("Nonfinite/nonpositive quantization scale")
    before = len(native_calls.calls)
    torch.cuda.synchronize()
    kernel_started = time.perf_counter()
    output = int8_gemm(a, sa, b, sb, backend="native")
    torch.cuda.synchronize()
    kernel_finished = time.perf_counter()
    if len(native_calls.calls) - before != 1:
        raise RuntimeError("Native GEMM was not executed exactly once; fallback is not permitted")
    if output.shape != (left.shape[0], right.shape[0]) or not bool(torch.isfinite(output).all()):
        raise RuntimeError("Native result has incorrect shape or nonfinite elements")
    # The small unaligned case is compared in full. Real projection matrices
    # sample edge/interior rows and columns without a huge CPU reference GEMM.
    rows = list(range(left.shape[0])) if name == "padding" else _indices(left.shape[0])
    columns = list(range(right.shape[0])) if name == "padding" else _indices(right.shape[0])
    expected, maximum = _sample_reference(a, sa, b, sb, rows, columns)
    metrics = _compare_bf16(_sample_output(output, rows, columns), expected)
    return dict(name=name, left_shape=list(left.shape), right_shape=list(right.shape), output_shape=list(output.shape),
                native_kernel_calls=1, native_call=native_calls.calls[-1], payload_range=ranges,
                quantization_seconds=quantized_at - began, native_gemm_seconds=kernel_finished - kernel_started,
                total_case_seconds=time.perf_counter() - began, sampled_rows=rows, sampled_columns=columns,
                sampled_max_abs_int64_accumulator=maximum, all_output_finite=True, comparison=metrics)


def _append_matrix_case(report, name, left, right, native_calls):
    record = dict(name=name, passed=False, left_shape=list(left.shape), right_shape=list(right.shape))
    report['cases'].append(record)
    record.update(_matrix_case(name, left, right, native_calls))
    record['passed'] = True


def _autograd_head_case(native_calls):
    torch.cuda.synchronize()
    began = time.perf_counter()
    embedding = torch.nn.Embedding(151936, 1024, dtype=torch.bfloat16, device="cuda")
    token_ids = torch.tensor([1, 3, 5], device="cuda")
    residual = torch.randn(3, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    inputs = embedding(token_ids) + residual
    gradient = torch.randn(3, 151936, device="cuda", dtype=torch.bfloat16)
    recipe = INT8Recipe(backend="native")
    weight_identity = id(embedding.weight)
    before = len(native_calls.calls)
    output = int8_linear(inputs, embedding.weight, recipe=recipe)
    output.backward(gradient)
    torch.cuda.synchronize()
    if id(embedding.weight) != weight_identity or output.shape != (3, 151936):
        raise RuntimeError("Native head changed tied parameter identity or output shape")
    if dict(recipe.counters) != dict(fprop=1, dgrad=1, wgrad=1, native_gemm=3):
        raise RuntimeError("Custom autograd did not execute each native GEMM: " + str(recipe.counters))
    if len(native_calls.calls) - before != 3:
        raise RuntimeError("Custom autograd native kernel count differs from its counters")
    if not all(bool(torch.isfinite(value).all()) for value in (output, residual.grad, embedding.weight.grad)):
        raise RuntimeError("Nonfinite native head forward/backward result")
    checks = {}
    a, sa = quantize_per_row(inputs.detach())
    b, sb = quantize_per_row(embedding.weight.detach())
    rows, columns = _indices(3), _indices(151936)
    expected, _ = _sample_reference(a, sa, b, sb, rows, columns)
    checks["fprop"] = _compare_bf16(_sample_output(output, rows, columns), expected)
    del a, sa, b, sb
    a, sa = quantize_per_row(gradient)
    b, sb = quantize_per_row(embedding.weight.detach().T.contiguous())
    rows, columns = _indices(3), _indices(1024)
    expected, _ = _sample_reference(a, sa, b, sb, rows, columns)
    checks["dgrad"] = _compare_bf16(_sample_output(residual.grad, rows, columns), expected)
    del a, sa, b, sb
    a, sa = quantize_per_row(gradient.T.contiguous())
    b, sb = quantize_per_row(inputs.detach().T.contiguous())
    rows, columns = _indices(151936, extras=(1, 3, 5)), _indices(1024)
    expected, _ = _sample_reference(a, sa, b, sb, rows, columns)
    # The same BF16 parameter is also used by embedding lookup. Add its native
    # lookup gradient only for the three selected token rows, after independently
    # checking dgrad above. Other rows contain only the INT8 head weight gradient.
    for position, token in enumerate([1, 3, 5]):
        if token in rows:
            expected[rows.index(token)] += residual.grad[position, columns].detach().cpu()
    checks["wgrad_plus_tied_embedding_lookup"] = _compare_bf16(
        _sample_output(embedding.weight.grad, rows, columns), expected
    )
    return dict(name="complete_tied_lm_head_autograd", input_shape=[3, 1024], weight_shape=[151936, 1024],
                output_shape=[3, 151936], actual_native_kernel_calls=3, counters=dict(recipe.counters),
                native_calls=native_calls.calls[before:],
                parameter_storage=str(embedding.weight.dtype), same_tied_parameter_identity=True,
                embedding_lookup_dtype=str(inputs.dtype), all_outputs_and_gradients_finite=True,
                total_case_seconds=time.perf_counter() - began, comparisons=checks)


def run_probe(report):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable; CUDA_VISIBLE_DEVICES=%r does not enable GPU access in a CPU-only environment"
                           % os.environ.get("CUDA_VISIBLE_DEVICES"))
    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    if capability < (7, 5):
        raise RuntimeError("Native SGLang INT8 GEMM requires compute capability >= 7.5")
    import sgl_kernel

    report.update(gpu=dict(logical_device=0, name=torch.cuda.get_device_name(0), capability=list(capability),
                           total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                           cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")),
                  versions=dict(torch=torch.__version__, torch_cuda=torch.version.cuda,
                                sglang=_version("sglang"), sgl_kernel=_version("sgl-kernel")),
                  native_kernel="sgl_kernel.int8_scaled_mm", native_fallback_allowed=False)
    torch.manual_seed(20261110)
    torch.cuda.reset_peak_memory_stats()
    native_calls = _NativeCalls(sgl_kernel.int8_scaled_mm)
    with patch.object(sgl_kernel, "int8_scaled_mm", native_calls):
        _append_matrix_case(report, "padding", torch.randn(1, 17, device="cuda", dtype=torch.bfloat16),
                            torch.randn(9, 17, device="cuda", dtype=torch.bfloat16), native_calls)
        operations = Counter()
        for name, outputs, inputs in [("qkv", 4096, 1024), ("mlp_gate_up", 6144, 1024),
                                     ("mlp_down", 1024, 3072), ("lm_head", 151936, 1024)]:
            x = torch.randn(33, inputs, device="cuda", dtype=torch.bfloat16)
            weight = torch.randn(outputs, inputs, device="cuda", dtype=torch.bfloat16)
            g = torch.randn(33, outputs, device="cuda", dtype=torch.bfloat16)
            for operation, left, right in [("fprop", x, weight), ("dgrad", g, weight.T.contiguous()),
                                           ("wgrad", g.T.contiguous(), x.T.contiguous())]:
                _append_matrix_case(report, name + "/" + operation, left, right, native_calls)
                operations[operation] += 1
            del x, weight, g, left, right
        report["custom_autograd"] = _autograd_head_case(native_calls)
        report["projection_operation_counts"] = dict(operations)
    report.update(actual_native_kernel_calls=len(native_calls.calls), expected_native_kernel_calls=16,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  integer_reference="Independent sampled CPU INT64 dot, FP32 scale products, BF16 output; small padding case checked in full",
                  tolerance="At most one BF16 ULP; different FP32 epilogue scale ordering may choose adjacent BF16 rounding")
    if len(native_calls.calls) != 16 or dict(operations) != dict(fprop=4, dgrad=4, wgrad=4):
        raise RuntimeError("Native projection coverage is incomplete")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = dict(passed=False, started_at_utc=datetime.now(timezone.utc).isoformat(), cases=[],
                  scope="Numerical GPU execution probe only; not an RL completion or speedup claim")
    started = time.perf_counter()
    try:
        run_probe(report)
        report["passed"] = True
    except BaseException as error:
        report.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
    report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp." + str(os.getpid()))
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps(dict(passed=report["passed"], output=str(args.output), cases=len(report["cases"]),
                          error=report.get("error"), elapsed_seconds=report["elapsed_seconds"]), ensure_ascii=False), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
