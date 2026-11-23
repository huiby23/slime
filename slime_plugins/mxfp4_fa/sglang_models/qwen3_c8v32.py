"""Qwen3-4B rollout with MXFP4 projections, MXFP8 Cube and FP32 Vector."""

from ..operands import MXFP8Operands
from .qwen3 import MXFP4W4A4C4V16Qwen3ForCausalLM


class MXFP4W4A4C8V32Qwen3ForCausalLM(MXFP4W4A4C4V16Qwen3ForCausalLM):
    operands = MXFP8Operands


EntryClass = MXFP4W4A4C8V32Qwen3ForCausalLM
