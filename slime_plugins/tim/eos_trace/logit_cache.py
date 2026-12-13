"""Transient sampler-to-trainer transfer of one rollout's full FP32 logits."""

import os
import struct
from pathlib import Path

import numpy as np

from . import EOS_ID


VOCAB_SIZE = 151936
ROW_HEADER = struct.Struct("<ii")  # Position whose logits were read, then sampled token ID.


def enabled():
    return os.environ.get("TIM_EOS_TRACE_MODE") == "paired-curvature"


def marker(sample_id):
    if not isinstance(sample_id, int) or not 0 <= sample_id < VOCAB_SIZE or sample_id == EOS_ID:
        raise ValueError(f"Sample ID cannot be encoded in the selected-token channel: {sample_id!r}")
    return [EOS_ID, sample_id]


def root():
    return Path(os.environ["TIM_LOGIT_CACHE_ROOT"])


def sample_path(sample_id):
    return root() / f"sample-{marker(sample_id)[1]:07d}.bin"


def append(sample_id, position, token, logits):
    if logits.shape != (VOCAB_SIZE,) or logits.dtype != np.dtype("<f4") or not logits.flags.c_contiguous:
        raise ValueError("Sampler did not produce a contiguous full-vocabulary FP32 row")
    with sample_path(sample_id).open("ab") as stream:
        stream.write(ROW_HEADER.pack(position, token))
        stream.write(memoryview(logits))


def validate_batch(sample_ids):
    expected = {sample_path(sample_id) for sample_id in sample_ids}
    actual = set(root().glob("sample-*.bin"))
    if actual != expected:
        raise RuntimeError(f"Rollout logit cache has {len(actual - expected)} unexpected and {len(expected - actual)} missing samples")


def read(sample_id, prompt_length, sampled_tokens):
    path = sample_path(sample_id)
    dtype = np.dtype([("position", "<i4"), ("token", "<i4"), ("logits", "<f4", (VOCAB_SIZE,))])
    length = len(sampled_tokens)
    if path.stat().st_size != length * dtype.itemsize:
        raise ValueError(f"Wrong number of sampler rows for sample {sample_id}")
    rows = np.memmap(path, dtype=dtype, mode="r", shape=(length,))
    positions = np.arange(prompt_length - 1, prompt_length - 1 + length, dtype=np.int32)
    if not np.array_equal(rows["position"], positions) or not np.array_equal(rows["token"], sampled_tokens):
        raise ValueError(f"Sampler decision positions or tokens differ for sample {sample_id}")
    return rows
