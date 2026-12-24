"""Atomic per-update archives keyed by sample ID, with portable NumPy arrays."""

import json
import os
from pathlib import Path

import numpy as np


def root(args):
    return Path(args.save).parent / "eos-trace"


def encode_json(record):
    return np.frombuffer(json.dumps(record, ensure_ascii=False, allow_nan=False).encode(), dtype=np.uint8)


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def append_json(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def evidence(output, expected_updates, expected_samples, *, require_curvature=False, require_stop_sc=False,
             require_top1_sc=False):
    if require_curvature:
        from .curvature import FIELDS

    folder = output / "eos-trace"
    expected = [folder / f"step-{step:04d}.npz" for step in range(1, expected_updates + 1)]
    files = sorted(folder.glob("step-*.npz"))
    if files != expected or any(folder.glob("sampler-*.npz")):
        return dict(passed=False, step_files=len(files), expected_updates=expected_updates)
    rows = [json.loads(line) for line in (folder / "evaluation.jsonl").read_text().splitlines()]
    positions = 0
    for step, path in enumerate(files, 1):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].tobytes())
            count = int(data["response_offsets"][-1])
            if (metadata["update"] != step or len(metadata["samples"]) != expected_samples
                    or data["eos_logp_q"].shape != (count,) or data["eos_logp_p"].shape != (count,)):
                return dict(passed=False, invalid_step=step)
            if require_curvature:
                if not metadata.get("curvature") or any(
                    field not in data or data[field].shape != (count,)
                    or data[field].dtype != np.dtype("<f4") or not np.isfinite(data[field]).all()
                    for field in FIELDS
                ):
                    return dict(passed=False, invalid_curvature_step=step)
                if not np.allclose(data["curvature_p_e"], np.exp(data["eos_logp_p"]), rtol=5e-5, atol=1e-37):
                    return dict(passed=False, curvature_center_mismatch_step=step)
            if arm := os.environ.get("TIM_PHASE55"):
                if (metadata.get("phase55") != arm or metadata.get("completed_updates") != step - 1
                        or any(key not in data or data[key].shape != (count,) or not np.isfinite(data[key]).all()
                               for key in ("backup_logp_p", "backup_logp_q", "stop_logp_p", "stop_logp_q",
                                           "advantage", "loss_mask", "native_logprob_ascent"))):
                    return dict(passed=False, invalid_phase55_step=step)
            if require_stop_sc or require_top1_sc:
                mode = "top1_sc" if require_top1_sc else "stop_sc"
                if metadata.get(mode, {}).get("strength") != 1. or any(
                    key not in data or data[key].shape != (count,) or not np.isfinite(data[key]).all()
                    for key in ("stop_logp_q", "stop_logp_p", "native_logprob_ascent", "loss_mask")
                ):
                    return dict(passed=False, invalid_stop_sc_step=step)
            if require_top1_sc:
                from .logit_cache import VOCAB_SIZE

                if any(key not in data or data[key].shape != (count,) or data[key].dtype != np.dtype("<i4")
                       or (data[key] < 0).any() or (data[key] >= VOCAB_SIZE).any()
                       for key in ("top1_token_ids", "train_top1_token_ids")):
                    return dict(passed=False, invalid_top1_ids_step=step)
                if any(key not in data or data[key].shape != (count,) or not np.isfinite(data[key]).all()
                       or (data[key] > 0).any() for key in ("top1_logp_q", "top1_logp_p")):
                    return dict(passed=False, invalid_top1_probabilities_step=step)
                if any("first_correct_box_end" not in sample for sample in metadata["samples"]):
                    return dict(passed=False, missing_box_alignment_step=step)
            positions += count
    passed = rows[-1]["completed_updates"] == expected_updates and (folder / "sampler-reference.json").is_file()
    report = dict(passed=passed, step_files=len(files), sampled_positions=positions)
    if arm := os.environ.get("TIM_PHASE55"):
        steps = [0, 3] if arm == "check" else list(range(0, 301, 25))
        checks = all((folder / f"eval-{k:04d}.npz").is_file() for k in steps)
        if arm == "a16":
            checks &= all((output / "panel" / f"step-{k:04d}.json").is_file() for k in steps)
        report.update(phase55=arm, paired_stops_verified=True, passed=passed and checks)
    if require_curvature:
        report.update(curvature_fields=list(FIELDS), curvature_positions=positions)
    if require_stop_sc or require_top1_sc:
        from . import MODEL_STOP_IDS

        filename = "top1-sc-steps.jsonl" if require_top1_sc else "stop-sc-steps.jsonl"
        summaries = [json.loads(line) for line in (folder / filename).read_text().splitlines()]
        reference = json.loads((folder / "sampler-reference.json").read_text())
        passed = (passed and [r["update"] for r in summaries] == list(range(1, expected_updates + 1))
                  and tuple(reference["stop_ids"]) == MODEL_STOP_IDS
                  and sum(r["positions"] for r in summaries) == positions
                  and all(r["max_residual"] <= 1e-12 for r in summaries))
        if require_top1_sc:
            passed = passed and all(r["top1_max_residual"] <= 1e-12 and r["top1_regions"] for r in summaries)
        report.update(passed=passed, stop_ids=MODEL_STOP_IDS,
                      **{"top1_sc_steps" if require_top1_sc else "stop_sc_steps": len(summaries)})
    return report
