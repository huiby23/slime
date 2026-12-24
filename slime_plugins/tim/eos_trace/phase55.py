"""Fixed-prefix diagnostic isolated from both evaluation and policy sampling."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import MODEL_STOP_IDS
from ..fixed_noise.eval import _write_mode


@lru_cache(maxsize=1)
def panel():
    rows = json.loads(Path(__file__).with_suffix(".json").read_text())
    index = {r["req"]: r for r in rows}
    if len(index) != 128 or len(rows) != 128:
        raise ValueError("Invalid Phase 5.3 panel")
    return index


def marker(r):
    return [*MODEL_STOP_IDS, r["req"], r["target"]]


def force(forward, sampler, output, info, return_logprob, top_nums, markers, positions):
    """Only four-ID diagnostic requests can enter this function. No shared RNG."""
    import torch

    logits = output.next_token_logits
    ids = []
    for tag, pos in zip(markers, positions.reshape(-1).tolist(), strict=True):
        spec = panel()[tag[2]]
        offset = pos + 1 - len(spec["prompt"])
        if tag != marker(spec) or not 0 <= offset < len(spec["ids"]):
            raise ValueError("Unexpected fixed-prefix request")
        ids.append(spec["ids"][offset])
    fixed = torch.tensor(ids, device=logits.device)
    lp = logits.gather(1, fixed[:, None]).flatten() - logits.logsumexp(-1)
    tokens = forward(sampler, output, info, return_logprob, top_nums, markers, positions)
    tokens.copy_(fixed)
    output.next_token_logprobs.copy_(lp)
    return tokens


def draw(url, row):
    import requests

    sampling = dict(temperature=1., top_k=-1, top_p=1., max_new_tokens=len(row["ids"]),
                    no_stop_trim=True, sampling_seed=row["seed"], ignore_eos=True,
                    skip_special_tokens=False, spaces_between_special_tokens=False)
    reply = requests.post(url, json=dict(input_ids=row["prompt"], sampling_params=sampling,
                          return_logprob=True, logprob_start_len=-1, token_ids_logprob=marker(row)), timeout=1200)
    reply.raise_for_status()
    meta = reply.json()["meta_info"]
    if [t[1] for t in meta["output_token_logprobs"]] != row["ids"]:
        raise ValueError("Fixed prefix changed")
    selected = meta["output_token_ids_logprobs"]
    result = dict(version=meta.get("weight_version"))
    for key, idx in (("stop", 0), ("mid", 3)):
        items = selected[row[key]]
        if [t[1] for t in items] != marker(row):
            raise ValueError("Diagnostic token misalignment")
        result[key] = math.exp(items[idx][0])
        result[key + "_backup"] = math.exp(items[1][0])
    return result


def collect(args, rollout_id, control, *, offline=False):
    if not (args.sglang_disable_radix_cache and args.sglang_enable_deterministic_inference):
        raise ValueError("Panel requires deterministic inference without a shared prefix cache")
    step = 0 if rollout_id == 0 else rollout_id + 1
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    specs = list(panel().values())
    data = [dict(req=r["req"], target=r["target"], mid=r["mid"], stop=r["stop"]) for r in specs]
    try:
        with ThreadPoolExecutor(max_workers=32) as executor:
            for label, mode in (("clean", "clean"), ("native", "native"), ("a16", "int8")):
                _write_mode(control, mode, rollout_id)
                for start in range(0, len(specs), 32):
                    group = specs[start:start+32]
                    jobs = [executor.submit(draw, url, row) for row in group]
                    for i, job in enumerate(jobs, start):
                        data[i][label] = job.result()
    finally:
        _write_mode(control, "int8", rollout_id)
    modes = ("clean", "native", "a16")
    versions = {str(row[m]["version"]) for row in data for m in modes}
    if len(versions) != 1 or (not offline and versions != {str(step + 1)}):
        raise ValueError(f"Panel weight version mismatch at step {step}: {versions}")
    means = {m: sum(row[m]["stop"] for row in data)/len(data) for m in modes}
    report = dict(step=step, stop_probability=means, recovery_pp=100*(means["a16"]-means["native"]),
                  positive=sum(row["a16"]["stop"] > row["native"]["stop"] for row in data))
    if step == 0:
        report["max_abs_error"] = {m:max(abs(row[m][k] - spec["ref"][m][j])
            for row, spec in zip(data, specs, strict=True) for j,k in enumerate(("mid", "stop"))) for m in modes}
    folder = control.parent / "panel"
    folder.mkdir(exist_ok=True)
    path = folder / f"step-{step:04d}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(**report, rows=data), allow_nan=False)+"\n")
    tmp.replace(path)
    if step == 0 and max(report["max_abs_error"].values()) > 1e-4:
        raise ValueError(f"Phase 5.3 anchor mismatch: {report}")
    return report
