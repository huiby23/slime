"""Independent, seeded clean probes on the synchronized, colocated SGLang engine."""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import requests

from slime_plugins.tim.fixed_noise.eval import _write_mode

from .common import BATCH, QUESTIONS, REPEATS, ROOT, digest, regions, vocabulary, write


@lru_cache(maxsize=1)
def panel(model):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    # Some GSM8K prompts contain a literal U+2028 inside the JSON string.
    with Path("/datasets/eval.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 512:
        raise ValueError("Unexpected validation panel")
    prompts = []
    for row in rows:
        prompt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok.encode(prompt, add_special_tokens=False)
        if not ids or len(ids) > 1024:
            raise ValueError("Probe prompt exceeds the context budget")
        prompts.append((digest(ids), ids))
    selected = sorted(prompts)[:QUESTIONS]
    if len({key for key, _ in selected}) != QUESTIONS:
        raise ValueError("Duplicate question in length panel")
    return selected


def draw(url, seed, key, prompt, vocab):
    params = dict(temperature=1., top_p=1., top_k=-1, sampling_seed=seed, max_new_tokens=1024,
                  no_stop_trim=True, skip_special_tokens=False, spaces_between_special_tokens=False)
    reply = requests.post(url, json=dict(input_ids=prompt, sampling_params=params, return_logprob=True),
                          timeout=1200)
    reply.raise_for_status()
    meta = reply.json()["meta_info"]
    pairs = meta["output_token_logprobs"]
    ids, logp = [p[1] for p in pairs], [p[0] for p in pairs]
    parts = regions(ids, vocab)
    if (len(ids) > 1024 or (not parts["eos"] and len(ids) != 1024)
            or not all(math.isfinite(x) for x in logp)):
        raise ValueError("Incomplete clean probe or invalid log probabilities")
    return dict(question=key, seed=seed, prompt=prompt, ids=ids, logp=logp,
                version=meta.get("weight_version"), **parts)


def collect(args, rollout_id):
    if not (args.sglang_disable_radix_cache and args.sglang_enable_deterministic_inference):
        raise ValueError("Length probes require deterministic inference with no shared KV cache")
    mode = os.environ["TIM_LENGTH_OBSERVATION"]
    control_name, restore = {"int8_sim": ("int8_sim_control_path", "int8"),
                             "fixed_noise": ("fixed_noise_control_path", "noisy")}[mode]
    control = Path(json.loads(args.sglang_json_model_override_args)[control_name])
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    prompts = panel(args.hf_checkpoint)
    vocab = vocabulary(args.hf_checkpoint)
    base = 1000000 + rollout_id * BATCH
    _write_mode(control, "clean", rollout_id)
    try:
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(draw, url, base + i * REPEATS + j, key, ids, vocab)
                       for i, (key, ids) in enumerate(prompts) for j in range(REPEATS)]
            rows = [f.result() for f in futures]
    finally:
        # No native training request starts until all outstanding clean requests have finished.
        _write_mode(control, restore, rollout_id)
    versions = {str(r["version"]) for r in rows}
    if len(rows) != BATCH or versions != {str(rollout_id + 1)}:
        raise ValueError(f"Stale clean probes at rollout {rollout_id}: {versions}")
    write(ROOT / f"probe-{rollout_id+1:04d}.json.gz", dict(step=rollout_id + 1, mode=mode, rows=rows))


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    from slime.rollout.sglang_rollout import generate_rollout as native

    if evaluation:
        raise ValueError("Evaluation uses the existing clean eval function")
    collect(args, rollout_id)
    output = native(args, rollout_id, data_source, evaluation=False)
    for group in output.samples:
        for sample in group if isinstance(group, list) else [group]:
            if list(map(str, sample.weight_versions)) != [str(rollout_id + 1)]:
                raise ValueError("Training and length-probe weights are out of sync")
    return output
