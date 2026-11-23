"""Measure the served and train policies at identical token prefixes on one GPU."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import requests
import torch

ROOT = Path("/output/shadow")
MAIL = Path("/dev/shm/tim-shadow-queries")
pending = None


def digest(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()


def atom(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def capture_forward(result, args, kwargs):
    """Runs inside SGLang. Copy only explicitly requested, exact prefill rows."""
    control = MAIL / "requests.json"
    if not control.exists():
        return
    batch = kwargs.get("forward_batch") if "forward_batch" in kwargs else args[2]
    if not batch.forward_mode.is_extend():
        return
    lengths = batch.extend_seq_lens_cpu
    ids = kwargs.get("input_ids") if "input_ids" in kwargs else args[0]
    requests_by_hash = json.loads(control.read_text())
    if result.next_token_logits.shape[0] != len(lengths):
        raise RuntimeError("Unexpected probe logits row count")
    for i, tokens in enumerate(ids.split(list(lengths))):
        key = digest(tokens.cpu().tolist())
        if key in requests_by_hash:
            # Temporary full probabilities serve the independent reference draw
            # and tail calibration. Only sparse observations reach persistent disk.
            np.save(MAIL / (key + ".npy"), result.next_token_logits[i].detach().float().log_softmax(-1).cpu().numpy())


def positions(n):
    return sorted({min(n-1, (2*i+1)*n//8) for i in range(4)}) if n else []


def record_eval(args, rollout_id, clean, noisy):
    ROOT.mkdir(exist_ok=True)
    step = rollout_id+1 if rollout_id else 0
    samples = clean.data["gsm8k"]["samples"]
    if not (ROOT/"fixed.json").exists():
        fixed = []
        for s in samples[:32]:
            prompt = len(s.tokens)-s.response_length
            for t in positions(s.response_length):
                fixed.append(dict(tokens=s.tokens[:prompt+t], a=s.tokens[prompt+t], question=int(s.index), position=t))
        atom(ROOT/"fixed.json", fixed)
    atom(ROOT/"router.json", f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate")
    rows = []
    for c,n in zip(samples, noisy.data["gsm8k"]["samples"], strict=True):
        assert c.index == n.index and c.prompt == n.prompt
        rows.append(dict(question=c.index, clean=c.get_reward_value(args), noisy=n.get_reward_value(args),
                         clean_length=c.response_length, noisy_length=n.response_length))
    atom(ROOT/f"evaluation-{step:04d}.json", rows)


def read_q(panel):
    MAIL.mkdir(exist_ok=True)
    unique = {digest(row["tokens"]):row["tokens"] for row in panel}
    if not unique:
        return {}
    try:
        atom(MAIL/"requests.json", list(unique))
        items = list(unique.items())
        for start in range(0, len(items), 8):
            batch = items[start:start+8]
            reply = requests.post(json.loads((ROOT/"router.json").read_text()),
                                  json={"input_ids":[tokens for _,tokens in batch],
                                        "sampling_params":{"max_new_tokens":1,"temperature":0}},
                                  timeout=180)
            reply.raise_for_status()
        return {key:np.load(MAIL/(key+".npy")) for key in unique}
    finally:
        (MAIL/"requests.json").unlink(missing_ok=True)
        for key in unique:
            (MAIL/(key+".npy")).unlink(missing_ok=True)


@torch.no_grad()
def measure(args, model, panel, version):
    from slime.backends.megatron_utils.data import DataIterator, get_batch

    probs = read_q(panel)
    results = []
    for i,row in enumerate(panel):
        tokens = row["tokens"]
        key = digest(tokens)
        q = probs[key]
        if "b" not in row:
            tag = f"{key}:{row['question']}:{row['position']}:{version}"
            gen = np.random.default_rng(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little"))
            weights = np.exp(q.astype(np.float64))
            row["b"] = int(gen.choice(len(q),p=weights/weights.sum()))
        # Native packed BF16 forward, using the same padding and prefix as a training microbatch.
        data = dict(tokens=[torch.tensor(tokens,device="cuda")], total_lengths=[len(tokens)],
                    response_lengths=[1], loss_masks=[torch.ones(1,device="cuda",dtype=torch.int)])
        batch = get_batch(DataIterator(data, [[0]]),list(data),args.data_pad_size_multiplier,args.allgather_cp)
        logits = model(input_ids=batch["tokens"], position_ids=None, attention_mask=None,
                       labels=None, packed_seq_params=batch["packed_seq_params"], loss_mask=batch["full_loss_masks"])
        p = logits[0,len(tokens)-1,:len(q)].float().log_softmax(-1)
        ids = [row["a"],row["b"]]
        item = {k:v for k,v in row.items() if k != "tokens"}
        item.update(prefix=key, version=version, q=q[ids].tolist(), p=p[ids].cpu().tolist())
        if i < 8:
            q_tensor = torch.from_numpy(q).to(p.device)
            head = q_tensor.topk(128).indices
            mass = q_tensor.exp()
            rho = (1-mass[head].sum()).clamp_min(1e-8)/(1-p[head].exp().sum()).clamp_min(1e-8)
            estimate = rho*p.exp()
            estimate[head] = mass[head]
            item.update(kl_qp=float((mass*(q_tensor-p)).sum()), top128_tv=float((mass-estimate).abs().sum()/2))
        results.append(item)
    return results


def before_step(args, model, data, step):
    global pending
    fixed = json.loads((ROOT/"fixed.json").read_text())
    online = []
    rng = np.random.default_rng(20261110+step)
    for j in rng.choice(len(data["tokens"]), size=min(16,len(data["tokens"])), replace=False):
        tokens = data["tokens"][j].tolist()
        n = data["response_lengths"][j]
        idx = int(data["partition"][j])
        for t in positions(n):
            cut = len(tokens)-n+t
            online.append(dict(tokens=tokens[:cut], a=tokens[cut], position=t,
                question=digest(tokens[:len(tokens)-n]), sample=int(data["sample_indices"][j]),
                reward=float(data["raw_reward"][idx]), advantage=float(data["advantages"][j][t]),
                rollout_logp=float(data["rollout_log_probs"][j][t])))
    # Each fixed version is written once. The preceding endpoint is also
    # the start of the next step on this synchronous trajectory.
    if step == 0:
        atom(ROOT/"fixed-0000.json",measure(args,model,fixed,step))
        atom(ROOT/"fixed.json",fixed)
    before = measure(args,model,online,step)
    pending = (fixed,online,before)


def after_sync(actor, step):
    global pending
    fixed,online,before = pending
    model = actor.model[0]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        atom(ROOT/f"fixed-{step+1:04d}.json",measure(actor.args,model,fixed,step+1))
        after = measure(actor.args,model,online,step+1)
    for prior,post in zip(before,after,strict=True):
        residual = np.diff(np.subtract(post["q"],prior["q"])).item() - np.diff(np.subtract(post["p"],prior["p"])).item()
        post.update(before_q=prior["q"],before_p=prior["p"],reward_response=-post["reward"]*residual,
                    advantage_response=-post["advantage"]*residual)
    atom(ROOT/f"online-{step+1:04d}.json",after)
    pending = None
