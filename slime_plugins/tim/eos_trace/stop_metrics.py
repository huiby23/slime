"""Aggregate the Phase 4 stop-score trace using original answer box positions."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import MODEL_STOP_IDS
from .rollout import natural_stop

BOX = re.compile(rb"\\boxed\s*\{")


@lru_cache(maxsize=1)
def tokenizer_bytes(path):
    doc = json.loads(Path(path).read_text())
    assert doc["decoder"]["type"] == "ByteLevel" and doc["model"]["type"] == "BPE"
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    remaining = sorted(set(range(256)).difference(visible))
    codes = visible + list(range(256, 256 + len(remaining)))
    inverse = {chr(code): bytes([byte]) for code, byte in zip(codes, visible + remaining, strict=True)}
    strings = doc["model"]["vocab"]
    added = doc["added_tokens"]
    table = [b""] * (1 + max(max(strings.values()), max(t["id"] for t in added)))
    for string, index in strings.items():
        table[index] = b"".join(inverse[char] for char in string)
    for token in added:
        table[token["id"]] = token["content"].encode()
    return table


@lru_cache(maxsize=32768)
def box_correct(content, label):
    from slime.rollout.rm_hub.math_utils import extract_answer, grade_answer_mathd, grade_answer_sympy

    if "\\boxed{" in label:
        label = extract_answer(label)
    return grade_answer_mathd(content, label) or grade_answer_sympy(content, label)


def first_correct(ids, label, vocabulary):
    parts = [vocabulary[token] if token < len(vocabulary) else b"" for token in ids]
    text = b"".join(parts)
    for match in BOX.finditer(text):
        depth = 1
        for end in range(match.end(), len(text)):
            depth += (text[end] == 123) - (text[end] == 125)
            if depth == 0:
                content = text[match.end():end].decode(errors="replace")
                if box_correct(content, label):
                    return int(np.searchsorted(np.cumsum([len(part) for part in parts]), end + 1)) + 1
                break
    return None


def score_regions(p, q, action, a, mask, regions, action_name):
    g, d, centered = a * (action - p), a * (q - p), a * (action - q)
    residual = float(np.max(np.abs(g - d - centered)))
    if not np.isfinite(residual) or residual > 1e-12:
        raise ValueError("Score decomposition failed")
    values = np.stack((p, q, q - p, g, d, centered), axis=1)
    terms = ("p", "q", "q_minus_p", "g", "d", "g_minus_d")
    summaries = {}
    for name, region in regions.items():
        keep = mask & region
        count = int(keep.sum())
        means = values[keep].mean(0).tolist() if count else [None] * values.shape[1]
        summaries[name] = {"positions": count, action_name: int(action[keep].sum()),
                           **dict(zip(terms, means, strict=True))}
        for key, term in (("g", g), ("d", d), ("g_minus_d", centered)):
            summaries[name][key + "_sum"] = float(term[keep].sum())
    return residual, summaries


def annotate(args, data, metadata):
    vocabulary = tokenizer_bytes(str(Path(args.hf_checkpoint) / "tokenizer.json"))
    samples = metadata["samples"]
    n = int(data["response_offsets"][-1])
    regions = {name: np.zeros(n, dtype=bool) for name in (
        "before_correct", "never_correct", "box_1", "box_2_8", "box_9_16", "after_correct", "natural_stop",
    )}
    sampled = np.empty(n, dtype=np.int32)
    for i, row in enumerate(samples):
        lo, hi = map(int, data["response_offsets"][i:i + 2])
        end = int(data["token_offsets"][i + 1])
        answer = data["token_ids"][end - (hi - lo):end]
        sampled[lo:hi] = answer
        offset = first_correct(answer, str(row["label"]), vocabulary)
        row["first_correct_box_end"] = offset
        row["tokens_after_correct_box"] = hi - lo - offset if offset is not None else None
        if offset is None:
            regions["never_correct"][lo:hi] = True
        else:
            mark = lo + offset
            regions["before_correct"][lo:mark] = True
            regions["after_correct"][mark:hi] = True
            for name, start, stop in (("box_1", 0, 1), ("box_2_8", 1, 8), ("box_9_16", 8, 16)):
                regions[name][min(mark + start, hi):min(mark + stop, hi)] = True
        if natural_stop(row["finish"]):
            regions["natural_stop"][hi - 1] = True
    action_stop = np.isin(sampled, MODEL_STOP_IDS)
    mask = data["loss_mask"].astype(bool)
    assert np.all(action_stop[regions["natural_stop"]])
    p, q = (np.exp(data[key].astype(np.float64)) for key in ("stop_logp_p", "stop_logp_q"))
    a = data["native_logprob_ascent"].astype(np.float64)
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(q)) and np.all(a[~mask] == 0.)
    regions["all"] = mask
    regions["sampled_stop_token"] = action_stop
    regions["after_correct_continue"] = regions["after_correct"] & ~action_stop
    for name in ("box_1", "box_2_8", "box_9_16"):
        regions[name + "_continue"] = regions[name] & ~action_stop
    residual, summaries = score_regions(p, q, action_stop, a, mask, regions, "sampled_stop")
    correct = [r for r in samples if r["first_correct_box_end"] is not None]
    caps = [r for r in samples if r["finish"]["type"] == "length"]
    result = dict(update=metadata["update"], samples=len(samples), positions=n,
                correct_box_answers=len(correct), mean_first_correct_tokens=(
                    sum(r["first_correct_box_end"] for r in correct) / len(correct) if correct else None),
                mean_tokens_after_correct=(sum(r["tokens_after_correct_box"] for r in correct) / len(correct)
                                           if correct else None),
                capped_after_correct=sum(r["first_correct_box_end"] is not None for r in caps),
                capped_never_correct=sum(r["first_correct_box_end"] is None for r in caps),
                max_residual=residual, regions=summaries)
    if "top1_token_ids" in data:
        declared = data["top1_token_ids"]
        stop_target = np.isin(declared, MODEL_STOP_IDS)
        same_id = declared == data["train_top1_token_ids"]
        p, q = (np.exp(data[key].astype(np.float64)) for key in ("top1_logp_p", "top1_logp_q"))
        groups = dict(ordinary_top1=~stop_target, stop_top1=stop_target, same_top1=same_id,
                      different_top1=~same_id, train_prob_at_least_half=p >= .5)
        head_regions = {**regions, **groups}
        for name in ("before_correct", "after_correct", "natural_stop"):
            for group in ("ordinary_top1", "stop_top1"):
                head_regions[f"{name}_{group}"] = regions[name] & groups[group]
        head_residual, head = score_regions(p, q, sampled == declared, a, mask, head_regions, "sampled_top1")
        result.update(top1_max_residual=head_residual, top1_regions=head)
    return result
