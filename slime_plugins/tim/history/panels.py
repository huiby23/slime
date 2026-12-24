"""Prepare fixed token panels on CPU. No candidate scores or training data enter selection."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from ..length.common import OPEN, digest, read, regions, write


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen data changed: {path}")
    else:
        write(path, value)


def pack(pairs):
    by_group = Counter((q, k) for q, k, *_ in pairs)
    groups = Counter(q for q, k in by_group)
    nodes = defaultdict(list)
    for q, k, ids, x, y in pairs:
        if x == y or not ids:
            raise ValueError("Not a fork")
        nodes[q, tuple(ids)].append([x, y, 1 / (by_group[q, k] * groups[q])])
    if not nodes:
        raise ValueError("No valid forks")
    return dict(
        questions=sorted(groups),
        groups=len(by_group),
        pairs=len(pairs),
        nodes=[dict(q=q, ids=list(ids), terms=terms) for (q, ids), terms in sorted(nodes.items())],
    )


def prepare(run, root=Path("/data4/hby/experiments/20261218-gradient-path-adam")):
    from transformers import AutoTokenizer

    plan = read(run / "resolved-config.json")
    tok = AutoTokenizer.from_pretrained(plan["paths"]["model"], local_files_only=True)
    with open(plan["paths"]["evaluation"], encoding="utf-8") as f:
        validation = [json.loads(line) for line in f]
    rows = []
    for q, row in enumerate(validation):
        ids = tok.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        rows.append(dict(q=q, ids=ids, hash=digest(ids), label=row["label"]))
    selected = read(root / "prompts.json")
    by_ids = {tuple(row["ids"]): row["q"] for row in rows}
    mapping = {int(q): by_ids[tuple(item["prompt"])] for q, item in selected.items()}
    used = set(mapping.values())
    assert len(rows) == 512 and len(used) == 127 and len({r["hash"] for r in rows}) == 512
    assert all(str(rows[mapping[int(q)]]["label"]) == str(item["label"]) for q, item in selected.items())
    panel = {z["k"]: z for z in read(root / "panel.json") if z["stage"] == "P3"}
    with (root / "compare/reference.jsonl").open() as f:
        ref = {(z["k"], z["draw"]): z for z in map(json.loads, f)}
    with (root / "compare/scores-42XA-50.jsonl").open() as f:
        pre = {(z["k"], z["draw"]): z["pre"] for z in map(json.loads, f)}
    pairs = []
    with (root / "odds-pairs.csv").open() as f:
        for row in csv.DictReader(f):
            q, k, i, j, t, delta = (int(row[key]) for key in ("id", "k", "long", "short", "fork", "length_diff"))
            x, y = ref[k, i], ref[k, j]
            assert x["id"] == y["id"] == panel[k]["id"] == q and q in mapping
            assert pre[k, i] - pre[k, j] == delta > 0 and x["ids"][:t] == y["ids"][:t]
            q = mapping[q]
            ids = panel[k]["ids"] + x["ids"][:t]
            assert ids[: len(rows[q]["ids"])] == rows[q]["ids"]
            pairs.append((q, k, ids, x["ids"][t], y["ids"][t]))
    primary = pack(pairs)
    assert (len(primary["questions"]), primary["groups"], primary["pairs"], len(primary["nodes"])) == (
        44,
        54,
        4776,
        480,
    )
    ordered = sorted(rows, key=lambda r: r["hash"])
    external = [r["q"] for r in ordered if r["q"] not in used][:64]
    folder = run / "panels"
    freeze(folder / "primary.json", primary)
    freeze(
        folder / "prompts.json",
        dict(
            rows=rows,
            hby_to_eval={str(q): v for q, v in mapping.items()},
            external=external,
            probe=[r["q"] for r in ordered[:16]],
        ),
    )
    freeze(folder / "manifest.json", {k: fingerprint(folder / (k + ".json")) for k in ("primary", "prompts")})
    print("Verified 127 prompts, 44 questions, 54 groups, 4776 pairs, 480 nodes and 64 disjoint questions")


def first_correct(ids, vocab, label):
    # Strict numeric agreement at the first complete box. No credit for a later repair.
    from decimal import Decimal, InvalidOperation

    text = b"".join(vocab[i] for i in ids)
    for match in OPEN.finditer(text):
        depth = 1
        for j in range(match.end(), len(text)):
            depth += (text[j] == 123) - (text[j] == 125)
            if not depth:
                value = text[match.end() : j].decode(errors="replace").strip().replace(",", "")
                try:
                    return Decimal(value) == Decimal(str(label).replace(",", ""))
                except InvalidOperation:
                    return False
    return False


def summarize(ids, vocab, label):
    return dict(ids=ids, correct=first_correct(ids, vocab, label), **regions(ids, vocab))


def external_panel(samples):
    pairs = []
    for q, prompt, group in samples:
        for x, y in combinations([r for r in group if r["correct"]], 2):
            if x["pre"] == y["pre"]:
                continue
            if x["pre"] < y["pre"]:
                x, y = y, x
            for i, (a, b) in enumerate(zip(x["ids"], y["ids"])):
                if a != b:
                    pairs.append((q, q, prompt + x["ids"][:i], a, b))
                    break
    return pack(pairs)
