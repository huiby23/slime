"""Phase 5 sample boundaries and small atomic records. No training imports."""
import bisect
import gzip
import hashlib
import itertools
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path("/output/length")
STOP = {151643, 151645}
OPEN = re.compile(rb"\\boxed\s*\{")
ARMS = ("raw", "sc", "pre_sc", "post_sc")
QUESTIONS, REPEATS = 16, 8
BATCH = QUESTIONS * REPEATS


@lru_cache(maxsize=1)
def vocabulary(path):
    """Reconstruct the Qwen byte-level BPE, including split UTF-8 codepoints."""
    base = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rev = {chr(c): c for c in base}
    rev.update({chr(i + 256): b for i, b in enumerate(j for j in range(256) if j not in base)})
    tokens = json.loads((Path(path) / "vocab.json").read_text())
    vocab = {idx: bytes(rev[c] for c in piece) for piece, idx in tokens.items()}
    extra = json.loads((Path(path) / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    vocab.update({int(idx): item["content"].encode() for idx, item in extra.items()})
    # Qwen3's output head extends past the tokenizer. Unassigned IDs decode
    # to zero bytes, but still occupy a generated position and a score row.
    size = json.loads((Path(path) / "config.json").read_text())["vocab_size"]
    for idx in range(max(vocab) + 1, size):
        vocab[idx] = b""
    return vocab


def regions(ids, vocab):
    """hby 20261214-region-onset: first balanced opening, whole crossing tokens assigned to box."""
    if not ids or any(i in STOP for i in ids[:-1]):
        raise ValueError("Expected one complete response with at most one terminal stop")
    eos = int(ids[-1] in STOP)
    n = len(ids) - eos
    pieces = [vocab[i] for i in ids[:n]]
    text = b"".join(pieces)
    ends = list(itertools.accumulate(map(len, pieces)))
    pre = through = n
    score_end = len(ids)
    for index, match in enumerate(OPEN.finditer(text)):
        depth = 1
        for j in range(match.end(), len(text)):
            depth += (text[j] == 123) - (text[j] == 125)
            if not depth:
                pre = bisect.bisect_right(ends, match.start())
                through = bisect.bisect_left(ends, j + 1) + 1
                # If an earlier opening failed, only the full answer proves it never closed.
                if index == 0:
                    score_end = through
                break
        if not depth:
            break
    box, post = through - pre, n - through
    if min(pre, box, post) < 0 or pre + box + post + eos != len(ids):
        raise ValueError("Inconsistent token partition")
    return dict(pre=pre, box=box, post=post, eos=eos, score_end=score_end, length=len(ids))


def coefficients(lengths):
    """Per-answer weight before the native 1/GBS reduction. No token or std normalization."""
    k = len(lengths)
    if k < 2:
        raise ValueError("Length baseline requires independent siblings")
    total = sum(lengths)
    return [(k * length - total) / (k - 1) for length in lengths]


def digest(ids):
    return hashlib.sha256(b"".join(int(i).to_bytes(4, "little") for i in ids)).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with (gzip.open(tmp, "wt", compresslevel=1) if path.suffix == ".gz" else tmp.open("w")) as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    tmp.replace(path)


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return json.load(f)
