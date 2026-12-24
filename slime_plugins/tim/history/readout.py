"""Offline, serial candidate evaluation. Predict from W00 first, then unlock the grid."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..length.common import STOP, read, vocabulary, write
from .panels import external_panel, fingerprint, freeze, prepare, summarize
from .stream import verify

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
WINDOWS = {"full": ("m", "B", "I"), "earlyM": ("mE", "BL", "IEL"), "lateM": ("mL", "BE", "ILE")}


WINDOWS.update(xt=("xt", "B", "I"), xe=("xe", "B", "I"))


def online_contrasts(xa, xt, xb, xe):
    return dict(
        current_raw_history=xa - xt,
        current_sc_history=xb - xe,
        history_raw_current=xa - xb,
        history_sc_current=xt - xe,
        total=xa - xe,
        interaction=xa - xt - xb + xe,
    )


class Endpoint:
    def __init__(self, run, t):
        self.t = t
        self.directory = run / "history" / f"t{t:04d}"
        self.record = verify(run / "history", t)
        self.weights = {}
        for filename in self.record["files"]:
            self.weights[filename[:-3]] = torch.load(
                self.directory / filename, mmap=True, weights_only=True, map_location="cpu"
            )

    @torch.no_grad()
    def load(self, model, x=0.0, j=0, scale=1.0, window="full"):
        m, B, I = WINDOWS[window]
        weights = self.weights
        params = dict(model.named_parameters())
        if params.keys() != weights["native"].keys():
            raise ValueError(f"Missing or extra weights: {params.keys() ^ weights['native'].keys()}")
        total = 0
        for name, param in params.items():
            native = weights["native"][name]
            if native.shape != param.shape:
                raise ValueError(name)
            target = native
            if x or j:
                target = native.double()
                for field, c in ((m, -x), (B, -j), (I, x * j)):
                    if c:
                        target.add_(weights[field][name], alpha=scale * c)
                target = target.float()
            param.copy_(target)
            total += (target.to(param.dtype) != native.to(param.dtype)).count_nonzero().item()
        return total / self.record["parameters"]


def odds(model, panel, backward=False, batch=8):
    """Causal right padding. Compute only the two logits at each fork, with tied output weights."""
    values = defaultdict(float)
    nodes = sorted(panel["nodes"], key=lambda node: len(node["ids"]))
    device = next(model.parameters()).device
    model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(backward):
        for start in range(0, len(nodes), batch):
            group = nodes[start : start + batch]
            width = max(len(node["ids"]) for node in group)
            inputs = torch.tensor([node["ids"] + [0] * (width - len(node["ids"])) for node in group], device=device)
            last = torch.tensor([len(node["ids"]) - 1 for node in group], device=device)
            hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state
            h = hidden[torch.arange(len(group), device=device), last]
            terms = [(i, a, b, w) for i, node in enumerate(group) for a, b, w in node["terms"]]
            positions = torch.tensor([v[0] for v in terms], device=device)
            ids = torch.tensor([[v[1], v[2]] for v in terms], device=device)
            weight = torch.tensor([v[3] for v in terms], device=device, dtype=torch.double)
            head = model.get_output_embeddings().weight
            rows = torch.nn.functional.embedding(ids, head)
            logits = (rows.float() * h[positions, None, :].float()).sum(-1).to(head.dtype).double()
            contribution = weight * (logits[:, 0] - logits[:, 1])
            if backward:
                (contribution.sum() / len(panel["questions"])).backward()
            for (i, *_), v in zip(terms, contribution.detach().tolist()):
                values[group[i]["q"]] += v
    return [values[q] for q in panel["questions"]]


def project(model, endpoint):
    dot, absolute = {}, {}
    for key, vectors in endpoint.weights.items():
        if key == "native":
            continue
        net = magnitude = 0.0
        for name, p in model.named_parameters():
            grad = p.grad.detach().flatten()
            vec = vectors[name].flatten()
            for start in range(0, vec.numel(), 1048576):
                sl = slice(start, start + 1048576)
                prod = grad[sl].double() * vec[sl].to(grad.device)
                net += prod.sum().item()
                magnitude += prod.abs().sum().item()
        dot[key], absolute[key] = net, magnitude
    return dot, absolute


def crossing(B, I, floor):
    if abs(I) > floor and 0 < B / I < 1:
        return B / I


def predict(run, model, endpoint, panel):
    endpoint.load(model)
    y = odds(model, panel, True)
    estimates, absolute = project(model, endpoint)
    y2 = odds(model, panel)
    floor = max(1e-12, 5 * max(abs(a - b) for a, b in zip(y, y2)))
    rows = [read(run / "history" / f"step-{i:04d}.json") for i in range(1, endpoint.t + 1)]
    mm, md = (sum(r[k] for r in rows) for k in ("mm", "md"))
    alpha = md / mm if mm else 0.0
    B, I = estimates["B"], estimates["I"]
    split = sum(estimates[k] for k in ("diag", "newM", "newV"))
    weights = {}
    if endpoint.t == 100:
        # Kernel reference for the disjoint pairings, excluding current writes.
        for label, early_m in (("IEL", True), ("ILE", False)):

            def mass(t, beta, early):
                return sum((1 - beta) * beta ** (t - s) / (1 - beta**t) for s in range(1, t) if (s <= 50) == early)

            weights[label] = sum(mass(t, 0.9, early_m) * mass(t, 0.98, not early_m) for t in range(1, 101))
    return dict(
        t=endpoint.t,
        baseline=y,
        repeat=y2,
        noise_floor=floor,
        dots=estimates,
        online_prediction=online_contrasts(0.0, -estimates["xt"], I - B - estimates["m"], -estimates["xe"]),
        l1=absolute,
        staggered_kernel_mass=weights,
        x_star=crossing(B, I, floor),
        predicted=[B - x * I for x in GRID],
        alpha=alpha,
        perpendicular=I - alpha * B,
        threshold=(1 - alpha) * B,
        step_perpendicular=I - estimates["parallel"],
        split_residual=I - split,
        reprice=estimates["m"] - estimates[f"repeat{endpoint.t}"],
        scalar_crossing=crossing(estimates["scalarB"], estimates["scalarI"], floor),
        diagonal_crossing=crossing(B, estimates["diag"], floor),
    )


def interval(v):
    ix = np.random.default_rng(510).integers(0, len(v), size=(10000, len(v)))
    return np.quantile(v[ix].mean(axis=1), [0.025, 0.975]).tolist()


def analyze(pred, observed, scale, floor):
    delta = np.asarray(observed, dtype=float)
    means = delta.mean(axis=1)
    expected = np.asarray(pred["predicted"]) * scale
    previous = scale * (0.06359661926981456 - 0.11192443445030335 * np.array(GRID))
    bounds = [interval(u) for u in (delta[0], delta[-1], delta[0] - delta[-1])]
    brackets = [[x, y] for x, y, u, v in zip(GRID, GRID[1:], means, means[1:]) if u * v < 0]
    for x, v in zip(GRID, means):
        if v == 0:
            brackets.append([x, x])
    star = pred["x_star"]
    clear = bounds[0][0] > floor and bounds[1][1] < -floor and bounds[2][0] > floor
    hit = (
        clear
        and expected[0] > floor
        and expected[-1] < -floor
        and star is not None
        and len(brackets) == 1
        and brackets[0][0] <= star <= brackets[0][1]
    )
    mae = {
        key: float(np.abs((means - curve)[1:-1]).mean())
        for key, curve in dict(history=expected, zero=0.0, constant=expected[0], pilot=previous).items()
    }
    return dict(
        observed=means.tolist(),
        predicted=expected.tolist(),
        paired_ci=bounds,
        brackets=brackets,
        resolved_reversal=bool(clear),
        predicted_hit=bool(hit),
        floor=floor,
        max_error=float(abs(means - expected).max()),
        interior_mae=mae,
    )


def score(run, model, endpoint, panels, forecasts, dest, dtype):
    model.to(dtype=dtype)
    cache = dest / str(dtype)

    # Each candidate is evaluated on both panels before loading the next one.
    def evaluate(window, x, j, scale, tag=""):
        path = cache / f"{window}-{x}-{j}-{scale}{tag}.json"
        if not path.exists():
            changed = endpoint.load(model, x, j, scale, window)
            write(path, dict(changed_fraction=changed, **{k: odds(model, p) for k, p in panels.items()}))
        return read(path)

    report = {}
    for scale in (1.0, 0.5, 0.25):
        grid = {}
        for x in GRID:
            for j in (0, 1):
                grid[x, j] = evaluate("full", x, j, scale)
                if x in (0.0, 1.0):
                    grid[x, j, "rep"] = evaluate("full", x, j, scale, "-repeat")
        for k, pred in forecasts.items():
            err = max(abs(np.array(grid[x, j][k]) - grid[x, j, "rep"][k]).max() for x in (0.0, 1.0) for j in (0, 1))
            observed = [np.array(grid[x, 0][k]) - grid[x, 1][k] for x in GRID]
            report[f"{k}-{scale}"] = analyze(pred, observed, scale, max(pred["noise_floor"], 5 * float(err)))
    if endpoint.t == 100:
        for window in ("earlyM", "lateM"):
            arms = [evaluate(window, x, j, 1.0) for x in (0.0, 1.0) for j in (0, 1)]
            for k, pred in forecasts.items():
                a, b, c, d = [np.array(arm[k]) for arm in arms]
                mixed = a - b - c + d
                report[f"{k}-{window}"] = dict(
                    observed=float(mixed.mean()), ci=interval(mixed), predicted=pred["dots"][WINDOWS[window][-1]]
                )
    write(cache / "summary.json", report)


@torch.no_grad()
def samples(model, row, count, seed, vocab):
    # Fixed batch shape per question. Completed rows stay in the batch to preserve the draws.
    ids = torch.tensor([row["ids"]] * count, device=model.device)
    torch.manual_seed(seed)
    tokens = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        do_sample=count > 1,
        top_k=0 if count > 1 else None,
        top_p=1.0,
        temperature=1.0,
        max_new_tokens=1024,
        eos_token_id=sorted(STOP),
        pad_token_id=151643,
        use_cache=True,
    )
    out = []
    for response in tokens[:, ids.size(1) :].tolist():
        end = next((i + 1 for i, x in enumerate(response) if x in STOP), len(response))
        out.append(summarize(response[:end], vocab, row["label"]))
    return out


def generate(run, model, endpoint, questions, vocab, dest, external=False, star=None):
    model.to(dtype=torch.bfloat16)
    inside = min(GRID[1:-1], key=lambda x: abs(x - star)) if star is not None else 0.5
    conditions = [(0.0, 0)] if external else [(x, j) for x in (0.0, inside, 1.0) for j in (0, 1)]
    for x, j in conditions:
        endpoint.load(model, x, j)
        for kind, count in [("external", 16)] if external else [("probe", 8), ("greedy", 1)]:
            folder = dest / f"{kind}-{x}-{j}"
            batch = []
            for q in range(512) if kind == "greedy" else questions[kind]:
                row = questions["rows"][q]
                path = folder / f"{q}.json.gz"
                if not path.exists():
                    write(path, samples(model, row, count, 5100000 + q, vocab))
                batch.append((q, row["ids"], read(path)))
            if external:
                data = external_panel(batch)
                freeze(run / "panels/external.json", data)
                freeze(
                    run / "panels/retention.json",
                    dict(
                        kept=len(data["questions"]),
                        excluded=sorted(set(questions["external"]) - set(data["questions"])),
                    ),
                )
                continue
            rows = [r for _, _, group in batch for r in group]

            def mean(key):
                return sum(r[key] for r in rows) / len(rows)

            boxed = [r["pre"] for r in rows if r["box"]]
            write(
                folder / "summary.json",
                dict(
                    pre=mean("pre"),
                    no_box=1 - len(boxed) / len(rows),
                    conditional_pre=sum(boxed) / len(boxed) if boxed else None,
                    first_correct=mean("correct"),
                    total=mean("length"),
                    natural_stop=mean("eos"),
                    n=len(rows),
                ),
            )


def paired_command(plan):
    argv = list(plan["training_command"])
    index = argv.index("--tb-experiment-name") + 1
    if argv[index] != plan["config"]["name"]:
        raise ValueError("Unexpected TensorBoard name")
    argv[index] = "<arm>"
    return argv


def compare_online(run, model, endpoint, panels, forecasts, dest):
    from .online import RULES

    plan = read(run / "resolved-config.json")
    endpoints = {"XA": endpoint}
    if plan["environment"].get("TIM_PHASE51_ARM") != "XA":
        raise ValueError("Use the XA bundle for the joint comparison")
    for arm in ("XT", "XB", "XE"):
        path = run.with_name(run.name.replace("-xa-", f"-{arm.lower()}-"))
        other = read(path / "resolved-config.json")
        if (
            other["environment"].get("TIM_PHASE51_ARM") != arm
            or paired_command(plan) != paired_command(other)
            or any(other[k] != plan[k] for k in ("source_bundle_sha256", "image_id", "data", "model"))
        ):
            raise ValueError(f"Arm {arm} not paired with XA")
        endpoints[arm] = Endpoint(path, endpoint.t)
    conditions = {"XA": (0.0, 0, "full"), "XT": (1.0, 0, "xt"), "XB": (1.0, 1, "full"), "XE": (1.0, 0, "xe")}
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype=dtype)
        data = {}
        for mode in ("frozen", "online"):
            values = {}
            for arm in RULES:
                x, j, window = conditions[arm]
                if mode == "online":
                    endpoints[arm].load(model)
                else:
                    endpoint.load(model, x, j, window=window)
                values[arm] = {k: odds(model, p) for k, p in panels.items()}
            data[mode] = {}
            for k in panels:
                by_q = {arm: values[arm][k] for arm in RULES}
                contrasts = online_contrasts(*(np.asarray(by_q[a]) for a in ("XA", "XT", "XB", "XE")))
                data[mode][k] = dict(
                    questions=panels[k]["questions"],
                    odds=by_q,
                    contrasts={
                        key: dict(
                            mean=float(v.mean()), ci=interval(v), prediction=forecasts[k]["online_prediction"][key]
                        )
                        for key, v in contrasts.items()
                    },
                )
        write(dest / str(dtype) / "online.json", data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=["prepare", "external", "predict", "score", "behavior", "online", "all"])
    parser.add_argument("--step", type=int, choices=(50, 100), default=100)
    args = parser.parse_args()
    run, action = args.run, args.action
    if action == "prepare":
        return prepare(run)
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(510)
    plan = read(run / "resolved-config.json")
    model_path = plan["paths"]["model"]
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager", dtype=torch.float32).eval().cuda()
    vocab = vocabulary(model_path)
    folder = run / "panels"
    for k, digest in read(folder / "manifest.json").items():
        if fingerprint(folder / (k + ".json")) != digest:
            raise ValueError("Changed prompt panel")
    questions = read(folder / "prompts.json")
    if action in ("external", "all"):
        generate(run, model, Endpoint(run, 0), questions, vocab, folder, external=True)
        if action == "external":
            return
    panels = {key: read(folder / (key + ".json")) for key in ("primary", "external")}
    endpoint = Endpoint(run, args.step)
    dest = run / "readout" / f"t{args.step:04d}"
    path = dest / "forecast.json"
    metadata = dict(
        source=plan["source_bundle_sha256"],
        step=args.step,
        endpoint=endpoint.record,
        panels={k: fingerprint(folder / (k + ".json")) for k in panels},
    )
    if action == "predict" or (action == "all" and not path.exists()):
        if not path.exists() and any(dest.glob("torch.*/*.json")):
            raise RuntimeError("Cannot retroactively freeze forecasts after scoring candidates")
        model.float()
        Endpoint(run, 0).load(model)
        initial = {k: odds(model, p) for k, p in panels.items()}
        forecasts = {k: predict(run, model, endpoint, panel) for k, panel in panels.items()}
        freeze(path, dict(metadata=metadata, initial=initial, forecasts=forecasts))
    record = read(path)
    if metadata != record["metadata"]:
        raise ValueError("Forecast inputs no longer match")
    forecasts = record["forecasts"]
    if action in ("online", "all"):
        compare_online(run, model, endpoint, panels, forecasts, dest)
    if action in ("score", "all"):
        for dtype in (torch.float32, torch.bfloat16):
            score(run, model, endpoint, panels, forecasts, dest, dtype)
    if action in ("behavior", "all"):
        generate(run, model, endpoint, questions, vocab, dest, star=forecasts["primary"]["x_star"])


if __name__ == "__main__":
    main()
