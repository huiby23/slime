"""CPU gates for the prepared bundle and the final per-step evidence."""
import math
import os
from pathlib import Path

from .common import ARMS, BATCH, QUESTIONS, coefficients, read, regions, vocabulary


def preflight(args, mode):
    import torch
    from slime.utils.score_centering import score_centering_correction
    from . import observe, rollout

    assert os.environ["TIM_LENGTH_OBSERVATION"] == mode and os.environ["TIM_LAST_ONLY"] == "1"
    assert args.rollout_function_path == rollout.generate_rollout.__module__ + ".generate_rollout"
    assert not args.use_score_centering and args.loss_type == "policy_loss"
    assert args.score_centering_top_k == 128 and args.global_batch_size == BATCH and args.micro_batch_size == 1
    assert not args.calculate_per_token_loss and args.sglang_enable_deterministic_inference
    assert args.rollout_temperature == args.rollout_top_p == 1 and args.rollout_top_k == -1
    assert args.deterministic_mode and args.sglang_disable_radix_cache and args.save_interval == 25
    assert callable(observe.replay) and callable(observe.before_update) and callable(observe.after_update)
    assert "from slime_plugins.tim.length import observe" in Path(
        "/runtime/slime/slime/backends/megatron_utils/model.py").read_text()
    assert len(rollout.panel(args.hf_checkpoint)) == QUESTIONS
    assert vocabulary(args.hf_checkpoint)[151645] == b"<|im_end|>"
    vocab = vocabulary(args.hf_checkpoint)
    assert vocab[151809] == b"" and len(vocab) == 151936
    assert regions([151809, 151645], vocab)["pre"] == 1
    v = {1: b"one", 2: b" \\box", 3: b"ed{{2}", 4: b"}", 5: b"thus"}
    assert regions([1, 2, 3, 4, 5, 151645], v) == dict(pre=1, box=3, post=1, eos=1, score_end=4, length=6)
    assert regions([1, 2, 3, 151643], v)["pre"] == 3
    assert coefficients([1, 2, 3, 4]) == [-2, -2/3, 2/3, 2]
    # Nondegenerate tail, compare the real approximation to the 256-logit analytic derivative.
    logits = torch.linspace(-1., 1., 256, requires_grad=True)
    p, q = logits.softmax(0), logits.detach().flip(0).softmax(0)
    head = q.topk(128).indices
    correction, _, _ = score_centering_correction(logits.log_softmax(0)[head][None], q[head].log()[None])
    gradient, = torch.autograd.grad(correction.sum(), logits)
    hybrid = p.detach() * ((1 - q[head].sum()) / (1 - p.detach()[head].sum()))
    hybrid[head] = q[head]
    torch.testing.assert_close(gradient, hybrid - p.detach(), rtol=1e-4, atol=1e-7)
    return dict(length_probe=True, regions="hby-pre-box-post-eos", top128_derivative=True,
                arms=list(ARMS), committed="raw", last_only=True)


def check_run(root, updates):
    root = Path(root)
    records = root / "length"
    for t in range(1, updates + 1):
        stats = read(records / f"step-{t:04d}.json")
        if stats["step"] != t or set(stats["arms"]) != set(ARMS):
            raise ValueError(f"Invalid step or missing arms at {t}")
        for arm in ARMS:
            for level in ("gradient", "adamw", "bf16"):
                if not math.isfinite(stats["arms"][arm][level]["projection"]):
                    raise ValueError(f"Invalid projection at {t}")
        for source in ("train", "probe"):
            batch = read(records / f"{source}-{t:04d}.json.gz")
            if batch["step"] != t or batch["mode"] != stats["mode"] or len(batch["rows"]) != BATCH:
                raise ValueError(f"Missing {source} evidence at {t}")
    checkpoints = root / "checkpoints"
    policy = read(checkpoints / "checkpoint-policy.json")
    snapshots = list((checkpoints / ".snapshots").glob("step_*"))
    if (policy["policy"] != "last" or policy.get("best") or policy["last"]["completed_updates"] != updates
            or len(snapshots) != 1 or (checkpoints / "last").resolve(strict=True) != snapshots[0].resolve()
            or any((checkpoints / name).exists() for name in ("best", "periodic", "early"))):
        raise ValueError("Expected only the final, complete last checkpoint")
    return dict(passed=True, steps=updates, arms=list(ARMS), committed="raw", snapshots=1)
