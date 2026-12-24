"""Phase 5 CPU tests. Run without Ray, SGLang, GPU training or real checkpoint data."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.tim import protocol
from slime_plugins.tim.bf16 import checkpoint_policy
from slime_plugins.tim.length import directions, observe, rollout
from slime_plugins.tim.length.common import ARMS, BATCH, REPEATS, coefficients, digest, regions
from slime_plugins.tim.shadow.observe import hypothetical_step


@pytest.mark.parametrize("name, mode", [("int8", "int8_sim"), ("noise", "fixed_noise")])
def test_native_protocol(name, mode):
    cfg = protocol.load_config(Path(protocol.__file__).parent / f"configs/gsm8k_1to5_phase5_{name}.json")
    cmd = protocol.native_command(cfg)
    env = protocol.runtime_environment(cfg)
    assert env["TIM_LENGTH_OBSERVATION"] == mode and env["TIM_LAST_ONLY"] == "1"
    assert "TIM_MATRIX_OBSERVATION" not in env and "TIM_PIN_CHECKPOINT_INTERVAL" not in env
    assert "--use-score-centering" not in cmd and "--pg-loss-type" not in cmd
    assert cmd[cmd.index("--score-centering-top-k")+1] == "128"
    assert "--sglang-enable-deterministic-inference" in cmd and "--deterministic-mode" in cmd
    for field, value in (("enable_deterministic_inference", False), ("checkpoint_retention", "every-25")):
        with pytest.raises(ValueError):
            protocol.validate_config(dict(cfg, **{field: value}))


def test_boundaries_and_loo():
    v = {1: b"ab", 2: b" \\bo", 3: b"xed {", 4: b"{x}}tail", 5: b"yz", 6: b"\\boxed{0}"}
    assert regions([1, 2, 3, 4, 5, 6, 151643], v) == dict(pre=1, box=3, post=2, eos=1, score_end=4, length=7)
    assert regions([1, 2, 3, 151645], v) == dict(pre=3, box=0, post=0, eos=1, score_end=4, length=4)
    assert regions([1, 2, 3, 6, 5], v) == dict(pre=3, box=1, post=1, eos=0, score_end=5, length=5)
    assert regions([6], v)["pre"] == 0
    assert regions([151645], v)["pre"] == 0
    assert coefficients([2, 2, 2, 2]) == [0]*4
    assert coefficients([1, 2, 3, 4]) == [-2, -2/3, 2/3, 2]
    with pytest.raises(ValueError):
        regions([1, 151643, 2], v)


def test_probe_loss_uses_loo_without_per_answer_length_normalization(monkeypatch):
    vocab = {1: b"x", 2: b"\\boxed{0}"}
    rows = []
    for i in range(BATCH):
        prompt = [i // REPEATS]
        ids = [1]*(i % REPEATS) + [2, 1, 151645]
        rows.append(dict(question=digest(prompt), prompt=prompt, ids=ids, seed=i,
                         logp=[-1.]*len(ids), **regions(ids, vocab)))
    data = observe.probe_batch(rows, "cpu", vocab)
    assert data["response_lengths"] == list(range(1, 9))*16
    batch = {k: [v[7]] for k, v in data.items()}
    batch["unconcat_tokens"] = batch["tokens"]
    fake = SimpleNamespace(get_log_probs_and_entropy=lambda logits, **kwargs: (None, {"log_probs": [logits]}))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.loss", fake)
    logits = torch.zeros(8, requires_grad=True)
    loss, _ = observe.length_loss(SimpleNamespace(_length_metrics=[]), batch, logits, None)
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.full((8,), -4.))
    rows[0]["seed"] = rows[1]["seed"]
    with pytest.raises(ValueError):
        observe.probe_batch(rows, "cpu", vocab)


def test_separate_sc_masks_keep_reducer(monkeypatch):
    monkeypatch.setattr(observe, "vocabulary", lambda _: {1: b"x", 2: b"\\boxed{0}", 3: b"then"})
    def terms(args, batch, logits):
        return dict(sc_correction=logits, sc_sampler_head_mass=logits.detach(), sc_train_head_mass=logits.detach())
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.loss", SimpleNamespace(get_score_centering_terms=terms))
    args = SimpleNamespace(hf_checkpoint=None, _length_metrics=[])
    batch = dict(unconcat_tokens=[torch.tensor([0, 1, 2, 3, 151645])], advantages=[torch.full((4,), -2.)])
    for arm, support in (("sc", [1., 1., 1., 1.]), ("pre_sc", [1., 0., 0., 0.]), ("post_sc", [0., 0., 1., 0.])):
        args._length_arm = arm
        logits = torch.zeros(4, requires_grad=True)
        loss, _ = observe.sc_loss(args, batch, logits, torch.mean)
        loss.backward()
        torch.testing.assert_close(logits.grad, -.5*torch.tensor(support))


class PrivateAdam(torch.optim.AdamW):
    def __init__(self, params, adam_w_mode=True, **kwargs):
        super().__init__(params, **kwargs)


def test_candidate_signs_and_isolation(monkeypatch):
    monkeypatch.setattr(directions, "BLOCK", 2)
    master = torch.nn.Parameter(torch.tensor([.2, -.4, 1., .8]))
    opt = PrivateAdam([master], lr=.003, betas=(.9, .98))
    master.grad = torch.tensor([.1, -.2, .3, -.4])
    opt.step()
    original = master.detach().clone()
    state = copy.deepcopy(opt.state_dict())
    length = torch.tensor([1., 2., -3., 4.])
    raw = torch.tensor([-.1, 2., .5, .3])
    corr = {arm: torch.eye(4)[i] for i, arm in enumerate(ARMS[1:])}
    grads = {arm: {"x": c.clone()} for arm, c in corr.items()}
    grads["length"] = {"x": -length}
    p = SimpleNamespace(main_grad=raw.clone(), numel=master.numel)
    buf = directions.prepare({}, grads, [("x", p, master, opt.param_groups[0])], 1., opt, hypothetical_step)
    torch.testing.assert_close(master, original)
    torch.testing.assert_close(p.main_grad, raw)
    torch.testing.assert_close(opt.state_dict(), state)
    master.grad = raw.clone()
    torch.nn.utils.clip_grad_norm_([master], 1.)
    opt.step()
    result = directions.finish(buf)
    for arm in ARMS:
        w = torch.nn.Parameter(original.clone())
        sim = PrivateAdam([w])
        sim.load_state_dict(copy.deepcopy(state))
        g = raw + corr.get(arm, 0)
        w.grad = g.clone()
        torch.nn.utils.clip_grad_norm_([w], 1.)
        sim.step()
        for layer, vec in (("gradient", -g), ("adamw", w.detach()-original),
                           ("bf16", w.detach().bfloat16().float()-original.bfloat16().float())):
            assert result["arms"][arm][layer]["projection"] == pytest.approx(float(length @ vec), abs=1e-6)
    assert opt.state[master]["step"].item() == 2


def test_last_only_after_declining_score(tmp_path, monkeypatch):
    monkeypatch.setenv("TIM_LAST_ONLY", "1")
    for step in (25, 50, 75):
        rid = step - 1
        pending = tmp_path / "pending"
        model = pending / f"iter_{rid:07d}"
        model.mkdir(parents=True)
        (model / ".metadata").touch()
        (model / "weights.distcp").touch()
        (pending / "rollout").mkdir()
        (pending / "rollout" / f"global_dataset_state_dict_{rid}.pt").touch()
        (pending / "latest_checkpointed_iteration.txt").write_text(str(rid))
        checkpoint_policy.publish_last(tmp_path, pending, rid)
        state = checkpoint_policy.record_evaluation(tmp_path, rid, 1./step, 512)
        assert state["last"]["completed_updates"] == step and state["best"] is None
        assert len(list((tmp_path / ".snapshots").iterdir())) == 1
        assert not (tmp_path / "best").exists() and not (tmp_path / "periodic").exists()


@pytest.mark.parametrize("mode, key, restore", [("int8_sim", "int8_sim", "int8"), ("fixed_noise", "fixed_noise", "noisy")])
def test_probe_failure_restores_deployment(tmp_path, monkeypatch, mode, key, restore):
    monkeypatch.setenv("TIM_LENGTH_OBSERVATION", mode)
    path = tmp_path / "control.json"
    monkeypatch.setattr(rollout, "panel", lambda _: [("q", [1])])
    monkeypatch.setattr(rollout, "vocabulary", lambda _: {})
    def fail(*args):
        assert json.loads(path.read_text())["mode"] == "clean"
        raise RuntimeError("simulated request failure")
    monkeypatch.setattr(rollout, "draw", fail)
    args = SimpleNamespace(sglang_disable_radix_cache=True, sglang_enable_deterministic_inference=True,
                           sglang_json_model_override_args=json.dumps({key + "_control_path": str(path)}),
                           hf_checkpoint="", sglang_router_ip="localhost", sglang_router_port=1)
    with pytest.raises(RuntimeError, match="simulated"):
        rollout.collect(args, 0)
    assert json.loads(path.read_text())["mode"] == restore


def test_replay_uses_independent_iterator_and_restores_buffers(monkeypatch, tmp_path):
    """Exercise all four auxiliary schedules through the same data/gradient buffers."""
    from slime_plugins.tim.length.common import write

    class Iterator:
        def __init__(self, data, indices):
            self.rollout_data = data
            self.micro_batch_indices = indices
            self.offset = 0

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.]))
            self.weight.main_grad = torch.zeros(1)

        def zero_grad_buffer(self):
            self.weight.main_grad.zero_()

    actor = TinyModel()
    vocab = {1: b"a", 2: b"\\boxed{b}"}
    records = []
    for i in range(BATCH):
        prompt = [i//REPEATS]
        ids = [1]*(i % REPEATS) + [2, 1, 151645]
        records.append(dict(question=digest(prompt), prompt=prompt, ids=ids, seed=i,
                            logp=[-1.] * len(ids), **regions(ids, vocab)))
    write(tmp_path / "probe-0001.json.gz", dict(rows=records, mode="int8_sim", step=1))
    monkeypatch.setattr(observe, "ROOT", tmp_path)
    monkeypatch.setattr(observe, "_pending", None)
    monkeypatch.setattr(observe, "vocabulary", lambda _: vocab)
    monkeypatch.setenv("TIM_LENGTH_OBSERVATION", "int8_sim")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.data", SimpleNamespace(DataIterator=Iterator))
    def terms(args, batch, logits):
        return dict(sc_correction=logits, sc_sampler_head_mass=logits.detach(), sc_train_head_mass=logits.detach())
    loss = SimpleNamespace(get_score_centering_terms=terms,
                           get_log_probs_and_entropy=lambda logits, **kwargs: (None, {"log_probs": [logits]}))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.loss", loss)
    topk = [torch.zeros(4, 128)] * BATCH
    data = dict(response_lengths=[4]*BATCH, tokens=[torch.tensor([0, 1, 2, 1, 151645])]*BATCH,
                rollout_topk_token_ids=topk, rollout_topk_log_probs=topk, truncated=[False]*BATCH,
                advantages=[torch.ones(4)]*BATCH, raw_reward=[1]*BATCH,
                sample_indices=list(range(BATCH)), partition=list(range(BATCH)))
    it = Iterator(data, [[i] for i in range(BATCH)])
    args = SimpleNamespace(global_batch_size=BATCH, micro_batch_size=1, use_score_centering=False,
                           use_tis=False, use_rs=False, calculate_per_token_loss=False, loss_type="policy_loss",
                           hidden_dropout=0, attention_dropout=0, use_rollout_logprobs=False, hf_checkpoint="",
                           custom_loss_function_path=None)
    initial = vars(args).copy()
    def backward(iters, count):
        current, = iters
        assert current is not it
        fn = observe.length_loss if args._length_arm == "length" else observe.sc_loss
        for i in range(count):
            batch = {k: [v[i]] for k, v in current.rollout_data.items()}
            batch["unconcat_tokens"] = batch["tokens"]
            n = batch["response_lengths"][0]
            value, _ = fn(args, batch, actor.weight.expand(n), torch.mean)
            grad, = torch.autograd.grad(value / count, actor.weight)
            actor.weight.main_grad.add_(grad)
            current.offset += 1
    observe.replay(args, [actor], SimpleNamespace(zero_grad=lambda: None), [it], 0, backward)
    stats, grads = observe._pending
    assert stats["step"] == 1 and it.offset == 0 and vars(args) == initial
    assert actor.weight.main_grad.item() == 0
    assert grads["length"]["weight"].item() == pytest.approx(-6.)
    for name, value in (("sc", 1.), ("pre_sc", .25), ("post_sc", .25)):
        assert grads[name]["weight"].item() == pytest.approx(value)
