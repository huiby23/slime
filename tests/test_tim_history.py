import numpy as np
import torch

from slime_plugins.tim.history.panels import external_panel, first_correct, pack
from slime_plugins.tim.history.readout import (
    GRID,
    Endpoint,
    analyze,
    crossing,
    odds,
    project,
)
from slime_plugins.tim.history.validation import cpu_check


def test_full_stream():
    assert cpu_check()["history_direct_steps"] == 100


def test_intervals():
    obs = [[0.3 - x * 0.5] * 6 for x in GRID]
    result = analyze(dict(predicted=[r[0] for r in obs], x_star=0.6), obs, 1.0, 1e-10)
    assert result["predicted_hit"] and result["brackets"] == [[0.5, 0.75]]
    assert crossing(0.0, 0.0, 1e-12) is None
    assert not analyze(dict(predicted=[0] * 5, x_star=None), obs, 1.0, 1.0)["resolved_reversal"]


def test_external():
    assert first_correct([1, 2], {1: b"hello \\boxed{1,000}", 2: b"\\boxed{3}"}, "1000")
    data = external_panel([(0, [1], [dict(correct=True, pre=k, ids=[2, k]) for k in (4, 5, 6)])])
    assert data["nodes"][0]["terms"][0][:2] == [5, 4] and data["pairs"] == 3


def test_tiny_qwen():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=24,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval()
    pairs = [(0, 0, [1, 2], 4, 3), (0, 0, [1, 2], 4, 5), (0, 1, [1], 4, 6), (2, 4, [1, 2, 3], 5, 6)]
    panel = pack(pairs)
    y = odds(model, panel, True)

    def brute(q, k, ids, x, b):
        v = model(torch.tensor([ids])).logits[0, -1]
        return v[x] - v[b]

    a, b, c, d = [brute(*row) for row in pairs]
    expected = torch.stack([0.25 * (a + b) + 0.5 * c, d])
    np.testing.assert_allclose(y, expected.detach().numpy(), atol=1e-6)
    grads = torch.autograd.grad(expected.mean(), tuple(model.parameters()))
    for p, g in zip(model.parameters(), grads):
        torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-5)
    endpoint = Endpoint.__new__(Endpoint)
    endpoint.record = {"parameters": sum(p.numel() for p in model.parameters())}
    native = {n: p.detach().clone() for n, p in model.named_parameters()}
    endpoint.weights = dict(native=native)
    for key, s in zip(("m", "B", "I"), (0.1, 0.2, 0.3)):
        endpoint.weights[key] = {n: torch.full_like(p, s) for n, p in native.items()}
    assert abs(project(model, endpoint)[0]["B"] - 0.2 * sum(g.double().sum().item() for g in grads)) < 1e-5
    endpoint.load(model, 0.5, 1, 0.25)
    for n, p in model.named_parameters():
        torch.testing.assert_close(p, native[n] - 0.025)
    endpoint.load(model)
    assert all(torch.equal(native[n], p) for n, p in model.named_parameters())


def test_export_three_steps(monkeypatch, tmp_path):
    import importlib.util
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from slime_plugins.tim.history import stream

    name = "slime.backends.megatron_utils.megatron_to_hf.qwen2"
    spec = importlib.util.spec_from_file_location(name, Path(*name.split(".")).with_suffix(".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(stream, "ROOT", tmp_path / "history")
    monkeypatch.setattr(stream, "TARGETS", (2, 3))
    monkeypatch.setattr(stream, "_live", None)
    args = SimpleNamespace(kv_channels=2, num_attention_heads=2, num_query_groups=1, hidden_size=4)
    group = dict(lr=3e-6, weight_decay=0.01, betas=(0.9, 0.98), eps=1e-8)
    params = {
        "decoder.layers.0.self_attention.linear_qkv.weight": (8, 4),
        "decoder.layers.0.mlp.linear_fc1.weight": (10, 4),
        "embedding.word_embeddings.weight": (16, 4),
    }
    rows = []
    for name, shape in params.items():
        p = torch.randn(shape, dtype=torch.bfloat16)
        rows.append(("module.module." + name, p, p.float().flatten(), group))
    for step in range(1, 4):
        sc = {}
        for name, p, w, _ in rows:
            p.main_grad = torch.randn(p.shape)
            sc[name] = torch.randn_like(w)
        before = [w.clone() for _, _, w, _ in rows]
        obs = stream.before(args, rows, sc, dict(raw=0.9, sc=0.8), step)
        for (_, _, w, _), v in zip(rows, before):
            assert torch.equal(w, v)
        stream.after(args, *obs)
    for t in (0, 2, 3):
        ep = Endpoint(tmp_path, t)
        assert len(ep.weights["native"]) == 6
        assert ep.weights["native"]["model.layers.0.self_attn.k_proj.weight"].shape == (2, 4)
        if t:
            assert all(torch.isfinite(x).all() for x in ep.weights["I"].values())


def test_config_contract():
    from pathlib import Path

    import pytest

    from examples.tim import protocol

    config = protocol.load_config(Path("examples/tim/configs/gsm8k_1to5_phase51_int8.json"))
    env = protocol.runtime_environment(config)
    assert env["TIM_PHASE51"] == env["TIM_LAST_ONLY"] == "1"
    assert config["training"]["updates"] == 100 and config["training"]["seed"] == 42
    assert env["TIM_LENGTH_OBSERVATION"] == "int8_sim"
    assert "--use-score-centering" not in protocol.native_command(config)
    with pytest.raises(ValueError):
        protocol.validate_config(dict(config, training=dict(config["training"], updates=50)))


def test_offline_grid(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from slime_plugins.tim.history.readout import compare_online, predict, score
    from slime_plugins.tim.length.common import read, write

    torch.manual_seed(51)
    config = Qwen3Config(
        vocab_size=24,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval()
    panel = pack([(0, 0, [1, 2], 4, 3), (2, 4, [1, 2, 3], 5, 6)])
    ep = Endpoint.__new__(Endpoint)
    ep.record = {"parameters": sum(p.numel() for p in model.parameters())}
    ep.t = 100
    native = {n: p.detach().clone() for n, p in model.named_parameters()}
    ep.weights = dict(native=native)
    for key in "m B I xt xe diag newM newV parallel scalarB scalarI repeat100 mE mL BE BL IEL ILE".split():
        ep.weights[key] = {n: torch.randn_like(p) * 1e-5 for n, p in native.items()}
    for t in range(1, 101):
        write(tmp_path / "history" / f"step-{t:04d}.json", dict(mm=1.0, md=0.1))
    forecast = predict(tmp_path, model, ep, panel)
    for arm in ("XA", "XT", "XB", "XE"):
        path = tmp_path / f"phase51-{arm.lower()}-test"
        write(
            path / "resolved-config.json",
            dict(
                config={"name": arm},
                environment={"TIM_PHASE51_ARM": arm},
                training_command=["--tb-experiment-name", arm],
                data={},
                image_id=1,
                model={},
                source_bundle_sha256="same",
            ),
        )
        target = path / "history/t0100/native.pt"
        target.parent.mkdir(parents=True)
        torch.save(native, target)
        write(
            target.parent / "complete.json", dict(step=100, files={"native.pt": target.stat().st_size}, **ep.record)
        )
    compare_online(tmp_path / "phase51-xa-test", model, ep, {"primary": panel}, {"primary": forecast}, tmp_path)
    results = read(tmp_path / "torch.float32" / "online.json")
    assert results["online"]["primary"]["contrasts"]["interaction"]["mean"] == 0.0
    raw = results["frozen"]["primary"]["contrasts"]["interaction"]
    assert abs(raw["mean"] - raw["prediction"]) < 1e-5
    for dtype in [torch.float32, torch.bfloat16]:
        score(tmp_path, model, ep, {"primary": panel}, {"primary": forecast}, tmp_path, dtype)
        summary = read(tmp_path / str(dtype) / "summary.json")
        assert len(summary) == 5
        assert len(summary["primary-0.5"]["observed"]) == 5
        if dtype == torch.float32:
            assert summary["primary-1.0"]["max_error"] < 1e-5


def test_four_live_policies(monkeypatch):
    from pathlib import Path

    from examples.tim import protocol
    from slime_plugins.tim.history.online import cpu_transition_check
    from slime_plugins.tim.length import directions

    monkeypatch.setattr(directions, "BLOCK", 2)
    commands = []
    for arm, current, write in [("XA", "raw", "raw"), ("XT", "sc", "raw"), ("XB", "raw", "sc"), ("XE", "sc", "sc")]:
        cfg = protocol.load_config(Path(f"examples/tim/configs/gsm8k_1to5_phase51_{arm.lower()}.json"))
        from slime_plugins.tim.history.readout import paired_command

        commands.append(paired_command(dict(config=cfg, training_command=protocol.native_command(cfg))))
        assert protocol.runtime_environment(cfg)["TIM_PHASE51_ARM"] == arm
        evidence = cpu_transition_check(arm)
        assert (evidence["committed"], evidence["write"]) == (current, write)
    assert all(cmd == commands[0] for cmd in commands)
