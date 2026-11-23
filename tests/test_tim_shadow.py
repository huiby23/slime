import json
from types import SimpleNamespace

import numpy as np
import torch

from slime_plugins.tim.shadow import observe, probes


def test_shadow_state_and_sign():
    assert observe.cpu_checks()["passed"]


def test_capture_matches_the_entire_requested_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(probes, "MAIL", tmp_path)
    tokens = torch.tensor([1, 2, 3, 4, 5])
    key = probes.digest([3, 4, 5])
    probes.atom(tmp_path / "requests.json", [key])
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True), extend_seq_lens_cpu=[2, 3])
    logits = torch.tensor([[1., 4., 3.], [2., -1., 1.]])
    probes.capture_forward(SimpleNamespace(next_token_logits=logits), (tokens, None, batch), {})
    assert list(tmp_path.glob("*.npy")) == [tmp_path / f"{key}.npy"]
    np.testing.assert_allclose(np.load(tmp_path / f"{key}.npy"), logits[1].log_softmax(0))


def test_online_reference_is_paired_across_sync(tmp_path, monkeypatch):
    monkeypatch.setattr(probes, "ROOT", tmp_path)
    row = dict(tokens=[23, 13], a=2, b=3, reward=1., advantage=-.5,
               before_p=[], q=[-1., -2.], p=[-2., -3.])
    monkeypatch.setattr(probes, "pending", ([], [row], [row]))
    def measure(args, model, panel, version):
        return [dict(item,q=[-.8,-2.2],p=[-1.9,-3.1]) for item in panel]
    monkeypatch.setattr(probes, "measure", measure)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    from contextlib import nullcontext
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())
    probes.after_sync(SimpleNamespace(model=[None], args=None), 5)
    result, = json.loads((tmp_path / "online-0006.json").read_text())
    np.testing.assert_allclose(result["reward_response"], .2)
    np.testing.assert_allclose(result["advantage_response"], -.1)


def test_sketch_is_shared_between_steps_not_between_parameter_blocks():
    x = torch.arange(1024.).reshape(1,-1)
    assert not torch.equal(observe.project(x,42),observe.project(x,43))
    torch.testing.assert_close(observe.project(x,42)*2,observe.project(2*x,42))
