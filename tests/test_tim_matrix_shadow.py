import gzip
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slime_plugins.tim.bf16 import checkpoint_policy
from slime_plugins.tim.shadow import archive, matrices, observe


def test_twelve_checkpoints_survive_best_and_last(tmp_path, monkeypatch):
    monkeypatch.setenv("TIM_PIN_CHECKPOINT_INTERVAL", "25")
    for step in range(25, 301, 25):
        rid = step-1
        pending = tmp_path / "staging"
        model = pending / f"iter_{rid:07d}"
        model.mkdir(parents=True)
        (model / ".metadata").touch()
        (model / "weights.distcp").touch()
        (pending / "rollout").mkdir()
        (pending / "rollout" / f"global_dataset_state_dict_{rid}.pt").touch()
        (pending / "latest_checkpointed_iteration.txt").write_text(str(rid))
        checkpoint_policy.publish_last(tmp_path, pending, rid)
        checkpoint_policy.record_evaluation(tmp_path, rid, 1/step, 512)
    links = sorted((tmp_path / "periodic").iterdir())
    assert len(links) == len(list((tmp_path / ".snapshots").iterdir())) == 12
    assert (tmp_path / "best").resolve() == links[0].resolve()
    assert (tmp_path / "last").resolve() == links[-1].resolve()
    assert all(int((p/"latest_checkpointed_iteration.txt").read_text())+1 == int(p.name[5:]) for p in links)


def test_shadow_archive_can_validate_best_and_last_without_periodic_checkpoints(tmp_path, monkeypatch):
    shadow = tmp_path / "shadow"
    for name in ("answers", "batches", "evaluation"):
        (shadow / name).mkdir(parents=True)
    for step in range(1, 4):
        (shadow / "answers" / f"train-{step:04d}.jsonl.gz").write_bytes(b"x")
        (shadow / "batches" / f"batch-{step:04d}.pt").write_bytes(b"x")
        (shadow / f"update-{step:04d}.npz").write_bytes(b"x")
    for step in range(4):
        for mode in ("clean", "int8_sim"):
            with gzip.open(shadow / "evaluation" / f"{mode}-{step:04d}.jsonl.gz", "wt") as stream:
                stream.write("{}\n")
    checkpoints = tmp_path / "checkpoints"
    for name, rollout_id in (("best", 0), ("last", 2)):
        path = checkpoints / name
        path.mkdir(parents=True)
        (path / "latest_checkpointed_iteration.txt").write_text(str(rollout_id))
    checked = []
    monkeypatch.setattr(archive, "check_checkpoint", lambda path, rollout_id: checked.append((path.name, rollout_id)))
    config = dict(training={"updates": 3}, evaluation={"interval": 1},
                  rollout={"precision": "int8_sim"}, data={"eval_questions": 1})
    result = archive.check_run(tmp_path, config, checkpoint_interval=0)
    assert result["retained_checkpoints"] == [1, 3]
    assert result["periodic_checkpoints"] == []
    assert result["paired_evaluations"] == 4
    assert checked == [("best", 0), ("last", 2)]
    with pytest.raises(FileNotFoundError):
        archive.check_run(tmp_path, config, checkpoint_interval=1)


def test_training_replay_keeps_reordered_batch_and_checks_answer_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    samples = [SimpleNamespace(index=i, group_index=1, tokens=[7, i, 3], prompt="question", response=str(i),
                               response_length=2, label="x", reward=i, weight_versions=[],
                               status=SimpleNamespace(value="completed")) for i in range(2)]
    archive.record_train_answers(25, SimpleNamespace(global_batch_size=2), samples, None, 0)
    data = dict(tokens=[torch.tensor(s.tokens) for s in samples[::-1]], rollout_ids=[1,0], partition=[1,0],
                sample_indices=[1,0], response_lengths=[2,2], total_lengths=[3,3], truncated=[0,0],
                raw_reward=[0,1], rewards=[1.,-1.], rollout_mask_sums=[2,2])
    for key in ("log_probs", "rollout_log_probs", "loss_masks", "advantages"):
        data[key] = [torch.ones(2), torch.ones(2)]
    for key in ("rollout_topk_token_ids", "rollout_topk_log_probs"):
        data[key] = [torch.ones(2,128), torch.ones(2,128)]
    iterator = SimpleNamespace(rollout_data=data, micro_batch_indices=[[0],[1]])
    archive.save_batch(tmp_path, iterator, 25, 2)
    batch = torch.load(tmp_path/"batches/batch-0026.pt", weights_only=True)
    assert batch["pre_update"] == 25 and batch["post_update"] == 26
    assert batch["local_raw_reward"] == [1,0] and batch["micro_batch_indices"] == [[0],[1]]
    torch.testing.assert_close(batch["rollout_topk_log_probs"][1], data["rollout_topk_log_probs"][1])
    data["tokens"][0][1] = 9
    with pytest.raises(ValueError, match="token streams differ"):
        archive.save_batch(tmp_path, iterator, 25, 2)


@pytest.mark.parametrize("mode", ["fixed_noise", "int8_sim"])
def test_matrix_update_conserves_energy_and_accumulates(tmp_path, monkeypatch, mode):
    args = SimpleNamespace(num_layers=1, hidden_size=4, num_attention_heads=4, num_query_groups=2, kv_channels=2,
                           clip_grad=1., lr=3e-6, _shadow_started=time.monotonic())
    shapes = {"embedding.word_embeddings.weight": (8,4), "decoder.final_layernorm.weight": (4,)}
    for name, shape in {"self_attention.linear_qkv.weight": (16,4), "self_attention.linear_proj.weight": (4,8),
                        "mlp.linear_fc1.weight": (12,4), "mlp.linear_fc2.weight": (4,6),
                        "self_attention.linear_qkv.layer_norm_weight": (4,), "mlp.linear_fc1.layer_norm_weight": (4,),
                        "self_attention.q_layernorm.weight": (2,), "self_attention.k_layernorm.weight": (2,)}.items():
        shapes["decoder.layers.0."+name] = shape
    records = []
    gen = torch.Generator().manual_seed(123)
    for name, shape in shapes.items():
        n = int(np.prod(shape))
        old, real, alt, g, d = torch.randn((5,n), generator=gen)
        records.append(("module.module."+name,shape,real,old,alt,g,d,real.clone()))
    norm = torch.cat([r[5] for r in records]).norm().item()
    monkeypatch.setattr(observe, "cumulative", {})
    monkeypatch.setattr(observe, "noise_coordinates", lambda args, name, shape: torch.ones(int(np.prod(shape))))
    for i in range(2):
        matrices.record_update(args, (norm, .1, norm, records), i, norm, mode, tmp_path)
    with np.load(tmp_path/"update-0001.npz") as a, np.load(tmp_path/"update-0002.npz") as b:
        expected = torch.cat([torch.stack((g,d,real-old,real-alt)) for _,_,real,old,alt,g,d,_ in records],dim=1)
        np.testing.assert_allclose(a["gram"].sum(0), (expected @ expected.T).numpy(), atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(b["cumulative_sq"], 4*a["cumulative_sq"], rtol=1e-6)
        assert len(a["blocks"]) == 13 and ("noise_dot" in a) == (mode == "fixed_noise")
        np.testing.assert_array_equal(a["sketch"], b["sketch"])
    assert all(matrices.cpu_checks().values())
