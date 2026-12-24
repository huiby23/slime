"""CPU tests of the pinned framework contracts and paired archive."""

import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import EOS_ID, MODEL_STOP_IDS, paired_stop_probabilities, stop_sc_enabled, top1_sc_enabled
from . import logit_cache, rollout, trainer
from .curvature import FIELDS, row_statistics
from .probability import eos_logprob, reference_error
from .sampler import observe_sampler


def check_cpu(args, plan):
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.managers.io_struct import GenerateReqInput
    from slime.observability import logging_utils
    from slime.utils.ppo_utils import get_pg_loss_type
    from slime_plugins.tim.bf16.checkpoint_policy import eval_log_hook

    mode = plan["config"]["eos_trace"]
    assert mode == os.environ["TIM_EOS_TRACE_MODE"]
    assert get_pg_loss_type(args) == "ppo" and args.advantage_estimator == "grpo"
    assert not any((args.use_tis, args.use_rs, args.use_score_centering, args.use_opsm,
                    args.calculate_per_token_loss, args.use_rollout_logprobs, args.recompute_loss_function,
                    args.custom_pg_loss_reducer_function_path, args.use_kl_loss, args.entropy_coef, args.loss_scale))
    assert args.get_mismatch_metrics
    assert args.custom_rollout_log_function_path == "slime_plugins.tim.eos_trace.rollout.record_training"
    assert args.context_parallel_size == args.tensor_model_parallel_size == args.pipeline_model_parallel_size == 1
    assert args.sglang_tp_size in (None, 1)
    model = Path(args.hf_checkpoint)
    model_config = json.loads((model / "config.json").read_text())
    assert model_config["eos_token_id"] == EOS_ID
    assert tuple(json.loads((model / "generation_config.json").read_text())["eos_token_id"]) == MODEL_STOP_IDS
    paired = mode != "pilot-control"
    curvature = logit_cache.enabled()
    stopped = paired_stop_probabilities()
    phase55 = bool(os.environ.get("TIM_PHASE55"))
    top1 = top1_sc_enabled()
    if stopped:
        assert not args.partial_rollout and not args.dynamic_sampling_filter_path
        assert not args.rollout_stop and not set(args.rollout_stop_token_ids or ()).difference(MODEL_STOP_IDS)
        assert args.over_sampling_batch_size == args.rollout_batch_size
    if paired:
        from slime_plugins.tim.eos_trace.sglang_models.qwen3 import EntryClass

        architecture = json.loads(args.sglang_json_model_override_args)["architectures"][0]
        assert architecture in {cls.__name__ for cls in EntryClass}
        assert Sampler.forward._tim_eos_trace
    if curvature:
        storage = plan["curvature_storage"]
        assert storage["scalars_per_position"] == len(FIELDS)
        assert storage["vocab_size"] == model_config["vocab_size"] == logit_cache.VOCAB_SIZE
        assert not args.partial_rollout and not args.dynamic_sampling_filter_path
        assert args.over_sampling_batch_size == args.rollout_batch_size
        cache_root = logit_cache.root()
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
        assert any(line.split()[4] == str(cache_root) and line.split(" - ")[1].startswith("tmpfs ") for line in mounts)
        assert shutil.disk_usage(cache_root).free >= storage["per_rollout_cache_bytes"]
    payload = {}
    params = dict(temperature=1, top_p=1, top_k=-1, max_new_tokens=2, no_stop_trim=True)
    rollout.request(params, payload, evaluation=False, sample_id=3)
    selected_ids = rollout.selected_ids(3)
    expected_payload = {"token_ids_logprob": selected_ids} if paired else {}
    if top1:
        expected_payload["top_logprobs_num"] = 1
    assert payload == expected_payload
    request = GenerateReqInput(input_ids=[1], sampling_params={"temperature": 1},
                               return_logprob=True, **payload)
    assert request.token_ids_logprob == payload.get("token_ids_logprob")
    if top1:
        assert request.top_logprobs_num == 1

    # Check both near-certain EOS and EOS far outside top-128.
    z = torch.zeros(2, 151936)
    z[0, EOS_ID] = 50
    z[1, EOS_ID] = -25
    exact = eos_logprob(z)
    assert exact[0] < 0 and exact[1] < -30
    numerical_error = reference_error(z, exact)

    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
        "TIM_LOGIT_CACHE_ROOT": directory, "TIM_EOS_TRACE_ROOT": directory,
    }):
        fake_args = SimpleNamespace(save=str(Path(directory) / "checkpoints"), global_batch_size=1, hf_checkpoint=model)
        sample = SimpleNamespace(
            index=3, group_index=1, metadata={}, response_length=0,
            tokens=[1, 2, 7, EOS_ID], status=SimpleNamespace(value="completed"),
            label="1", weight_versions=["1" if stopped or phase55 else "0"], reward=1,
        )
        q = z.clone()
        if curvature:
            q[:, EOS_ID - 1] += 1.25
            _check_curvature_sampler(q, sample.tokens[-2:])
        if stopped or phase55:
            q[:, MODEL_STOP_IDS[1]] = 5.
            selected, head = _check_stop_sampler(q, sample.tokens[-2:], top1=top1)
        else:
            selected = [[[float(value), EOS_ID, None]] + ([[0., 3, None]] if curvature else [])
                        for value in eos_logprob(q)]
        meta = dict(finish_reason=dict(type="stop", matched=EOS_ID), output_token_ids_logprobs=selected)
        if top1:
            meta = _serve_top1_payload(request, meta, head, sample.tokens[-2:])
        rollout.capture(sample, params, meta, sample.tokens[-2:], False)
        sample.response_length = 2
        rollout.record_training(0, fake_args, [sample], None, 0)
        trainer.begin(0, 0)
        if paired:
            logp = torch.tensor([-1., -2.], requires_grad=True)
            old = torch.tensor([-1., -1.])
            advantage = torch.tensor([1., -1.])
            batch = dict(sample_indices=[3], unconcat_tokens=[torch.tensor(sample.tokens)],
                         response_lengths=[2], total_lengths=[4], advantages=[advantage],
                         rollout_mask_sums=[torch.tensor(2)])
            def response(logits, **kwargs):
                return [(logits, torch.tensor(sample.tokens[-2:]))]
            pg_logp, group_p = (trainer.apply_stop_sc(fake_args, batch, z.requires_grad_(), logp, response)
                                if stopped else (logp, None))
            ratio = (pg_logp - old).exp()
            pg_loss = torch.maximum(-ratio * advantage, -ratio.clamp(.8, 1.28) * advantage)
            trainer.observe(
                fake_args, batch, z, pg_logp, [torch.ones(2)], response, stop_logp=group_p,
            )
            pg_loss.mean().backward()
            assert torch.equal(logp.grad, torch.tensor([-.5, 0.]))
        trainer.finish(fake_args, 1)
        with np.load(Path(directory) / "eos-trace/step-0001.npz", allow_pickle=False) as archive:
            assert archive["token_ids"].tolist() == sample.tokens
            assert archive["response_offsets"].tolist() == [0, 2]
            if paired:
                np.testing.assert_array_equal(archive["eos_logp_p"], exact)
                np.testing.assert_array_equal(archive["eos_logp_q"], eos_logprob(q))
                np.testing.assert_array_equal(archive["native_logprob_ascent"], [.5, 0.])
            if curvature:
                expected = row_statistics(z, q.double() - z.double()).float().numpy()
                for field, values in zip(FIELDS, expected, strict=True):
                    np.testing.assert_array_equal(archive[field], values)
                assert not list(Path(directory).glob("sample-*.bin"))
            if phase55:
                for side, logits in (("p", z), ("q", q)):
                    np.testing.assert_array_equal(archive["backup_logp_" + side], eos_logprob(logits, MODEL_STOP_IDS[1]))
                    torch.testing.assert_close(torch.from_numpy(archive["stop_logp_" + side]).exp(),
                                               logits.softmax(-1)[:, list(MODEL_STOP_IDS)].sum(-1))
            if stopped:
                torch.testing.assert_close(torch.from_numpy(archive["stop_logp_q"]).exp(),
                    q.softmax(-1)[:, list(MODEL_STOP_IDS)].sum(-1))
                mode_key = "top1_sc" if top1 else "stop_sc"
                assert json.loads(archive["metadata"].tobytes())[mode_key]["strength"] == 1.
            if top1:
                assert archive["top1_token_ids"].tolist() == [EOS_ID, MODEL_STOP_IDS[1]]
                assert archive["train_top1_token_ids"].tolist() == [EOS_ID, 0]
                for key, logits in (("top1_logp_q", q), ("top1_logp_p", z)):
                    ref = _reference_token_logp(logits, torch.from_numpy(archive["top1_token_ids"]).long())
                    torch.testing.assert_close(torch.from_numpy(archive[key]).double(), ref,
                                               rtol=3e-5, atol=1e-12)
        if top1:
            summary = json.loads((Path(directory) / "eos-trace/top1-sc-steps.jsonl").read_text())
            assert summary["top1_regions"]["different_top1"]["positions"] == 1

        # Exercise the actual Ray eval callback with the initial-update id.
        sample.effective_response_length = sample.response_length
        rollout.capture(sample, params, meta, sample.tokens[-2:], evaluation=True)
        data = {os.environ["TIM_EVAL_DATASET"]: dict(rewards=[1], samples=[sample], truncated=[0])}
        with patch.object(logging_utils, "log") as log:
            assert eval_log_hook(0, fake_args, data) is False
            assert log.call_count == 1
        directory = Path(directory)
        native_eval = json.loads((directory / "evaluations-by-completed-updates.jsonl").read_text())
        eos_eval = json.loads((directory / "eos-trace/evaluation.jsonl").read_text())
        assert native_eval["completed_updates"] == eos_eval["completed_updates"] == 0
        assert native_eval["score"] == eos_eval["reward"] == 1
        assert eos_eval["correct_natural_stop"] == 1 and eos_eval["truncated"] == 0
    checks = _check_stop_sc_gradient() if stop_sc_enabled() else {}
    if phase55:
        checks.update(_check_phase55())
    if top1:
        checks.update(_check_top1_sc_gradient())
        _check_weight_milestones(plan["config"]["checkpoint_milestones"][:2])
        checks.update(top1_sglang_binary_metadata_round_trip=True, top1_checkpoint_publication_passed=True)
    return dict(passed=True, mode=mode, eos_id=EOS_ID, model_stop_ids=MODEL_STOP_IDS,
                fp64_reference_max_abs_error=numerical_error,
                ppo_clip_native_autograd_passed=paired,
                full_vocab_curvature_round_trip_passed=curvature,
                archive_round_trip_passed=True, initial_eval_hook_passed=True, **checks)


def _check_stop_sampler(logits, actions, *, top1):
    def native(_sampler, output, *_args):
        output.next_token_logits.zero_()
        output.next_token_token_ids_logprobs_val = [torch.zeros(2) for _ in logits]
        if top1:
            output.next_token_top_logprobs_val = [torch.zeros(1) for _ in logits]
            output.next_token_top_logprobs_idx = [torch.zeros(1, dtype=torch.long) for _ in logits]
        return torch.tensor(actions)

    sampler = SimpleNamespace(rl_on_policy_target=None, use_ascend_backend=False)
    info = SimpleNamespace(is_all_greedy=False, need_top_k_sampling=False, need_top_p_sampling=False,
                           need_min_p_sampling=False, has_custom_logit_processor=False)
    output = SimpleNamespace(next_token_logits=logits.clone())
    ids = list(MODEL_STOP_IDS)
    sizes = [int(top1)] * len(logits)
    assert observe_sampler(native)(sampler, output, info, True, sizes, [ids, ids],
                                   torch.tensor([1, 2])).tolist() == actions
    selected = [[[float(lp), tok, None] for lp, tok in zip(row, ids, strict=True)]
                for row in output.next_token_token_ids_logprobs_val]
    heads = None
    if top1:
        heads = ([x.tolist() for x in output.next_token_top_logprobs_idx],
                 [x.tolist() for x in output.next_token_top_logprobs_val])
    return selected, heads


def _serve_top1_payload(request, meta, heads, actions):
    """Serialize a completed rollout using the pinned SGLang HTTP metadata path."""
    from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager

    state = ReqState(out_list=[], finished=True, event=None, obj=request, time_stats=None)
    state.output_token_logprobs_idx = actions
    state.output_token_logprobs_val = [-1.] * len(actions)
    state.output_top_logprobs_idx, state.output_top_logprobs_val = heads
    selected = meta.pop("output_token_ids_logprobs")
    state.output_token_ids_logprobs_idx = [[item[1] for item in row] for row in selected]
    state.output_token_ids_logprobs_val = [[item[0] for item in row] for row in selected]
    assert not request.stream and not request.return_text_in_logprobs
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.add_logprob_to_meta_info(
        meta, state, request.top_logprobs_num, request.token_ids_logprob, request.return_text_in_logprobs
    )
    assert meta["output_topk_shape"] == [len(actions), 1]
    assert "output_top_logprobs" not in meta
    return json.loads(json.dumps(meta))


def _reference_token_logp(logits, token_ids):
    z = logits.detach().double().clone()
    index = token_ids[:, None]
    target = z.gather(-1, index).squeeze(-1)
    z.scatter_(-1, index, -torch.inf)
    return -torch.nn.functional.softplus(z.logsumexp(-1) - target)


def _check_top1_sc_gradient():
    from slime.backends.megatron_utils import cp_utils
    from slime.utils.ppo_utils import compute_policy_loss
    from .top1_sc import Top1Margin, deployed_top1, proxy

    z = torch.tensor([[2., 1., 0.], [2., 0., 1.], [0., 5., 4.],
                      [50., 0., 1.], [0., 0., 0.]], requires_grad=True)
    deployed = torch.tensor([[2., 0., 1.], [1., 2., 0.], [1., 2., 0.],
                             [49., 0., 1.], [1., 1., 0.]])
    targets, logq = deployed_top1(deployed)
    assert targets.tolist() == [0, 1, 1, 0, 0]
    torch.testing.assert_close(logq.double(), _reference_token_logp(deployed, targets), rtol=1e-5, atol=1e-28)
    actions = torch.tensor([0, 2, 1, 2, 0])
    native = z.log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
    old = native.detach() + torch.tensor([0., -.6, .5, 0., 0.])
    advantage = torch.tensor([1., 2., -1., -2., 1.])
    masks = [torch.tensor([1., 1.]), torch.tensor([1., 1., 0.])]
    with patch.object(cp_utils.mpu, "get_context_parallel_world_size", return_value=1):
        reduce = cp_utils.get_sum_of_sample_mean([4, 5], [2, 3], masks)
    ppo = getattr(compute_policy_loss, "__wrapped__", compute_policy_loss)
    margin = Top1Margin.apply(z, targets)
    adjusted, logp = proxy(native, margin, logq)
    raw_loss, raw_clip = ppo(old - native, advantage, .2, .28)
    top1_loss, top1_clip = ppo(old - adjusted, advantage, .2, .28)
    assert torch.equal(native, adjusted) and torch.equal(raw_loss, top1_loss) and torch.equal(raw_clip, top1_clip)
    coefficient, raw_grad = torch.autograd.grad(reduce(raw_loss), (native, z), retain_graph=True)
    grad, = torch.autograd.grad(reduce(top1_loss), z, retain_graph=True)
    logp_ref = _reference_token_logp(z, targets)
    logq_ref = _reference_token_logp(deployed, targets)
    complement = z.detach().double().clone().scatter_(-1, targets[:, None], -torch.inf).softmax(-1)
    direction = -complement.scatter(-1, targets[:, None], -1.0)
    expected = (coefficient * (logp_ref.expm1() - logq_ref.expm1()))[:, None] * direction
    torch.testing.assert_close((grad - raw_grad).double(), expected, rtol=3e-5, atol=2e-7)
    observed, = torch.autograd.grad(adjusted[3] - native[3], z, retain_graph=True)
    small = (logp_ref[3].expm1() - logq_ref[3].expm1()) * direction[3]
    torch.testing.assert_close(observed[3].double(), small, rtol=3e-5, atol=1e-28)
    balanced, _ = proxy(native, margin, logp)
    loss, _ = ppo(old - balanced, advantage, .2, .28)
    check, = torch.autograd.grad(reduce(loss), z)
    torch.testing.assert_close(check, raw_grad, rtol=0, atol=0)
    return dict(top1_sc_native_ratio_clip_and_reducer=True, top1_sc_p_equal_q_gradient=True,
                top1_sc_near_certain_gradient_preserved=True,
                top1_sc_gradient_max_abs_error=float(((grad - raw_grad).double() - expected).abs().max()))


def _check_weight_milestones(steps):
    from safetensors.torch import save_file
    from slime.backends.megatron_utils.hf_checkpoint_saver import save_hf_model_to_path
    from slime_plugins.tim.bf16 import checkpoint_policy, weight_milestones

    assert callable(save_hf_model_to_path)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for step in steps:
            rollout_id = step - 1
            pending = root / ".pending"
            model = pending / f"iter_{rollout_id:07d}"
            model.mkdir(parents=True)
            (model / ".metadata").touch()
            (model / "__0_0.distcp").touch()
            (pending / "latest_checkpointed_iteration.txt").write_text(str(rollout_id))
            (pending / "rollout").mkdir()
            (pending / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt").touch()
            weights = pending / "replay-weights"
            weights.mkdir()
            (weights / "config.json").write_text("{}")
            save_file({"weight": torch.ones(1, dtype=torch.bfloat16)}, str(weights / "model.safetensors"))
            weight_milestones.record(weights, step, "test")
            checkpoint_policy.publish_last(root, pending, rollout_id)
            checkpoint_policy.record_evaluation(root, rollout_id, 1., 512)
        assert len(list((root / ".snapshots").iterdir())) == 1
        assert (root / "last").is_dir() and not (root / "best").exists()
        for step in steps:
            info = weight_milestones.validate(root / "periodic" / f"step_{step:07d}", step, verify_payload=True)
            assert info["tensor_count"] == 1


def _check_stop_sc_gradient():
    from slime.backends.megatron_utils import cp_utils
    from slime.utils.ppo_utils import compute_policy_loss
    from .stop_sc import StopMargin, proxy

    z = torch.full((5, 151936), -20.)
    z[:, 0] = 0.7
    z[:, MODEL_STOP_IDS[0]] = 0.1
    z[:, MODEL_STOP_IDS[1]] = 0.5
    z.requires_grad_()
    action = torch.tensor([0, MODEL_STOP_IDS[0], MODEL_STOP_IDS[1], 0, MODEL_STOP_IDS[0]])
    native = z.log_softmax(-1).gather(-1, action[:, None]).squeeze(-1)
    old = native.detach() + torch.tensor([0., -0.6, 0.5, 0., 0.])
    advantage = torch.tensor([1., 2., -1., -2., 1.])
    mask = [torch.tensor([1., 1.]), torch.tensor([1., 1., 0.])]
    with patch.object(cp_utils.mpu, "get_context_parallel_world_size", return_value=1):
        reduce = cp_utils.get_sum_of_sample_mean([4, 5], [2, 3], mask)
    ppo = getattr(compute_policy_loss, "__wrapped__", compute_policy_loss)
    margin = StopMargin.apply(z)
    q = torch.tensor([.25, .2, .6, .8, .3])
    raw_loss, raw_clip = ppo(old - native, advantage, .2, .28)
    adjusted = proxy(native, margin, q)
    sc_loss, sc_clip = ppo(old - adjusted, advantage, .2, .28)
    assert torch.equal(adjusted, native) and torch.equal(raw_loss, sc_loss) and torch.equal(raw_clip, sc_clip)
    coeff, raw_grad = torch.autograd.grad(reduce(raw_loss), (native, z), retain_graph=True)
    sc_grad, = torch.autograd.grad(reduce(sc_loss), z, retain_graph=True)
    group = torch.zeros(z.shape[1], dtype=torch.bool)
    group[list(MODEL_STOP_IDS)] = True
    ref = z.double()
    ref_margin = ref[:, group].logsumexp(-1) - ref[:, ~group].logsumexp(-1)
    expected, = torch.autograd.grad(ref_margin, z, (coeff * (ref_margin.sigmoid() - q)).detach())
    torch.testing.assert_close(sc_grad - raw_grad, expected, rtol=3e-5, atol=2e-7)
    balanced = proxy(native, margin, margin.detach().sigmoid())
    loss, _ = ppo(old - balanced, advantage, .2, .28)
    check, = torch.autograd.grad(reduce(loss), z)
    torch.testing.assert_close(check, raw_grad, rtol=0, atol=0)
    return dict(stop_sc_native_ratio_clip_and_reducer=True, stop_sc_p_equal_q_gradient=True,
                stop_sc_gradient_max_abs_error=float((sc_grad - raw_grad - expected).abs().max()))


def _check_curvature_sampler(logits, sampled_tokens):
    def native(_sampler, output, *_args):
        output.next_token_logits.zero_()  # The native sampler can overwrite logits in-place.
        output.next_token_token_ids_logprobs_val = [torch.zeros(2)]
        return torch.tensor([sampled_tokens[native.offset]])

    sampler = SimpleNamespace(rl_on_policy_target=None, use_ascend_backend=False)
    info = SimpleNamespace(is_all_greedy=False, need_top_k_sampling=False, need_top_p_sampling=False,
                           need_min_p_sampling=False, has_custom_logit_processor=False)
    wrapper = observe_sampler(native)
    for offset, row in enumerate(logits):
        native.offset = offset
        output = SimpleNamespace(next_token_logits=row[None].clone())
        returned = wrapper(sampler, output, info, True, [0], [logit_cache.marker(3)], torch.tensor([offset + 1]))
        assert returned.tolist() == [sampled_tokens[offset]]
        torch.testing.assert_close(output.next_token_token_ids_logprobs_val[0][0], eos_logprob(row[None])[0])
    cached = logit_cache.read(3, 2, sampled_tokens)
    np.testing.assert_array_equal(cached["logits"], logits)

    center = torch.tensor([[.4, .3, .3]], dtype=torch.float64).log().repeat(3, 1)
    direction = torch.tensor([[0., 1., -1.], [1., 0., 0.], [10., 10., 10.]], dtype=torch.float64) * .01
    stats = row_statistics(center, direction, eos_id=0)
    assert (stats[-1] < 0).tolist() == [True, False, False]
    torch.testing.assert_close(stats[-1], stats[-2], rtol=1e-4, atol=1e-13)
    expected = ((center + direction).softmax(-1)[:, 0] + (center - direction).softmax(-1)[:, 0]) / 2 - .4
    torch.testing.assert_close(stats[-1], expected, rtol=1e-8, atol=1e-13)

def _check_phase55():
    from slime_plugins.int8_sim.recipe import INT8Recipe, quantize_per_row
    from slime_plugins.int8_sim.sglang_linear import INT8LinearMethod
    from .phase55 import panel

    assert len(panel()) == 128 and not paired_stop_probabilities()
    gen = torch.Generator().manual_seed(55)
    method = INT8LinearMethod(INT8Recipe(backend="reference"))
    layer = SimpleNamespace(weight=torch.randn(1024, 3072, generator=gen).bfloat16())
    x = torch.randn(2, 3072, generator=gen).bfloat16()
    native = method.apply(layer, x)
    cached = method._weight_cache
    method.use_a16 = True
    def reference():
        qw, sw = quantize_per_row(layer.weight)
        return torch.nn.functional.linear(x.float(), qw.float() * sw).bfloat16()
    protected = method.apply(layer, x)
    assert method._weight_cache is cached and torch.equal(protected, reference())
    assert not torch.equal(native, protected) and method.weight_quantizations == 1
    layer.weight.data.neg_()
    method.invalidate_weight_cache()
    assert method._w8_float is None and method._weight_cache is None
    assert torch.equal(method.apply(layer, x), reference()) and method.weight_quantizations == 2
    method.use_a16 = False
    assert torch.equal(method.apply(layer, x), -native) and method.a16_calls == 2
    return dict(phase55_a16_reference=True, phase55_reload=True, phase55_both_stop_ids=True)
