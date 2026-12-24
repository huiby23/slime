"""CPU-only validation of the final frozen bundle against pinned Slime."""

import dataclasses
import json
import os
import sys
from pathlib import Path

from protocol import DETERMINISTIC_TRAINING_ENV, PAIRED_EOS_MODES, TOP1_SC_MODE, checkpoint_pin_interval


def validate(plan):
    import torch
    from megatron.core.optimizer import OptimizerConfig
    from slime.utils.arguments import parse_args
    from slime.utils.misc import load_function
    from slime_plugins.tim.bf16.train import runtime_protocol_check
    from slime_plugins.tim.bf16.training_validation import expected_optimizer_settings

    if torch.cuda.is_initialized() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Preflight must run without visible CUDA devices")
    sys.argv = ["tim-preflight"] + plan["training_command"][3:]
    args, _ = parse_args(return_restore_plan=True)
    config = plan["config"]
    assert args.sglang_enable_deterministic_inference == config.get("enable_deterministic_inference", False)
    assert args.deterministic_mode == config.get("enable_deterministic_training", False)
    assert args.sglang_max_running_requests == config["rollout"]["max_running_requests"]
    assert args.sglang_mem_fraction_static == config["rollout"]["mem_fraction"]
    if args.deterministic_mode:
        assert torch.are_deterministic_algorithms_enabled()
        assert all(os.environ.get(key) == value for key, value in DETERMINISTIC_TRAINING_ENV.items())
    pin_interval = checkpoint_pin_interval(config)
    assert int(os.environ.get("TIM_PIN_CHECKPOINT_INTERVAL", "0")) == pin_interval
    milestones = config.get("checkpoint_milestones", [])
    assert os.environ.get("TIM_PIN_CHECKPOINT_STEPS", "") == ",".join(map(str, milestones))
    weight_only = config.get("eos_trace") == TOP1_SC_MODE
    last_only = config.get("checkpoint_retention") == "last"
    assert (os.environ.get("TIM_LAST_ONLY") == "1") == last_only
    assert (os.environ.get("TIM_CHECKPOINT_WEIGHT_ONLY_MILESTONES") == "1") == weight_only
    t, o, e = (config[k] for k in ("training", "optimizer", "evaluation"))
    assert args.bf16 and not args.fp8 and not args.fp4
    resume = plan.get("resume")
    reused_initial = None
    if resume:
        from torch.distributed.checkpoint import FileSystemReader

        step = resume["completed_updates"]
        snap = Path("/restore")
        assert args.load == str(snap) and args.start_rollout_id == step
        assert not (args.finetune or args.no_load_optim or args.no_load_rng or args.check_weight_update_equal)
        assert args.hf_checkpoint == plan["paths"]["model_container"]
        assert int((snap / "latest_checkpointed_iteration.txt").read_text()) == step - 1
        keys = FileSystemReader(snap / f"iter_{step-1:07d}").read_metadata().state_dict_metadata
        for suffix in (".param", ".exp_avg", ".exp_avg_sq"):
            assert any(key.startswith("optimizer.") and key.endswith(suffix) for key in keys)
        assert any(key.startswith("rng_state") for key in keys)
        cursor = torch.load(snap / "rollout" / f"global_dataset_state_dict_{step-1}.pt",
                            map_location="cpu", weights_only=False)
        assert cursor["sample_group_index"] == step * t["prompts"]
        assert cursor["sample_index"] == step * t["prompts"] * t["answers"]
        if config.get("shadow_observation") == "matrices":
            from slime_plugins.tim.shadow.archive import check_checkpoint
            check_checkpoint(snap, step - 1)
    else:
        assert args.finetune and args.no_load_optim and args.no_load_rng and args.start_rollout_id == 0
        assert args.hf_checkpoint == plan["paths"]["model_container"]
        if "initial_checkpoint_identity" in plan:
            from slime_plugins.tim.bf16.initial_checkpoint import validate_reused

            reused_initial = validate_reused(plan, args, verify_payload=True)
        else:
            assert args.hf_checkpoint == args.load
    assert args.num_rollout == t["updates"] and args.rollout_batch_size == t["prompts"]
    assert args.n_samples_per_prompt == t["answers"] and args.global_batch_size == t["prompts"] * t["answers"]
    assert args.micro_batch_size == t["micro_batch_size"]
    assert args.rollout_max_response_len == args.eval_max_response_len == t["response_tokens"]
    assert args.lr == args.min_lr == o["lr"] and args.lr_decay_style == "constant" and args.lr_warmup_iters == 0
    assert args.weight_decay == args.start_weight_decay == args.end_weight_decay == o["weight_decay"]
    assert args.adam_beta1 == o["beta1"] and args.adam_beta2 == o["beta2"]
    assert args.eval_interval == e["interval"] and not args.skip_eval_before_train
    assert args.save_interval == t["save_interval"]
    assert not args.use_tis and not args.use_rs and not args.use_stateless_adam
    use_sc = config.get("score_centering", {}).get("enabled", False)
    assert not args.use_rollout_logprobs and args.get_mismatch_metrics == (not use_sc)
    assert args.use_score_centering == use_sc
    sc_validation = None
    if use_sc:
        import hashlib
        import importlib.util
        from slime.utils.ppo_utils import get_pg_loss_type
        from slime.utils.score_centering import score_centering_request, validate_score_centering_args
        from slime_plugins.tim.score_centering.validation import validate_cpu
        validate_score_centering_args(args)
        assert args.score_centering_top_k == 128 and get_pg_loss_type(args) == "reinforce"
        assert not args.custom_tis_function_path
        assert score_centering_request(args, {}) == dict(return_logprob=True, top_logprobs_num=128)
        sc_validation = validate_cpu()
        if "sc_gradient_scope" in config:
            from slime_plugins.tim.score_centering.routing_check import check_cpu
            scope = config["sc_gradient_scope"]
            assert args.custom_megatron_before_train_step_hook_path == f"slime_plugins.tim.score_centering.routing.{scope}_before"
            model_source = Path("/runtime/slime/slime/backends/megatron_utils/model.py").read_text()
            assert "partial(mixed_backward, forward_backward_func, args, optimizer, forward_step)" in model_source
            sc_validation["layer_routing"] = check_cpu(scope)
        from sglang.srt.managers.io_struct import GenerateReqInput
        request = GenerateReqInput(input_ids=[1], sampling_params={"temperature": 1.0},
                                   return_logprob=True, top_logprobs_num=128)
        assert not request.return_text_in_logprobs
        root = Path(importlib.util.find_spec("sglang").origin).parent
        tokenizer = root / "srt/managers/tokenizer_manager.py"
        source = tokenizer.read_text()
        assert all(key in source for key in ("output_topk_token_ids", "output_topk_log_probs", "output_topk_shape"))
        sc_validation["sampler_binary_api_source_sha256"] = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        sc_validation["sampler_topk_request_constructed"] = True
    assert args.colocate == config["topology"]["colocate"] and not args.offload_train and not args.offload_rollout
    optimizer = OptimizerConfig(
        **{
            field.name: getattr(args, field.name)
            for field in dataclasses.fields(OptimizerConfig)
            if hasattr(args, field.name)
        }
    )
    assert optimizer.decoupled_weight_decay and args.optimizer == "adam"
    assert callable(load_function(args.custom_megatron_before_train_step_hook_path))
    assert callable(load_function(args.custom_eval_rollout_log_function_path))
    if config["trainer"] == "nvfp4_sim":
        assert args.custom_model_provider_path == "slime_plugins.nvfp4_sim.megatron.model_provider"
        assert callable(load_function(args.custom_model_provider_path))
    elif config["trainer"] == "int8_sim":
        assert args.custom_model_provider_path == "slime_plugins.int8_sim.megatron.model_provider"
        assert callable(load_function(args.custom_model_provider_path))
    else:
        assert not args.custom_model_provider_path
    override = json.loads(args.sglang_json_model_override_args or "{}")
    mode = config["rollout"]["precision"]
    noise_validation = None
    eos_check = None
    eos_sampler = ("slime_plugins.tim.eos_trace.sglang_models"
                   if config.get("eos_trace") in PAIRED_EOS_MODES else None)
    if mode == "bf16":
        assert not override and not os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE")
    elif mode == "nvfp4_sim":
        assert override["architectures"] == ["NVFP4SimQwen3ForCausalLM"]
        assert override["nvfp4_sim_quantize_weights"] and override["nvfp4_sim_quantize_activations"]
        assert override["nvfp4_sim_weight_cache"] and override["nvfp4_sim_reference_arithmetic"]
        assert os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] == "slime_plugins.tim.nvfp4_models"
    elif mode == "int8_sim":
        assert override["architectures"] == ["INT8SimQwen3ForCausalLM"]
        assert override["int8_sim_backend"] == "native" and override["int8_sim_weight_cache"]
        assert override["int8_sim_include_output_layer"]
        assert os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] == (eos_sampler or "slime_plugins.int8_sim.sglang_models")
        assert os.environ["INT8_SIM_GEMM_BACKEND"] == "native"
        from slime_plugins.int8_sim.sglang_models.qwen3 import INT8SimQwen3ForCausalLM
        assert callable(INT8SimQwen3ForCausalLM)
        if config["trainer"] == "bf16":
            assert not os.environ.get("INT8_TRAIN_AUDIT_PATH")
            assert args.eval_function_path == "slime_plugins.int8_sim.eval.generate_rollout"
            assert override["int8_sim_control_path"] == "/output/int8-control.json"
            assert callable(load_function(args.eval_function_path))
    else:
        from prepare_noise_bank import source_identity, verify_bank

        assert override["fixed_noise_scale"] == config["noise"]["sigma"]
        assert args.eval_function_path == "slime_plugins.tim.fixed_noise.eval.generate_rollout"
        assert os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] == (eos_sampler or "slime_plugins.tim.fixed_noise.sglang_models")
        bank = verify_bank(
            Path("/noise-bank"), source_identity(Path(args.hf_checkpoint)),
            config["noise"]["seed"], config["noise"]["distribution"],
        )
        noise_validation = dict(
            passed=True,
            seed=bank["seed"],
            canonical_tensors=bank["canonical_tensor_count"],
            elementcount=bank["elementcount"],
            runtime_scale=config["noise"]["sigma"],
            noise_distribution=bank.get("noise_distribution", "relative_initial"),
        )
    if "eos_trace" in config:
        from slime_plugins.tim.eos_trace.validation import check_cpu

        eos_check = check_cpu(args, plan)
    shadow = None
    if config.get("shadow_observation"):
        from slime_plugins.tim.shadow.observe import cpu_checks
        from slime_plugins.tim.shadow.probes import after_sync
        assert callable(after_sync) and not args.use_score_centering
        assert "observe.before_update" in Path("/runtime/slime/slime/backends/megatron_utils/model.py").read_text()
        shadow = cpu_checks()
        if config.get("shadow_observation") == "length":
            from slime_plugins.tim.length.validation import preflight
            shadow.update(preflight(args, mode))
            if plan["environment"].get("TIM_PHASE51_ARM"):
                from slime_plugins.tim.history.online import cpu_transition_check
                from megatron.core.optimizer.clip_grads import get_grad_norm_fp32
                arm = plan["environment"]["TIM_PHASE51_ARM"]
                assert os.environ["TIM_PHASE51_ARM"] == arm == config["name"].split("_")[-1].upper()
                assert args.num_rollout == 100 and args.clip_grad == 1 and callable(get_grad_norm_fp32)
                shadow.update(cpu_transition_check(arm))
            if config["name"] in ("gsm8k_1to5_phase51_int8","gsm8k_1to5_phase51_xa"):
                from slime_plugins.tim.history.validation import cpu_check
                assert os.environ["TIM_PHASE51"] == "1" and args.num_rollout == 100
                shadow.update(cpu_check())
        if config.get("shadow_observation") == "matrices":
            from slime_plugins.tim.shadow import matrices
            from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
            assert callable(DistributedOptimizer._get_model_param_range_map)
            assert callable(load_function(args.custom_rollout_log_function_path))
            assert args.score_centering_top_k == 128 and os.environ["TIM_MATRIX_OBSERVATION"] == mode
            assert args.eval_interval == args.save_interval
            assert not e["early_updates"]
            shadow.update(matrices.cpu_checks())
    from slime.observability.tensorboard_utils import SummaryWriter

    assert SummaryWriter is not None and args.use_tensorboard
    protocol = runtime_protocol_check(args, "/runtime/slime/train.py")
    assert not torch.cuda.is_initialized(), "CPU preflight initialized CUDA"
    return dict(
        passed=True,
        resume_completed_updates=resume["completed_updates"] if resume else None,
        gpu_jobs_launched=0,
        enable_deterministic_inference=args.sglang_enable_deterministic_inference,
        enable_deterministic_training=args.deterministic_mode,
        rollout_max_running_requests=args.sglang_max_running_requests,
        checkpoint_retention=dict(keep_best=not (weight_only or last_only), keep_last=True, periodic_interval=pin_interval or None,
                                  **({"milestone_format": "hf-bf16"} if weight_only else {}),
                                  **({"milestones": milestones} if milestones else {})),
        **({"reused_initial_checkpoint": reused_initial} if reused_initial else {}),
        shadow_observation=config.get("shadow_observation"),
        cuda_initialized=False,
        source_bundle_sha256=plan["source_bundle_sha256"],
        image_id=plan["image_id"],
        training_precision=config["trainer"],
        rollout_precision=mode,
        evaluation_precision=e["precision"],
        optimizer=expected_optimizer_settings(args),
        protocol=protocol,
        dataset=plan["data"],
        noise_validation=noise_validation,
        score_centering_validation=sc_validation,
        shadow_cpu_checks=shadow,
        eos_trace_cpu_checks=eos_check,
    )
