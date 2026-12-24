"""Strict experiment configuration and native Slime command construction.

This module uses the standard library only. Dataset/model/output locations and
physical GPU selection belong to the launch command, not versioned presets.
"""

import copy
import json
import math
from pathlib import Path

SLIME_COMMIT = "0b0c277d5b4cc66efc3b6db269e2e5184e8f3b1e"
CHECKPOINT_RETENTIONS = ("best-last", "every-25", "last")
STOP_SC_MODE = "stop-sc"
ONLINE_51 = {f"gsm8k_1to5_phase51_{code.lower()}": code for code in ("XA","XT","XB","XE")}
PHASE55 = {"gsm8k_1to5_phase55_a16": "a16", "gsm8k_1to5_phase55_check": "check"}
TOP1_SC_MODE = "top1-sc"
PARTIAL_SC_MODES = (STOP_SC_MODE, TOP1_SC_MODE)
PAIRED_EOS_MODES = ("paired", "paired-curvature", *PARTIAL_SC_MODES)
LOGIT_CACHE_ROOT = "/tim-logits-cache"
CURVATURE_VOCAB_SIZE = 151936
CURVATURE_FIELDS = 7
SECTIONS = {
    "schema_version": None,
    "name": None,
    "trainer": None,
    "rollout": {"precision", "temperature", "top_p", "top_k", "mem_fraction", "max_running_requests"},
    "training": {"updates", "prompts", "answers", "micro_batch_size", "response_tokens", "context_tokens", "seed", "save_interval"},
    "optimizer": {"lr", "weight_decay", "beta1", "beta2"},
    "evaluation": {"interval", "early_updates", "retain_early", "precision"},
    "topology": {"colocate", "sampler_replicas"},
    "noise": {"sigma", "seed", "distribution"},
    "data": {"dataset", "screening", "train_questions", "eval_questions", "screen_samples", "min_correct", "max_correct"},
    "runtime": {"image", "slime_commit", "cpus", "memory_gib"},
    "score_centering": {"enabled", "top_k"},
    "sc_gradient_scope": None,
    "shadow_observation": None,
    "eos_trace": None,
    "enable_deterministic_inference": None,
    "enable_deterministic_training": None,
    "checkpoint_retention": None,
    "checkpoint_milestones": None,
}
OPTIONAL_SECTIONS = {
    "score_centering", "shadow_observation", "enable_deterministic_inference", "enable_deterministic_training",
    "checkpoint_retention", "checkpoint_milestones", "sc_gradient_scope", "eos_trace",
}
DETERMINISTIC_TRAINING_ENV = {
    "NCCL_ALGO": "Ring",
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}


def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path, overrides=(), _parents=()):
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError("Configuration inheritance cycle: " + str(path))
    raw = json.loads(path.read_text())
    parent = raw.pop("extends", None)
    config = merge(load_config(path.parent / parent, _parents=_parents + (path,)), raw) if parent else raw
    # Old presets remain the historical relative-weight experiment.
    if isinstance(config.get("noise"), dict):
        config["noise"].setdefault("distribution", "relative_initial")
    for expression in overrides:
        key, separator, value = expression.partition("=")
        if not separator:
            raise ValueError("Overrides require section.key=JSON_VALUE")
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                raise ValueError("Unknown configuration key: " + key)
            target = target[part]
        if parts[-1] not in target:
            raise ValueError("Unknown configuration key: " + key)
        target[parts[-1]] = json.loads(value)
    validate_config(config)
    return config


def checkpoint_pin_interval(config):
    retention = config.get("checkpoint_retention")
    if retention == "every-25":
        return 25
    if retention is None and config.get("shadow_observation") == "matrices":
        return config["evaluation"]["interval"]
    return 0


def curvature_storage(config):
    train = config["training"]
    samples = train["prompts"] * train["answers"]
    positions = samples * train["response_tokens"]
    cache_bytes = positions * (4 * CURVATURE_VOCAB_SIZE + 8)
    gib = 2**30
    return dict(
        vocab_size=CURVATURE_VOCAB_SIZE, scalars_per_position=CURVATURE_FIELDS,
        per_rollout_cache_bytes=cache_bytes, tmpfs_gib=(cache_bytes + gib - 1) // gib + 1,
        archive_bytes_upper_bound=positions * train["updates"] * CURVATURE_FIELDS * 4,
    )


def validate_config(config):
    if set(config) - SECTIONS.keys() or SECTIONS.keys() - OPTIONAL_SECTIONS - set(config):
        raise ValueError("Missing/unknown configuration sections: " + str(set(config) ^ set(SECTIONS)))
    for section, keys in SECTIONS.items():
        if section in OPTIONAL_SECTIONS and section not in config:
            continue
        if keys is not None and (not isinstance(config[section], dict) or set(config[section]) != keys):
            raise ValueError("Missing/unknown keys in " + section)
    if (
        type(config["schema_version"]) is not int
        or config["schema_version"] != 1
        or config["runtime"]["slime_commit"] != SLIME_COMMIT
    ):
        raise ValueError("This protocol requires schema1 and its pinned Slime commit")
    if not isinstance(config["runtime"]["image"], str) or not config["runtime"]["image"].strip():
        raise ValueError("runtime.image must name a locally available Docker image")
    if (
        not isinstance(config["name"], str)
        or not config["name"]
        or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in config["name"])
    ):
        raise ValueError("Experiment name must use letters, digits, '-' or '_'")
    if config["trainer"] not in ("bf16", "nvfp4_sim", "int8_sim"):
        raise ValueError("Unsupported trainer precision")
    if type(config.get("enable_deterministic_inference", False)) is not bool:
        raise ValueError("enable_deterministic_inference must be boolean")
    if type(config.get("enable_deterministic_training", False)) is not bool:
        raise ValueError("enable_deterministic_training must be boolean")
    if "checkpoint_retention" in config and config["checkpoint_retention"] not in CHECKPOINT_RETENTIONS:
        raise ValueError(f"checkpoint_retention must be one of {CHECKPOINT_RETENTIONS}")
    length = config.get("shadow_observation") == "length"
    if config["name"] == "gsm8k_1to5_phase51_int8" or config["name"] in ONLINE_51:
        if (not length or config["training"]["updates"] != 100 or config["training"]["seed"] != 42
                or config["rollout"]["precision"] != "int8_sim" or config["rollout"]["max_running_requests"] != 32
                or config["optimizer"] != dict(lr=3e-6, weight_decay=.01, beta1=.9, beta2=.98)):
            raise ValueError("Phase 5.1 requires 100 W8A8 updates with the original AdamW schedule")
    phase55 = PHASE55.get(config["name"])
    if phase55:
        t = config["training"]
        steps, interval = (300, 25) if phase55 == "a16" else (3, 3)
        if not (config.get("enable_deterministic_inference") and config.get("enable_deterministic_training")
                and config.get("eos_trace") == "paired" and config["rollout"]["precision"] == "int8_sim"
                and config["rollout"]["max_running_requests"] == 32 and config["data"]["dataset"] == "gsm8k"
                and t == dict(updates=steps, save_interval=interval, prompts=16, answers=8, micro_batch_size=1,
                              seed=42, response_tokens=1024, context_tokens=2048)
                and config["evaluation"] == dict(interval=interval, early_updates=0, retain_early=0, precision="bf16")
                and config["optimizer"] == dict(lr=3e-6, weight_decay=.01, beta1=.9, beta2=.98)):
            raise ValueError("Phase 5.5 requires the pinned native GRPO schedule")
    if (config.get("checkpoint_retention") == "last") != (length or bool(phase55)):
        raise ValueError("Last-only retention is reserved for Phase 5 length runs and Phase 5.5")
    sc = config.get("score_centering", {"enabled": False, "top_k": 128})
    if type(sc["enabled"]) is not bool or type(sc["top_k"]) is not int or sc["top_k"] != 128:
        raise ValueError("This SC reproduction requires an explicit boolean and top_k=128")
    if "sc_gradient_scope" in config:
        if (not sc["enabled"] or config["sc_gradient_scope"] not in ("mlp", "attn")
            or config["rollout"]["precision"] not in ("fixed_noise", "int8_sim")
            or not config["topology"]["colocate"] or config["topology"]["sampler_replicas"] != 1):
            raise ValueError("Module-specific SC requires a single colocated noise or INT8 actor with SC enabled")
    if sc["enabled"] and (config["trainer"] != "bf16" or config["rollout"]["precision"] not in ("bf16", "int8_sim", "fixed_noise")
                          or config["rollout"]["temperature"] != 1 or config["rollout"]["top_p"] != 1
                          or config["rollout"]["top_k"] != -1):
        raise ValueError("SC requires native BF16 training and untruncated temperature-1 rollout")
    mode = config["rollout"]["precision"]
    if "eos_trace" in config:
        rollout = config["rollout"]
        if (config["eos_trace"] not in (*PAIRED_EOS_MODES, "pilot-control") or sc["enabled"]
                or "shadow_observation" in config or config["trainer"] != "bf16"
                or mode not in ("fixed_noise", "int8_sim") or not config["topology"]["colocate"]
                or (rollout["temperature"], rollout["top_p"], rollout["top_k"]) != (1, 1, -1)):
            raise ValueError("EOS trace requires a native, untruncated single-card BF16 TIM run")
        if config["eos_trace"] == "pilot-control" and config["training"]["updates"] != 1:
            raise ValueError("The EOS trace control is a one-update pilot")
        if config["eos_trace"] == "paired-curvature":
            train = config["training"]
            if train["updates"] * train["prompts"] * train["answers"] > 151645:
                raise ValueError("The paired-curvature sample IDs must fit below the selected EOS token ID")
    if "shadow_observation" in config:
        matrix = config["shadow_observation"] == "matrices"
        if (not (matrix or length or config["shadow_observation"] is True) or sc["enabled"] or config["trainer"] != "bf16"
            or mode not in (("int8_sim", "fixed_noise") if matrix or length else ("fixed_noise",))
            or config["rollout"]["temperature"] != 1 or config["rollout"]["top_p"] != 1
            or config["rollout"]["top_k"] != -1 or config["training"]["micro_batch_size"] != 1):
            raise ValueError("Shadow measurement requires uncentered single-card BF16 training with supported rollout precision")
        if length:
            t = config["training"]
            if (not config.get("enable_deterministic_inference") or not config.get("enable_deterministic_training")
                    or not config["topology"]["colocate"] or config["topology"]["sampler_replicas"] != 1
                    or (t["prompts"], t["answers"], t["response_tokens"], t["save_interval"]) != (16, 8, 1024, 25)
                    or config["evaluation"]["interval"] != 25 or config["evaluation"]["retain_early"]
                    or config["data"]["dataset"] != "gsm8k"):
                raise ValueError("Length probes require deterministic colocated 16x8 GSM8K and 25-step last saves")
    if config["noise"]["distribution"] not in ("relative_initial", "isotropic"):
        raise ValueError("Unsupported fixed-noise distribution")
    if mode not in ("bf16", "nvfp4_sim", "int8_sim", "fixed_noise"):
        raise ValueError("Unsupported rollout precision")
    clean_evaluation = mode == "fixed_noise" or (mode == "int8_sim" and config["trainer"] == "bf16")
    expected_eval = "bf16" if clean_evaluation else mode
    if config["evaluation"]["precision"] != expected_eval:
        raise ValueError("Evaluation precision must be explicit and consistent with the selected integration")
    train, ev, topo = config["training"], config["evaluation"], config["topology"]
    integers = [
        train[k] for k in ("updates", "prompts", "answers", "micro_batch_size", "response_tokens", "context_tokens", "save_interval")
    ]
    integers += [ev["interval"], topo["sampler_replicas"], config["runtime"]["cpus"], config["runtime"]["memory_gib"]]
    if any(type(x) is not int or x <= 0 for x in integers):
        raise ValueError("Batch, length, interval, topology and resource sizes must be positive integers")
    if "checkpoint_milestones" in config:
        pins = config["checkpoint_milestones"]
        if (not isinstance(pins, list) or not pins
                or any(type(step) is not int or not 0 < step <= train["updates"]
                       or step % train["save_interval"] for step in pins)
                or pins != sorted(set(pins)) or config.get("checkpoint_retention") != "best-last"):
            raise ValueError("Checkpoint milestones must be sorted unique completed save steps with best-last retention")
    if config.get("eos_trace") in PARTIAL_SC_MODES:
        if (train["micro_batch_size"] != 1 or topo["sampler_replicas"] != 1
                or not config.get("enable_deterministic_training") or not config.get("enable_deterministic_inference")
                or train["save_interval"] != ev["interval"] or ev["early_updates"] or ev["retain_early"]):
            raise ValueError("Partial SC requires the deterministic Phase 3.5 single-card PPO protocol")
    if config.get("eos_trace") == TOP1_SC_MODE and not config.get("checkpoint_milestones"):
        raise ValueError("Top-1 SC requires configured weight milestones")
    for value in (ev["early_updates"], ev["retain_early"], train["seed"], config["noise"]["seed"]):
        if type(value) is not int or value < 0:
            raise ValueError("Seeds and early-update counts must be nonnegative integers")
    if not ev["early_updates"] <= ev["retain_early"] <= train["updates"]:
        raise ValueError("Early checkpoint retention must cover every early evaluation")
    if ev["interval"] % train["save_interval"] or (ev["early_updates"] and train["save_interval"] != 1):
        raise ValueError("Every evaluation must have a matching complete checkpoint")
    if config.get("checkpoint_retention") == "best-last" and ev["retain_early"]:
        raise ValueError("best-last retention is incompatible with retaining early checkpoints")
    if checkpoint_pin_interval(config) % train["save_interval"]:
        raise ValueError("Every retained periodic checkpoint must have a matching save")
    if train["updates"] > ev["early_updates"] and train["updates"] % ev["interval"]:
        raise ValueError(
            "The final update must have an evaluation: choose a dividing interval or cover it with early_updates"
        )
    if train["response_tokens"] >= train["context_tokens"]:
        raise ValueError("Context must leave space for the question")
    if train["prompts"] * train["answers"] % train["micro_batch_size"]:
        raise ValueError("Global batch size must be divisible by micro batch size")
    if type(topo["colocate"]) is not bool or (topo["colocate"] and topo["sampler_replicas"] != 1):
        raise ValueError("Colocated baseline supports exactly one sampler")
    if mode == "fixed_noise" and (not topo["colocate"] or config["trainer"] != "bf16"):
        raise ValueError("Fixed noise currently requires one colocated sampler and clean BF16 training")
    if config["trainer"] == "nvfp4_sim" and mode != "nvfp4_sim":
        raise ValueError("The simulated-training preset uses matching simulated rollout")
    if config["trainer"] == "int8_sim" and mode != "int8_sim":
        raise ValueError("INT8 training requires the matching INT8 rollout recipe")
    opt = config["optimizer"]
    numeric = list(opt.values()) + [
        config["noise"]["sigma"],
        config["rollout"]["temperature"],
        config["rollout"]["top_p"],
        config["rollout"]["mem_fraction"],
    ]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in numeric):
        raise ValueError("Numeric settings must be finite")
    if opt["lr"] <= 0 or opt["weight_decay"] < 0 or not all(0 <= opt[k] < 1 for k in ("beta1", "beta2")):
        raise ValueError("Invalid AdamW hyperparameters")
    if not 0 <= config["noise"]["sigma"] <= 1:
        raise ValueError("Noise sigma must be in [0,1]")
    if (
        config["rollout"]["temperature"] <= 0
        or not 0 < config["rollout"]["top_p"] <= 1
        or not 0 < config["rollout"]["mem_fraction"] < 1
    ):
        raise ValueError("Invalid rollout sampling/memory setting")
    if type(config["rollout"]["top_k"]) is not int or config["rollout"]["top_k"] == 0:
        raise ValueError("Rollout top_k must be -1 or positive")
    if (
        config["rollout"]["top_k"] < -1
        or type(config["rollout"]["max_running_requests"]) is not int
        or config["rollout"]["max_running_requests"] <= 0
    ):
        raise ValueError("Invalid rollout top_k or concurrency")
    data = config["data"]
    if data["dataset"] not in ("gsm8k", "math") or data["screening"] not in ("correct_count", "none"):
        raise ValueError("Unsupported dataset or screening policy")
    for key in ("train_questions", "eval_questions"):
        if data[key] is not None and (type(data[key]) is not int or data[key] <= 0):
            raise ValueError("Expected dataset counts must be positive integers or null")
    if not (
        type(data["screen_samples"]) is int
        and type(data["min_correct"]) is int
        and type(data["max_correct"]) is int
        and 0 <= data["min_correct"] <= data["max_correct"] <= data["screen_samples"]
    ):
        raise ValueError("Invalid data screening bounds")
    if data["screening"] == "none" and any(data[key] != 0 for key in ("screen_samples", "min_correct", "max_correct")):
        raise ValueError("Unscreened datasets must declare zero screening counts")
    return config


def gpu_count(config):
    return 1 if config["topology"]["colocate"] else 1 + config["topology"]["sampler_replicas"]


def native_command(config, model="/model", output="/output"):
    """One optimizer update per prompt group; optional native top-128 SC."""
    validate_config(config)
    t, o, r, e, p = (config[k] for k in ("training", "optimizer", "rollout", "evaluation", "topology"))
    use_sc = config.get("score_centering", {}).get("enabled", False)
    command = ["python", "-m", "slime_plugins.tim.bf16.train"]

    def add(flag, value=None):
        command.append("--" + flag)
        if value is not None:
            command.append(str(value))

    for key, value in {
        "actor-num-nodes": 1,
        "actor-num-gpus-per-node": 1,
        "rollout-num-gpus": p["sampler_replicas"],
        "rollout-num-gpus-per-engine": 1,
        "num-layers": 28,
        "hidden-size": 1024,
        "ffn-hidden-size": 3072,
        "num-attention-heads": 16,
        "num-query-groups": 8,
        "normalization": "RMSNorm",
        "norm-epsilon": "1e-6",
        "rotary-base": 1000000,
        "vocab-size": 151936,
        "kv-channels": 128,
        "hf-checkpoint": model,
        "load": model,
        "prompt-data": "/datasets/train.jsonl",
        "input-key": "prompt",
        "label-key": "label",
        "apply-chat-template-kwargs": '{"enable_thinking":false}',
        "rm-type": "math",
        "num-rollout": t["updates"],
        "rollout-batch-size": t["prompts"],
        "n-samples-per-prompt": t["answers"],
        "rollout-max-response-len": t["response_tokens"],
        "rollout-max-context-len": t["context_tokens"],
        "rollout-temperature": r["temperature"],
        "rollout-top-p": r["top_p"],
        "rollout-top-k": r["top_k"],
        "rollout-seed": t["seed"],
        "seed": t["seed"],
        "global-batch-size": t["prompts"] * t["answers"],
        "micro-batch-size": t["micro_batch_size"],
        "seq-length": t["context_tokens"],
        "advantage-estimator": "grpo",
        "kl-coef": 0,
        "kl-loss-coef": 0,
        "entropy-coef": 0,
        "eps-clip": 0.2,
        "eps-clip-high": 0.28,
        "optimizer": "adam",
        "lr": o["lr"],
        "min-lr": o["lr"],
        "lr-decay-style": "constant",
        "lr-warmup-iters": 0,
        "lr-decay-iters": t["updates"],
        "weight-decay": o["weight_decay"],
        "weight-decay-incr-style": "constant",
        "adam-beta1": o["beta1"],
        "adam-beta2": o["beta2"],
        "tensor-model-parallel-size": 1,
        "pipeline-model-parallel-size": 1,
        "context-parallel-size": 1,
        "expert-model-parallel-size": 1,
        "expert-tensor-parallel-size": 1,
        "attention-dropout": 0,
        "hidden-dropout": 0,
        "attention-backend": "flash",
        "sglang-mem-fraction-static": r["mem_fraction"],
        "sglang-context-length": t["context_tokens"],
        "sglang-max-running-requests": r["max_running_requests"],
        "sglang-attention-backend": "flashinfer",
        "sglang-chunked-prefill-size": -1,
        "custom-tis-function-path": "examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp",
        "custom-config-path": output + "/mismatch.json",
        "eval-interval": e["interval"],
        "n-samples-per-eval-prompt": 1,
        "eval-temperature": 1,
        "eval-top-p": 1,
        "eval-top-k": 1,
        "eval-max-response-len": t["response_tokens"],
        "eval-max-context-len": t["context_tokens"],
        "save": output + "/checkpoints",
        "save-interval": t["save_interval"],
        "num-gpus-per-node": gpu_count(config),
        "rollout-data-transport": "object-store",
        "custom-eval-rollout-log-function-path": "slime_plugins.tim.bf16.checkpoint_policy.eval_log_hook",
        "tb-project-name": "tim",
        "tb-experiment-name": config["name"],
    }.items():
        add(key, value)
    dataset = "math500" if config["data"]["dataset"] == "math" else "gsm8k"
    command.extend(["--eval-prompt-data", dataset, "/datasets/eval.jsonl"])
    for flag in (
        "swiglu",
        "group-query-attention",
        "use-rotary-position-embeddings",
        "disable-bias-linear",
        "qk-layernorm",
        "no-load-optim",
        "no-load-rng",
        "finetune",
        "bf16",
        "apply-chat-template",
        "rollout-shuffle",
        "accumulate-allreduce-grads-in-fp32",
        "attention-softmax-in-fp32",
        "sglang-disable-prefill-cuda-graph",
        "sglang-disable-decode-cuda-graph",
        "get-mismatch-metrics",
        "no-offload-train",
        "no-offload-rollout",
        "sglang-disable-radix-cache",
        "sglang-disable-overlap-schedule",
        "use-tensorboard",
    ):
        add(flag)
    if p["colocate"]:
        add("colocate")
        add("check-weight-update-equal")
    else:
        for key, value in {
            "update-weight-mode": "full",
            "update-weight-transport": "nccl",
            "router-policy": "round_robin",
        }.items():
            add(key, value)
    hook = "slime_plugins.tim.bf16.training_validation.before_train_step"
    if use_sc:
        # Native SC forbids the legacy custom mismatch-metric path. Neither
        # TIS nor RS is enabled; use the native unweighted REINFORCE correction.
        command.remove("--get-mismatch-metrics")
        index = command.index("--custom-tis-function-path")
        del command[index:index + 2]
        add("pg-loss-type", "reinforce")
        add("use-score-centering")
        add("score-centering-top-k", config["score_centering"]["top_k"])
        hook = "slime_plugins.tim.score_centering.audit.before_train_step"
        if "sc_gradient_scope" in config:
            hook = f"slime_plugins.tim.score_centering.routing.{config['sc_gradient_scope']}_before"
    if config["trainer"] == "nvfp4_sim":
        add("custom-model-provider-path", "slime_plugins.nvfp4_sim.megatron.model_provider")
        hook = "slime_plugins.nvfp4_sim.training_validation.before_train_step"
    elif config["trainer"] == "int8_sim":
        add("custom-model-provider-path", "slime_plugins.int8_sim.megatron.model_provider")
        hook = "slime_plugins.int8_sim.training_audit.before_train_step"
    add("custom-megatron-before-train-step-hook-path", hook)
    if r["precision"] == "nvfp4_sim":
        override = dict(
            architectures=["NVFP4SimQwen3ForCausalLM"],
            nvfp4_sim_reference_arithmetic=True,
            nvfp4_sim_weight_cache=True,
            nvfp4_sim_include_output_layer=True,
            nvfp4_sim_quantize_weights=True,
            nvfp4_sim_quantize_activations=True,
            nvfp4_sim_audit_path=output + "/rollout-quantization.json",
        )
        add("sglang-json-model-override-args", json.dumps(override))
    elif r["precision"] == "int8_sim":
        override = dict(
            architectures=["INT8SimQwen3ForCausalLM"],
            int8_sim_backend="native",
            int8_sim_weight_cache=True,
            int8_sim_include_output_layer=True,
            int8_sim_audit_path=output + "/int8-rollout-quantization.json",
        )
        if e["precision"] == "bf16":
            override["int8_sim_control_path"] = output + "/int8-control.json"
            add("eval-function-path", "slime_plugins.int8_sim.eval.generate_rollout")
        add("sglang-json-model-override-args", json.dumps(override))
    elif r["precision"] == "fixed_noise":
        override = dict(
            architectures=["FixedNoiseQwen3ForCausalLM"],
            fixed_noise_scale=config["noise"]["sigma"],
            fixed_noise_distribution=config["noise"]["distribution"],
            fixed_noise_bank_manifest="/noise-bank/manifest.json",
            fixed_noise_audit_path=output + "/noise-audit.json",
            fixed_noise_control_path=output + "/noise-control.json",
        )
        add("sglang-json-model-override-args", json.dumps(override))
        add("eval-function-path", "slime_plugins.tim.fixed_noise.eval.generate_rollout")
    if config.get("shadow_observation") == "length":
        add("rollout-function-path", "slime_plugins.tim.length.rollout.generate_rollout")
        add("score-centering-top-k", 128)
    elif config.get("shadow_observation") == "matrices":
        add("custom-rollout-log-function-path", "slime_plugins.tim.shadow.archive.record_train_answers")
        add("score-centering-top-k", 128)
    if "eos_trace" in config:
        add("custom-rollout-log-function-path", "slime_plugins.tim.eos_trace.rollout.record_training")
    if config.get("enable_deterministic_inference"):
        add("sglang-enable-deterministic-inference")
    if config.get("enable_deterministic_training"):
        add("deterministic-mode")
    return command


def runtime_environment(config, model="/model"):
    env = {
        "PYTHONPATH": "/runtime/extensions:/runtime/slime:/root/Megatron-LM",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "MAX_JOBS": "4",
        "CMAKE_BUILD_PARALLEL_LEVEL": "4",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "NCCL_NVLS_ENABLE": "0",
        "RAY_USAGE_STATS_ENABLED": "0",
        "WANDB_MODE": "offline",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "QWEN3_06B_PATH": model,
        "TIM_EARLY_EVAL_UPDATES": str(config["evaluation"]["early_updates"]),
        "TIM_RETAIN_EARLY_CHECKPOINTS": str(config["evaluation"]["retain_early"]),
        "TIM_EVAL_DATASET": "math500" if config["data"]["dataset"] == "math" else "gsm8k",
        "TENSORBOARD_DIR": "/output/tensorboard",
        "TMPDIR": "/output/tmp/work",
        "RAY_TMPDIR": "/output/tmp/ray",
        "WANDB_DIR": "/output/logs",
        "WANDB_CACHE_DIR": "/output/cache/wandb",
    }
    if config.get("enable_deterministic_training"):
        env.update(DETERMINISTIC_TRAINING_ENV)
    for key, folder in {
        "HF_HOME": "hf",
        "PIP_CACHE_DIR": "pip",
        "TORCH_HOME": "torch",
        "TORCH_EXTENSIONS_DIR": "extensions",
        "TRITON_CACHE_DIR": "triton",
        "FLASHINFER_CACHE_DIR": "flashinfer",
        "FLASHINFER_WORKSPACE_BASE": "flashinfer-workspace",
        "XDG_CACHE_HOME": "xdg",
        "CUDA_CACHE_PATH": "cuda",
        "TORCHINDUCTOR_CACHE_DIR": "inductor",
    }.items():
        env[key] = "/output/cache/" + folder
    mode = config["rollout"]["precision"]
    if mode == "nvfp4_sim":
        env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "slime_plugins.tim.nvfp4_models"
    elif mode == "int8_sim":
        env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "slime_plugins.int8_sim.sglang_models"
        env["INT8_SIM_GEMM_BACKEND"] = "native"
        if config["name"] in PHASE55:
            env.update(TIM_PHASE55=PHASE55[config["name"]], TIM_LAST_ONLY="1")
        if config["trainer"] == "int8_sim":
            env["INT8_TRAIN_AUDIT_PATH"] = "/output/int8-training-audit.json"
        env["INT8_QUANTIZATION_AUDIT_PATH"] = "/output/int8-rollout-quantization.json"
    elif mode == "fixed_noise":
        env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "slime_plugins.tim.fixed_noise.sglang_models"
    if "eos_trace" in config:
        env["TIM_EOS_TRACE_MODE"] = config["eos_trace"]
        env["TIM_EOS_TRACE_ROOT"] = "/output/eos-trace"
        if config["eos_trace"] in PAIRED_EOS_MODES:
            env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "slime_plugins.tim.eos_trace.sglang_models"
        if config["eos_trace"] == "paired-curvature":
            env["TIM_LOGIT_CACHE_ROOT"] = LOGIT_CACHE_ROOT
    if config.get("shadow_observation") == "matrices":
        env["TIM_MATRIX_OBSERVATION"] = mode
    elif config.get("shadow_observation") == "length":
        env["TIM_LENGTH_OBSERVATION"] = mode
        env["TIM_LAST_ONLY"] = "1"
        if config["name"] == "gsm8k_1to5_phase51_int8" or config["name"] in ONLINE_51:
            env["TIM_PHASE51"] = "1"
            if config["name"] in ONLINE_51:
                env["TIM_PHASE51_ARM"] = ONLINE_51[config["name"]]
    elif config.get("shadow_observation"):
        env["TIM_SHADOW_OUTPUT"] = "/output/shadow"
    pin_interval = checkpoint_pin_interval(config)
    if pin_interval:
        env["TIM_PIN_CHECKPOINT_INTERVAL"] = str(pin_interval)
    if "checkpoint_milestones" in config:
        env["TIM_PIN_CHECKPOINT_STEPS"] = ",".join(map(str, config["checkpoint_milestones"]))
    if config.get("eos_trace") == TOP1_SC_MODE:
        env["TIM_CHECKPOINT_WEIGHT_ONLY_MILESTONES"] = "1"
    return env
