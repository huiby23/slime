"""Evaluate the clean BF16 actor using the sampler's original SGLang methods."""

import json
import os
from pathlib import Path

from slime_plugins.tim.fixed_noise.eval import _write_mode


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if not evaluation:
        raise ValueError("Clean INT8 evaluation wrapper is evaluation-only")
    if not args.sglang_disable_radix_cache:
        raise ValueError("BF16/INT8 switching requires disabled radix cache")
    override = json.loads(args.sglang_json_model_override_args)
    control = Path(override["int8_sim_control_path"])
    from slime.rollout.sglang_rollout import generate_rollout as native_generate

    _write_mode(control, "clean", rollout_id)
    completed = False
    try:
        result = native_generate(args, rollout_id, data_source, evaluation=True)
        if os.environ.get("TIM_MATRIX_OBSERVATION"):
            from slime_plugins.tim.shadow.archive import record_eval_answers
            _write_mode(control, "int8", rollout_id)
            deployed = native_generate(args, rollout_id, data_source, evaluation=True)
            record_eval_answers(args, rollout_id, result, deployed)
        if os.environ.get("TIM_PHASE55") == "a16":
            from slime_plugins.tim.eos_trace.phase55 import collect
            collect(args, rollout_id, control)
        completed = True
        return result
    finally:
        _write_mode(control, "int8", rollout_id)
        with control.with_name("int8-clean-evaluation.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(rollout_id=rollout_id, completed=completed,
                evaluation_precision="clean_bf16", restore_requested="int8")) + "\n")
