"""Isolated container entry: preflight, own Ray lifetime, and passive status.

This script only stops Ray inside its own container. It never contacts a host
Ray cluster or installs packages. Model/data/source mounts are read-only.
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/output")


def write(path, record):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def optimizer_records():
    path = ROOT / "optimizer-validation.jsonl"
    if not path.exists():
        return []
    # A running worker may be in the middle of appending its last line.
    records = []
    with path.open() as stream:
        for line in stream:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return records


def status(plan, state, returncode=None):
    records = optimizer_records()
    completed = max((row["rollout_id"] + 1 for row in records if row.get("optimizer_success")), default=0)
    record = dict(
        state=state,
        completed_updates=completed,
        planned_updates=plan["config"]["training"]["updates"],
        optimizer_records=len(records),
        active_optimizer_updates=sum(bool(row.get("active_learning_step")) for row in records),
        finite_optimizer_records=all(row.get("grad_finite") and row.get("master_delta_finite") for row in records),
        updated_at_utc=datetime.now(timezone.utc).isoformat(),
        returncode=returncode,
        source_bundle_sha256=plan["source_bundle_sha256"],
        image_id=plan["image_id"],
        training_precision=plan["config"]["trainer"],
        rollout_precision=plan["config"]["rollout"]["precision"],
        evaluation_precision=plan["config"]["evaluation"]["precision"],
        note="Execution health and model quality are separate; zero-gradient updates remain observable.",
    )
    write(ROOT / "status.json", record)
    return record


def complete_optimizer_records(records, updates):
    return (
        len(records) == updates
        and sorted(row.get("rollout_id", -1) for row in records) == list(range(updates))
        and all(row.get("optimizer_success") and row.get("step_id") == 0 for row in records)
    )


def periodic_checkpoint_evidence(updates, milestones=None, *, weight_only=False):
    root = ROOT / "checkpoints"
    initial = json.loads((ROOT / "initial-checkpoint.json").read_text())
    shared = Path("/initial-checkpoint/step_0000000")
    saved = json.loads((shared / "checkpoint-manifest.json").read_text())
    if (not initial["completed"] or initial["completed_updates"] != 0
            or initial["weight_sha256"] != saved["weight_sha256"]):
        raise ValueError("Missing shared step-zero checkpoint")
    retained = []
    expected = list(range(25, updates + 1, 25)) if milestones is None else sorted(set(milestones) | {updates})
    for step in expected:
        link = (root / "last" if milestones is not None and step == updates
                else root / "periodic" / f"step_{step:07d}")
        if weight_only and step != updates:
            from slime_plugins.tim.bf16.weight_milestones import validate

            validate(link, step, verify_payload=True)
            retained.append(step)
            continue
        if link.resolve(strict=True) != root / ".snapshots" / f"step_{step-1:07d}":
            raise ValueError(f"Invalid periodic checkpoint at update {step}")
        manifest = json.loads((link / "checkpoint-manifest.json").read_text())
        if not manifest["completed"] or manifest["completed_updates"] != step:
            raise ValueError(f"Incomplete periodic checkpoint at update {step}")
        if not manifest["shards"] or any((link / p).stat().st_size != size for p, size in manifest["shards"].items()):
            raise ValueError(f"Invalid shard layout at update {step}")
        retained.append(step)
    result = dict(passed=True, initial_weight_sha256=initial["weight_sha256"], retained_updates=retained)
    if weight_only:
        result["weight_only_updates"] = [step for step in retained if step != updates]
    return result


def score_centering_evidence(plan):
    if not plan["config"].get("score_centering", {}).get("enabled", False):
        return None
    path = ROOT / "score-centering-audit.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    expected = plan["config"]["training"]["updates"]
    passed = len(rows) == expected and sorted(row.get("rollout_id", -1) for row in rows) == list(range(expected)) and all(
        row.get("step_id") == 0 and row.get("enabled") is True and row.get("top_k") == 128
        and row.get("is_mode") == "none" and row.get("optimizer_success") and row.get("finite")
        and row.get("executed_term_calls", 0) > 0 and row.get("response_tokens", 0) > 0
        and 0 <= row.get("sampler_head_mass", -1) <= 1.0001
        and 0 <= row.get("train_head_mass", -1) <= 1.0001
        for row in rows
    )
    route = plan["config"].get("sc_gradient_scope")
    if route:
        sc_count = {"mlp": 56, "attn": 140}[route]
        train = plan["config"]["training"]
        count = train["prompts"] * train["answers"] // train["micro_batch_size"]
        passed = passed and all(row.get("routing") == dict(scope=route, sc_tensors=sc_count,
            native_tensors=226-sc_count, microbatches=count) for row in rows)
    return dict(passed=passed, records=len(rows), expected_updates=expected, top_k=128,
                scope="Executed native SC correction terms; not convergence evidence")


def int8_execution_evidence(plan):
    """Require the declared trainer arithmetic and refreshed INT8 sampler weights."""
    config = plan["config"]
    if config["trainer"] != "int8_sim" and config["rollout"]["precision"] != "int8_sim":
        return None
    training_path = ROOT / "int8-training-audit.jsonl"
    training = []
    if training_path.exists():
        with training_path.open() as stream:
            training = [row for line in stream if line.strip()
                        if (row := json.loads(line)).get("event") == "optimizer_step"]
    expected = config["training"]["updates"]
    training_passed = config["trainer"] != "int8_sim" or (
        len(training) == expected
        and sorted(row.get("rollout_id", -1) for row in training) == list(range(expected))
        and all(row.get("backend") == "native" and row.get("quantized_linears") == 113 and row.get("step_id") == 0
                and row.get("optimizer_success")
                and all(row.get("step_counters", {}).get(key, 0) > 0 for key in ("fprop", "dgrad", "wgrad"))
                for row in training)
    )
    clean_evaluation_passed = True
    if config["trainer"] == "bf16":
        bf16_records = optimizer_records()
        training_passed = complete_optimizer_records(bf16_records, expected) and all(
            row.get("precision") == "native_bf16" and row.get("quantization_recipe_modules") == 0
            for row in bf16_records
        ) and not training
        path = ROOT / "int8-clean-evaluation.jsonl"
        evaluations = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        clean_evaluation_passed = bool(evaluations) and all(
            row.get("completed") and row.get("evaluation_precision") == "clean_bf16"
            and row.get("restore_requested") == "int8" for row in evaluations
        ) and evaluations[-1].get("rollout_id") == expected - 1
    workers = [json.loads(path.read_text()) for path in
               sorted((ROOT / "int8-rollout-quantization.workers").glob("worker-*.json"))]
    def refreshed_or_final_clean(row):
        refreshed = (
            row.get("latest_executed_linears") == row.get("latest_rebuilt_linears") == 113
            and row.get("last_rebuilt_weight_generation") == row.get("weight_generation")
        )
        # The final optimizer update is synced and evaluated in BF16; there is
        # intentionally no fabricated INT8 request after the last evaluation.
        final_clean = (
            config["trainer"] == "bf16" and clean_evaluation_passed and row.get("mode") == "clean"
            and row.get("latest_executed_linears") == row.get("latest_rebuilt_linears") == 0
            and row.get("latest_invalidated_linears") == 113 and row.get("cached_linears") == 0
            and row.get("cache_rebuilds_verified", 0) >= expected - (plan.get("resume") or {}).get("completed_updates", 0)
            and 0 <= row.get("last_rebuilt_weight_generation", -1) < row.get("weight_generation", 0)
        )
        return refreshed or final_clean

    rollout_passed = len(workers) == config["topology"]["sampler_replicas"] and all(
        row.get("backend") == "native" and row.get("native_gemm_calls", 0) > 0
        and row.get("installed_linears") == row.get("expected_linears") == 113
        and refreshed_or_final_clean(row)
        and row.get("cache_invalidations_verified", 0) > 0
        and row.get("cache_rebuilds_verified", 0) > 0
        and row.get("loads_after_quantized_forward", 0) > 0
        and row.get("load_weights_failures") == 0
        for row in workers
    )
    if config["trainer"] == "bf16":
        clean_evaluation_passed = clean_evaluation_passed and bool(workers) and all(
            row.get("clean_forward_calls", 0) > 0 and row.get("clean_mode_transitions", 0) > 0
            and row.get("int8_mode_transitions", 0) > 0 for row in workers
        )
    if arm := plan["environment"].get("TIM_PHASE55"):
        rollout_passed = rollout_passed and all(
            row.get("phase55") == arm and row.get("verified_deployments", 0) >= expected
            and (row.get("a16_calls", 0) > 0) == (arm == "a16") for row in workers)
    return dict(passed=training_passed and rollout_passed and clean_evaluation_passed, training_passed=training_passed,
                rollout_passed=rollout_passed, training_records=len(training), sampler_workers=len(workers),
                clean_evaluation_passed=clean_evaluation_passed,
                training_precision=config["trainer"], evaluation_precision=config["evaluation"]["precision"],
                native_kernel="sgl_kernel.int8_scaled_mm", covered_linears=113,
                scope="Executed quantized GEMMs and post-sync cache refresh; not convergence evidence")


def main(action):
    plan = json.loads((ROOT / "resolved-config.json").read_text())
    if action not in ("preflight", "train"):
        raise ValueError("Unknown container action")
    for key in (
        "HF_HOME",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
        "TMPDIR",
        "RAY_TMPDIR",
        "TENSORBOARD_DIR",
        "WANDB_DIR",
    ):
        Path(plan["environment"][key]).mkdir(parents=True, exist_ok=True)
    if action == "preflight":
        import traceback

        try:
            from preflight import validate

            report = validate(plan)
        except Exception:
            (ROOT / "logs/preflight-error.log").write_text(traceback.format_exc())
            raise
        write(ROOT / "configuration-check.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 0
    check = json.loads((ROOT / "configuration-check.json").read_text())
    if (
        not check["passed"]
        or check["source_bundle_sha256"] != plan["source_bundle_sha256"]
        or check["image_id"] != plan["image_id"]
    ):
        raise RuntimeError("Matching final-bundle CPU preflight is required")
    resume = plan.get("resume")
    if resume:
        start = resume["completed_updates"]
        if (check.get("resume_completed_updates") != start or not complete_optimizer_records(optimizer_records(), start)
                or (ROOT / "resume-started").exists()):
            raise RuntimeError("Resume prefix or preflight mismatch; prepare a fresh resume attempt")
        (ROOT / "resume-started").touch(exist_ok=False)
    elif optimizer_records() or (ROOT / "checkpoints").exists():
        raise RuntimeError("Fresh launch only: refusing to overwrite an existing training trajectory")
    # Ignore inherited cluster addresses; this container owns its Ray processes.
    os.environ.pop("RAY_ADDRESS", None)
    cpus = plan["config"]["runtime"]["cpus"]
    ray_command = [
        "ray",
        "start",
        "--head",
        "--node-ip-address=127.0.0.1",
        "--port=6379",
        "--num-gpus=" + str(plan["required_gpus"]),
        "--num-cpus=" + str(cpus),
        "--object-store-memory=2147483648",
        "--disable-usage-stats",
        "--include-dashboard=false",
    ]
    status(plan, "starting")
    try:
        subprocess.run(ray_command, check=True)
        os.environ["RAY_ADDRESS"] = "127.0.0.1:6379"
        with (ROOT / "logs/train.log").open("a" if resume else "w") as log:
            process = subprocess.Popen(plan["training_command"], stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                status(plan, "running")
                time.sleep(5)
            code = process.wait()
        record = status(plan, "validating", code)
        final_eval = False
        evaluation_path = ROOT / "evaluations-by-completed-updates.jsonl"
        if evaluation_path.exists():
            with evaluation_path.open() as stream:
                evaluations = [json.loads(line) for line in stream if line.strip()]
            final_eval = bool(evaluations) and evaluations[-1]["completed_updates"] == record["planned_updates"]
        complete_records = complete_optimizer_records(optimizer_records(), record["planned_updates"])
        int8_evidence = int8_execution_evidence(plan)
        sc_evidence = score_centering_evidence(plan)
        passed = (code == 0 and complete_records and record["finite_optimizer_records"] and final_eval
                  and (int8_evidence is None or int8_evidence["passed"])
                  and (sc_evidence is None or sc_evidence["passed"]))
        eos_evidence = None
        from protocol import PAIRED_EOS_MODES, STOP_SC_MODE, TOP1_SC_MODE

        trace_mode = plan["config"].get("eos_trace")
        if passed and trace_mode in PAIRED_EOS_MODES:
            from slime_plugins.tim.eos_trace.archive import evidence

            train = plan["config"]["training"]
            eos_evidence = evidence(ROOT, train["updates"], train["prompts"] * train["answers"],
                                    require_curvature="curvature_storage" in plan,
                                    require_stop_sc=trace_mode == STOP_SC_MODE,
                                    require_top1_sc=trace_mode == TOP1_SC_MODE)
            passed = eos_evidence["passed"]
        checkpoint_evidence = None
        if passed and plan["paths"].get("initial_checkpoint_root"):
            checkpoint_evidence = periodic_checkpoint_evidence(
                record["planned_updates"], plan["config"].get("checkpoint_milestones"),
                weight_only=trace_mode == TOP1_SC_MODE,
            )
        matrix_evidence = None
        length_evidence = None
        if passed and plan["config"].get("shadow_observation") == "length":
            from slime_plugins.tim.length.validation import check_run
            length_evidence = check_run(ROOT, record["planned_updates"])
            if code_51 := plan["environment"].get("TIM_PHASE51_ARM"):
                from slime_plugins.tim.history.online import check_online, RULES
                length_evidence["online"] = check_online(ROOT,code_51)
                length_evidence["committed"], length_evidence["write"] = RULES[code_51]
            if plan["config"]["name"] in ("gsm8k_1to5_phase51_int8","gsm8k_1to5_phase51_xa"):
                from slime_plugins.tim.history.validation import check_run as check_history
                length_evidence["history"] = check_history(ROOT)
        if passed and plan["config"].get("shadow_observation") == "matrices":
            from slime_plugins.tim.shadow.archive import check_run
            pin_interval = int(plan["environment"].get("TIM_PIN_CHECKPOINT_INTERVAL", "0"))
            matrix_evidence = check_run(ROOT, plan["config"], checkpoint_interval=pin_interval)
        write(
            ROOT / "training-validation.json",
            dict(
                passed=passed,
                execution=record,
                matrix_evidence=matrix_evidence,
                length_evidence=length_evidence,
                eos_trace_evidence=eos_evidence,
                checkpoint_evidence=checkpoint_evidence,
                complete_optimizer_records=complete_records,
                final_evaluation_present=final_eval,
                int8_execution_evidence=int8_evidence,
                score_centering_execution_evidence=sc_evidence,
                scope="Runtime completion/finite updates, not evidence of accuracy or convergence",
            ),
        )
        status(plan, "completed" if passed else "failed", code)
        return 0 if passed else (code or 1)
    except BaseException:
        status(plan, "failed")
        raise
    finally:
        subprocess.run(["ray", "stop", "--force"], check=False)


def restore_output_ownership():
    owner = ROOT.stat()
    if os.geteuid() != 0:
        return
    for directory, dirs, files in os.walk(ROOT, followlinks=False):
        for path in [Path(directory)] + [Path(directory) / name for name in dirs + files]:
            os.chown(path, owner.st_uid, owner.st_gid, follow_symlinks=False)


if __name__ == "__main__":
    try:
        result = main(sys.argv[1])
    finally:
        if not (ROOT / "resume-lineage.json").exists():
            restore_output_ownership()
    raise SystemExit(result)
