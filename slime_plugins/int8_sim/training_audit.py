"""Audit executed INT8 forward/backward GEMMs at native optimizer boundaries."""

import json
import math
import os
from pathlib import Path
from types import MethodType


def _path():
    value = os.environ.get("INT8_TRAIN_AUDIT_PATH")
    if value:
        return Path(value)
    return Path('/output/int8-training-audit.json') if Path('/output').is_dir() else None


def _write(record):
    path = _path()
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)
    with path.with_suffix('.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')


def write_install_audit(names, recipe):
    _write(dict(event='installed', backend=recipe.backend, quantized_linears=len(names), modules=list(names),
                parameter_storage='bf16', optimizer_master_and_state='fp32', payload='int8_symmetric_-127_127',
                scaling='per_row_absmax_div_127', rounding='ties_to_even',
                quantized_operations=['fprop', 'dgrad', 'wgrad'], counters=dict(recipe.counters)))


def _discover(model):
    recipes, names = [], []
    for chunk in model:
        core = chunk
        while hasattr(core, 'module'):
            core = core.module
        if hasattr(core, '_int8_recipe'):
            recipes.append(core._int8_recipe)
            names.extend(core._int8_modules)
    return recipes, names


def _counters(recipes):
    result = {}
    for recipe in recipes:
        for key, value in recipe.counters.items():
            result[key] = result.get(key, 0) + int(value)
    return result


def before_train_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    import torch
    from slime_plugins.tim.bf16.training_validation import expected_optimizer_settings, inspect_optimizer, master_witness, optimizer_tree

    expected_optimizer_settings(args)
    recipes, names = _discover(model)
    expected = 4 * args.num_layers + 1
    if len(names) != expected or not recipes:
        raise RuntimeError('Incomplete INT8 training coverage: %d versus %d' % (len(names), expected))
    optimizer._int8_audit_context = (rollout_id, step_id)
    optimizer._int8_audit_start_counts = _counters(recipes)
    if getattr(optimizer, '_int8_audit_attached', False):
        return
    master, master_description = master_witness(optimizer)
    projections = [(name, p) for chunk in model for name, p in chunk.named_parameters()
                   if name.endswith('mlp.linear_fc1.weight')]
    if not projections:
        raise RuntimeError('Missing INT8 transformer projection witness')
    projection_name, projection = projections[0]
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    optimizer_log = Path(args.save).parent / ('optimizer-validation.jsonl' if rank == 0 else 'optimizer-validation-rank-%d.jsonl' % rank)
    original = optimizer.step

    def step(self, *positional, **keywords):
        with torch.no_grad():
            before = master.detach().reshape(-1)[:master_description['observed_numel']].clone()
            grad_finite = bool(torch.isfinite(projection.main_grad).all())
            projection_norm = float(projection.main_grad.float().norm())
        hyperparameters = inspect_optimizer(self, args)
        current = _counters(recipes)
        delta = {key: value - self._int8_audit_start_counts.get(key, 0) for key, value in current.items()}
        if not all(delta.get(key, 0) > 0 for key in ('fprop', 'dgrad', 'wgrad')):
            raise RuntimeError('Optimizer update did not execute every INT8 GEMM category: ' + str(delta))
        result = original(*positional, **keywords)
        success, norm, _ = result
        if norm is not None and not math.isfinite(float(norm)):
            raise RuntimeError('Nonfinite INT8 training gradient norm')
        with torch.no_grad():
            change = master.detach().reshape(-1)[:master_description['observed_numel']] - before
            delta_finite = bool(torch.isfinite(change).all())
            changed = int(torch.count_nonzero(change))
            delta_max = float(change.abs().max())
        moment_dtypes = {}
        for item in optimizer_tree(self):
            for value in getattr(item, 'state', {}).values():
                if not isinstance(value, dict):
                    continue
                for key in ('exp_avg', 'exp_avg_sq'):
                    if key in value:
                        dtype = value[key].dtype
                        if dtype != torch.float32:
                            raise RuntimeError('Adam moment is not FP32: ' + key + ' ' + str(dtype))
                        moment_dtypes[key] = str(dtype)
            if len(moment_dtypes) == 2:
                break
        if len(moment_dtypes) != 2:
            raise RuntimeError('Could not verify both FP32 Adam moments after the optimizer step')
        global_norm = float(norm) if norm is not None else float('nan')
        record = dict(rollout_id=self._int8_audit_context[0], step_id=self._int8_audit_context[1],
                      optimizer_success=bool(success), rank=rank,
                      world_size=torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
                      global_grad_norm=global_norm, grad_finite=grad_finite and math.isfinite(global_norm),
                      projection=projection_name, projection_grad_norm=projection_norm, master=master_description,
                      master_delta_finite=delta_finite, master_max_abs_delta=delta_max, master_changed_elements=changed,
                      optimizer=hyperparameters, precision='int8_w8a8_' + recipes[0].backend,
                      quantization_recipe_modules=len(names), optimizer_moment_dtypes=moment_dtypes)
        record['active_learning_step'] = bool(success and record['grad_finite'] and global_norm > 0
                                              and projection_norm > 0 and delta_finite and changed > 0)
        optimizer_log.parent.mkdir(parents=True, exist_ok=True)
        with optimizer_log.open('a') as stream:
            stream.write(json.dumps(record, allow_nan=True) + '\n')
        _write(dict(event='optimizer_step', rollout_id=self._int8_audit_context[0], step_id=self._int8_audit_context[1],
                    backend=recipes[0].backend, quantized_linears=len(names), optimizer_success=bool(success),
                    grad_norm=None if norm is None else float(norm), counters=current, step_counters=delta,
                    quantized_operations=['fprop', 'dgrad', 'wgrad'], parameter_storage='bf16', optimizer_master_and_state='fp32',
                    optimizer_moment_dtypes=moment_dtypes))
        return result

    optimizer.step = MethodType(step, optimizer)
    optimizer._int8_audit_attached = True
