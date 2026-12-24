"""Qwen3 with INT8 projection operands and the stock BF16 weight loader.

Despite the compatibility name ``INT8SimQwen3ForCausalLM``, backend='native'
executes the actual INT8 kernel. Attention, normalization, KV cache, nonlinear
operations and embedding lookup retain the stock model precision.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
from sglang.srt.distributed import get_tensor_model_parallel_world_size
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod, UnquantizedLinearMethod
from sglang.srt.models.qwen3 import Qwen3ForCausalLM

from ..recipe import INT8Recipe
from ..sglang_linear import INT8EmbeddingLinearMethod, INT8LinearMethod


A16_TARGET = "model.layers.27.mlp.down_proj"


class INT8SimQwen3ForCausalLM(Qwen3ForCausalLM):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if self.pp_group.world_size != 1 or get_tensor_model_parallel_world_size() != 1:
            raise ValueError("The baseline INT8 sampler requires TP=PP=1")
        if getattr(self, "quant_config", None) is not None:
            raise ValueError("INT8 sampler retains BF16 loader weights; disable native model quantization")
        backend = getattr(config, "int8_sim_backend", "native")
        recipe = INT8Recipe(backend=backend)
        include_head = getattr(config, "int8_sim_include_output_layer", True)
        cache_weights = getattr(config, "int8_sim_weight_cache", True)
        if type(include_head) is not bool or type(cache_weights) is not bool:
            raise ValueError("INT8 head coverage and weight cache settings must be boolean")
        self._int8_clean_methods = {}
        names = []
        for name, module in self.named_modules(remove_duplicate=False):
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"):
                continue
            if leaf == "lm_head" and not include_head:
                continue
            expected = ((UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
                        if leaf == "lm_head" else UnquantizedLinearMethod)
            if not isinstance(getattr(module, "quant_method", None), expected):
                raise TypeError("Expected original BF16 projection at " + name)
            method = (INT8EmbeddingLinearMethod if isinstance(module.quant_method, UnquantizedEmbeddingMethod)
                      else INT8LinearMethod)
            self._int8_clean_methods[name] = module.quant_method
            module.quant_method = method(recipe, cache_weights=cache_weights)
            names.append(name)
        expected = config.num_hidden_layers * 4 + int(include_head)
        if len(names) != expected:
            raise RuntimeError(f"INT8 linear coverage mismatch: expected {expected}, got {names}")
        self._int8_recipe = recipe
        self._int8_modules = tuple(names)
        self._int8_quantized_methods = {name: self.get_submodule(name).quant_method for name in names}
        control = getattr(config, "int8_sim_control_path", None)
        self._int8_control_path = Path(control) if control else None
        self._int8_mode = "int8"
        self._phase55 = os.environ.get("TIM_PHASE55")
        if self._phase55:
            if (self._phase55 not in ("a16", "check") or expected != 113 or not cache_weights
                    or backend != "native" or self.get_submodule(A16_TARGET).weight.shape != (1024, 3072)):
                raise ValueError("Phase 5.5 requires Qwen3-0.6B and 113 cached W8 weights")
            self._int8_quantized_methods[A16_TARGET].use_a16 = self._phase55 == "a16"
        self._int8_clean_forward_calls = 0
        self._int8_quantized_forward_calls = 0
        self._int8_clean_transitions = 0
        self._int8_quantized_transitions = 0
        self._int8_audit_expected = expected
        self._int8_audit_pending_forward = True
        self._int8_audit_fprop_at_load = 0
        audit_path = getattr(config, "int8_sim_audit_path", None) or os.environ.get("INT8_QUANTIZATION_AUDIT_PATH")
        base = Path(audit_path) if audit_path else None
        self._int8_audit_base_path = str(base) if base is not None else None
        self._int8_audit_path = (base.parent / (base.stem + ".workers") / f"worker-{os.getpid()}.json"
                                 if base is not None else None)
        device = next(self.parameters()).device
        self._int8_worker_device = dict(
            cuda_device=str(device), cuda_logical_device=device.index,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            nvidia_visible_devices=os.environ.get("NVIDIA_VISIBLE_DEVICES"),
        )
        self._int8_audit_state = dict(
            load_weights_calls=0, load_weights_failures=0, weight_generation=0,
            loads_after_quantized_forward=0, cache_invalidations_verified=0,
            latest_invalidated_linears=0, cache_rebuilds_verified=0,
            latest_rebuilt_linears=0, last_rebuilt_weight_generation=-1,
            forward_coverages_verified=0, latest_executed_linears=0,
        )
        self._write_quantization_audit("installed")
        logging.getLogger(__name__).warning("INT8 %s sampler installed on %d projections", backend, expected)

    def _quantization_audit_methods(self):
        return [self._int8_quantized_methods[name] for name in self._int8_modules]

    def _apply_precision_control(self):
        if self._int8_control_path is None or not self._int8_control_path.exists():
            mode = "int8"
        else:
            mode = json.loads(self._int8_control_path.read_text())["mode"]
        if mode not in ("clean", "int8") and not (mode == "native" and self._phase55 == "a16"):
            raise ValueError("Unknown INT8 precision mode: " + str(mode))
        if mode == self._int8_mode:
            return
        methods = self._int8_clean_methods if mode == "clean" else self._int8_quantized_methods
        for name, method in methods.items():
            self.get_submodule(name).quant_method = method
        if self._phase55:
            self._int8_quantized_methods[A16_TARGET].use_a16 = mode == "int8" and self._phase55 == "a16"
        self._int8_mode = mode
        self._int8_clean_transitions += int(mode == "clean")
        self._int8_quantized_transitions += int(mode == "int8")
        self._write_quantization_audit("precision_switch")

    def _write_quantization_audit(self, stage, **extra):
        if self._int8_audit_path is None:
            return
        try:
            methods = self._quantization_audit_methods()
            fprop_calls = sum(method.fprop_calls for method in methods)
            backend = self._int8_recipe.backend
            record = dict(
                schema_version=1, updated_at_utc=datetime.now(timezone.utc).isoformat(),
                stage=stage, worker_pid=os.getpid(), worker_device=self._int8_worker_device,
                audit_base_path=self._int8_audit_base_path, audit_path=str(self._int8_audit_path),
                model_class=type(self).__name__, precision="w8a8_int8", backend=backend,
                mode=self._int8_mode, clean_forward_calls=self._int8_clean_forward_calls,
                quantized_forward_calls=self._int8_quantized_forward_calls,
                clean_mode_transitions=self._int8_clean_transitions,
                int8_mode_transitions=self._int8_quantized_transitions,
                native_kernel="sgl_kernel.int8_scaled_mm" if backend == "native" else None,
                native_gemm_calls=sum(method.native_gemm_calls for method in methods),
                installed_linears=len(methods), expected_linears=self._int8_audit_expected,
                modules=list(self._int8_modules), quantize_weights=True, quantize_activations=True,
                weight_quantization="per_output_channel_symmetric_int8",
                activation_quantization="per_token_symmetric_int8", payload_range=[-127, 127],
                rounding="nearest_ties_to_even", scale_dtype="float32", zero_row_scale=1.0,
                accumulator="int32" if backend == "native" else "reference",
                output_dtype="bfloat16", master_weight_dtype="bfloat16",
                weight_cache_enabled=all(method.cache_weights for method in methods),
                cached_linears=sum(method._weight_cache is not None for method in methods),
                weight_quantizations=sum(method.weight_quantizations for method in methods),
                cache_hits=sum(method.cache_hits for method in methods),
                fprop_calls=fprop_calls,
                fprop_calls_since_latest_load=fprop_calls - self._int8_audit_fprop_at_load,
                pending_forward_after_load=self._int8_audit_pending_forward,
                **self._int8_audit_state, **extra,
            )
            if self._phase55:
                a16 = [n for n, m in self._int8_quantized_methods.items() if m.use_a16]
                record.update(phase55=self._phase55, a16_modules=a16,
                              w8a8_linears=0 if self._int8_mode == "clean" else len(methods) - len(a16),
                              a16_calls=sum(m.a16_calls for m in methods),
                              precision={"clean": "bf16", "int8": "w8a8_last_down_w8a16" if a16 else "w8a8_int8",
                                         "native": "w8a8_int8"}[self._int8_mode])
            path = self._int8_audit_path
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp." + str(os.getpid()))
            temporary.write_text(json.dumps(record, indent=2) + "\n")
            temporary.replace(path)
            with path.with_suffix(".jsonl").open("a") as stream:
                stream.write(json.dumps({key: value for key, value in record.items() if key != "modules"}) + "\n")
        except Exception:
            # Missing evidence is rejected by postflight without changing model arithmetic.
            logging.getLogger(__name__).exception("Cannot publish INT8 sampler quantization audit")

    def forward(self, *args, **kwargs):
        self._apply_precision_control()
        result = super().forward(*args, **kwargs)
        if self._int8_mode == "clean":
            self._int8_clean_forward_calls += 1
            if self._int8_clean_forward_calls == 1:
                self._write_quantization_audit("first_clean_forward")
            return result
        if self._phase55 and self._int8_mode == "int8":
            state = self._int8_audit_state
            if state.get("last_deployed_generation") != state["weight_generation"]:
                target = self._int8_quantized_methods[A16_TARGET]
                protected = self._phase55 == "a16"
                methods = self._quantization_audit_methods()
                if (target.use_a16 != protected or (target._w8_float is not None) != protected
                        or sum(m.use_a16 for m in methods) != int(protected)
                        or any(m._weight_cache is None for m in methods)):
                    raise RuntimeError("Incorrect deployed Phase 5.5 projection coverage")
                state["last_deployed_generation"] = state["weight_generation"]
                state["verified_deployments"] = state.get("verified_deployments", 0) + 1
                self._write_quantization_audit("deployed")
        self._int8_quantized_forward_calls += 1
        if self._int8_audit_pending_forward:
            methods = self._quantization_audit_methods()
            rebuilt = sum(method._weight_cache is not None for method in methods)
            executed = sum(method.forward_since_invalidation for method in methods)
            state = self._int8_audit_state
            state.update(latest_rebuilt_linears=rebuilt, latest_executed_linears=executed)
            if executed == self._int8_audit_expected:
                state["forward_coverages_verified"] += 1
                if rebuilt == self._int8_audit_expected:
                    state["cache_rebuilds_verified"] += 1
                    state["last_rebuilt_weight_generation"] = state["weight_generation"]
                self._int8_audit_pending_forward = False
            self._write_quantization_audit("first_forward_after_load")
        return result

    def load_weights(self, *args, **kwargs):
        succeeded = False
        try:
            result = super().load_weights(*args, **kwargs)
            succeeded = True
            return result
        finally:
            # A stock loader may update .data without incrementing _version.
            # Clear every cached projection after ordinary or bucketed loads,
            # including partial failures; never modify the BF16 payload.
            for module in self.modules():
                method = getattr(module, "quant_method", None)
                if isinstance(method, (INT8LinearMethod, INT8EmbeddingLinearMethod)):
                    method.invalidate_weight_cache()
            # A clean evaluation can leave the stock methods installed. The
            # retained INT8 methods must still be invalidated on every sync.
            for method in getattr(self, "_int8_quantized_methods", {}).values():
                method.invalidate_weight_cache()
            if hasattr(self, "_int8_audit_state"):
                state = self._int8_audit_state
                state["load_weights_calls"] += 1
                state["load_weights_failures"] += int(not succeeded)
                state["weight_generation"] += int(succeeded)
                fprop_calls = sum(method.fprop_calls for method in self._quantization_audit_methods())
                state["loads_after_quantized_forward"] += int(fprop_calls > 0)
                methods = self._quantization_audit_methods()
                invalidated = sum(method._weight_cache is None and method._weight_key is None for method in methods)
                state["latest_invalidated_linears"] = invalidated
                if succeeded and invalidated == self._int8_audit_expected:
                    state["cache_invalidations_verified"] += 1
                state.update(latest_rebuilt_linears=0, latest_executed_linears=0)
                self._int8_audit_fprop_at_load = fprop_calls
                self._int8_audit_pending_forward = True
                self._write_quantization_audit("load_weights", load_succeeded=succeeded)


EntryClass = INT8SimQwen3ForCausalLM
