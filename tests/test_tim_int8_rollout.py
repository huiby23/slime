"""CPU arithmetic/state tests for INT8 rollout with clean BF16 evaluation."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F


class CleanLinear:
    def apply(self, layer, x, bias=None):
        return F.linear(x, layer.weight, bias)


class CleanEmbedding(CleanLinear):
    pass


class FakeBase(torch.nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__()
        self.pp_group = types.SimpleNamespace(world_size=1)
        self.quant_config = None
        for name in ('qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj', 'lm_head'):
            module = torch.nn.Module()
            module.weight = torch.nn.Parameter(torch.tensor([[0.7, -0.3], [0.2, 1.1]], dtype=torch.bfloat16))
            module.quant_method = CleanEmbedding() if name == 'lm_head' else CleanLinear()
            setattr(self, name, module)

    def forward(self, x):
        for name in ('qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj', 'lm_head'):
            module = getattr(self, name)
            x = module.quant_method.apply(module, x)
        return x

    def load_weights(self, weights):
        for name, value in weights:
            self.get_parameter(name).data.copy_(value)


def load_target():
    # Isolate only the external SGLang interfaces; run the actual adapter and
    # actual torch BF16/INT8 reference arithmetic below.
    modules = {}
    for name in ['sglang', 'sglang.srt', 'sglang.srt.distributed', 'sglang.srt.layers',
                 'sglang.srt.layers.quantization', 'sglang.srt.layers.quantization.unquant',
                 'sglang.srt.models', 'sglang.srt.models.qwen3']:
        modules[name] = types.ModuleType(name)
    modules['sglang.srt.distributed'].get_tensor_model_parallel_world_size = lambda: 1
    modules['sglang.srt.models.qwen3'].Qwen3ForCausalLM = FakeBase
    unquant = modules['sglang.srt.layers.quantization.unquant']
    unquant.UnquantizedLinearMethod, unquant.UnquantizedEmbeddingMethod = CleanLinear, CleanEmbedding
    with patch.dict(sys.modules, modules):
        # Reload the adapter against this isolated interface, without affecting
        # another test's fake/real SGLang model classes.
        path = Path(__file__).resolve().parents[1] / 'slime_plugins/int8_sim/sglang_linear.py'
        spec = importlib.util.spec_from_file_location('slime_plugins.int8_sim.sglang_linear', path)
        linear = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(linear)
        with patch.dict(sys.modules, {'slime_plugins.int8_sim.sglang_linear': linear}):
            path = path.parent / 'sglang_models/qwen3.py'
            spec = importlib.util.spec_from_file_location('slime_plugins.int8_sim.sglang_models.test_target', path)
            target = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(target)
    return target.INT8SimQwen3ForCausalLM


class RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_type = load_target()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.control = self.root / 'control.json'
        self.model = self.model_type(types.SimpleNamespace(num_hidden_layers=1, int8_sim_backend='reference',
            int8_sim_control_path=str(self.control), int8_sim_audit_path=str(self.root / 'audit.json')))
        self.x = torch.tensor([[0.25, -0.6], [0.8, 1.2]], dtype=torch.bfloat16)

    def tearDown(self):
        self.temp.cleanup()

    def mode(self, value):
        self.control.write_text(json.dumps({'mode': value}))

    def test_clean_matches_stock_bf16_and_restores_identical_int8(self):
        weights = {k: v.detach().clone() for k, v in self.model.named_parameters()}
        rng = torch.get_rng_state().clone()
        quantized = self.model(self.x)
        calls = sum(m.fprop_calls for m in self.model._quantization_audit_methods())
        self.mode('clean')
        clean = self.model(self.x)
        self.assertTrue(torch.equal(clean, FakeBase(None)(self.x)))
        self.assertEqual(sum(m.fprop_calls for m in self.model._quantization_audit_methods()), calls)
        self.mode('int8')
        self.assertTrue(torch.equal(quantized, self.model(self.x)))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(weights[k], v) for k, v in self.model.named_parameters()))
        self.assertEqual(self.model._int8_clean_transitions, 1)
        self.assertEqual(self.model._int8_quantized_transitions, 1)

    def test_sync_during_clean_mode_invalidates_every_cached_int8_weight(self):
        self.model(self.x)
        self.mode('clean')
        self.model(self.x)
        new = torch.eye(2, dtype=torch.bfloat16)
        self.model.load_weights([(name, new) for name, _ in self.model.named_parameters()])
        self.assertTrue(all(m._weight_cache is None for m in self.model._quantization_audit_methods()))
        self.assertTrue(torch.equal(self.model(self.x), self.x))
        self.mode('int8')
        actual = self.model(self.x)
        reference = self.model_type(types.SimpleNamespace(num_hidden_layers=1, int8_sim_backend='reference'))
        reference.load_weights([(name, new) for name, _ in reference.named_parameters()])
        self.assertTrue(torch.equal(actual, reference(self.x)))
        self.assertEqual(self.model._int8_audit_state['latest_rebuilt_linears'], 5)
        self.assertEqual(self.model._int8_audit_state['load_weights_failures'], 0)

    def test_bad_control_fails_instead_of_silent_precision_fallback(self):
        self.mode('typo')
        with self.assertRaisesRegex(ValueError, 'Unknown INT8 precision'):
            self.model(self.x)

    def test_evaluation_exception_restores_requested_int8_mode(self):
        from slime_plugins.int8_sim.eval import generate_rollout
        args = types.SimpleNamespace(sglang_disable_radix_cache=True,
            sglang_json_model_override_args=json.dumps({'int8_sim_control_path': str(self.control)}))
        fake = types.ModuleType('slime.rollout.sglang_rollout')
        def fail(*args, **kwargs):
            self.assertEqual(json.loads(self.control.read_text())['mode'], 'clean')
            raise RuntimeError('injected evaluation failure')
        fake.generate_rollout = fail
        with patch.dict(sys.modules, {'slime': types.ModuleType('slime'),
                'slime.rollout': types.ModuleType('slime.rollout'), 'slime.rollout.sglang_rollout': fake}):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                generate_rollout(args, 24, None, evaluation=True)
        self.assertEqual(json.loads(self.control.read_text())['mode'], 'int8')
        marker = json.loads((self.root / 'int8-clean-evaluation.jsonl').read_text())
        self.assertFalse(marker['completed'])


if __name__ == '__main__':
    unittest.main()
