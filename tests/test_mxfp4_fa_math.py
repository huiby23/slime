"""Numerical and launch regressions for the A100 W4A4C4V16 recipe."""

import json
import unittest
from pathlib import Path

import torch

from examples.nvfp4_fa_math.run import MX, NV, arguments, identity
from slime_plugins.mxfp4_fa.operands import MXFP4Operands as MXOperands
from slime_plugins.mxfp4_fa.recipe import MXFP4Recipe, fake_quantize, linear, quantize
from slime_plugins.nvfp4_fa.attention import attention, decode


class Numerical(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False

    def test_e2m1_ties_scales_and_partial_group(self):
        ties = [0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -5, 6]
        rounded = [0, 0, 1, 1, 2, 2, 4, 4, -4, 6]
        row = ties + [0] * 22 + [4 * x for x in ties]
        expected = rounded + [0] * 22 + [4 * x for x in rounded]
        x = torch.tensor([row, [0] * len(row)], device=self.device)
        expect = x.new_tensor([expected, [0] * len(row)])
        torch.testing.assert_close(fake_quantize(x), expect, atol=0, rtol=0)
        self.assertEqual(quantize(x.cpu()).scale_codes[0].tolist(), [127, 129])

    def test_attention_against_query_by_query_reference(self):
        # Each query sees a different last partial group of V. Explicitly compute
        # the reference without the production slab correction or batched decode.
        n = 37
        q, k, v = [torch.randn(1, 1, n, 32, device=self.device).bfloat16() for _ in range(3)]

        def ref(x):
            return quantize(x.reshape(-1, x.size(-1)).float().cpu()).dequantize().reshape(x.shape).to(self.device)

        def bf(x):
            return x.bfloat16().float()

        outputs = []
        for t in range(n):
            values = v[0, 0, : t + 1].T
            scores = bf((ref(k[0, 0, : t + 1]) * ref(q[0, 0, t])).sum(-1) * (32**-0.5))
            prob = bf(bf(scores - scores.max()).exp())
            p4 = ref(prob)
            weighted = ref(values) * p4
            numerator = bf(weighted.sum(-1))
            outputs.append((numerator / bf(prob.sum())).bfloat16())
        for t in (q, k, v):
            t.requires_grad_()
        pred = attention(q, k, v, operands=MXOperands)
        torch.testing.assert_close(pred[0, 0], torch.stack(outputs), atol=0, rtol=0)
        pred[:, :, 17].float().sum().backward()
        for x in (q, k, v):
            self.assertTrue(x.grad.isfinite().all() and x.grad.abs().sum() > 0)
            self.assertEqual(x.grad[:, :, 18:].abs().max().item(), 0)

    def test_decode_matches_prefill_across_tiles_and_variable_lengths(self):
        n = 145
        q, k, v = [torch.randn(1, h, n, 32, device=self.device).bfloat16() for h in (4, 2, 2)]
        lengths = [31, 32, 33, 128, 129, n]
        full = attention(q, k, v, operands=MXOperands)
        qb = torch.cat([q[:, :, i - 1 : i] for i in lengths])
        kb, vb = [x.repeat(len(lengths), 1, 1, 1) for x in (k, v)]
        for j, i in enumerate(lengths):
            kb[j, :, i:], vb[j, :, i:] = 4096, -4096
        result = decode(qb, kb, vb, torch.tensor(lengths, device=self.device), operands=MXOperands)
        torch.testing.assert_close(result, torch.cat([full[:, :, i - 1 : i] for i in lengths]), atol=0, rtol=0)
        torch.testing.assert_close(
            attention(q[:, :, 32:], k, v, offset=32, operands=MXOperands), full[:, :, 32:], atol=0, rtol=0
        )

    def test_linear_ste_and_weight_update(self):
        weights = torch.nn.Parameter(torch.randn(8, 64, device=self.device).bfloat16())
        x = torch.randn(2, 3, 64, device=self.device).bfloat16().requires_grad_()
        g = torch.randn(2, 3, 8, device=self.device).bfloat16()
        rec = MXFP4Recipe()
        y = linear(x, weights, None, recipe=rec)
        refx = quantize(x.detach().cpu().flatten(0, 1)).dequantize().to(self.device)
        refw = quantize(weights.detach().cpu()).dequantize().to(self.device)
        torch.testing.assert_close(y.flatten(0, 1), (refx @ refw.T).bfloat16(), atol=0, rtol=0)
        weights.main_grad = torch.zeros_like(weights, dtype=torch.float32)
        weights.grad_added_to_main_grad = False
        y.backward(g)
        torch.testing.assert_close(x.grad.flatten(0, 1), (g.flatten(0, 1).float() @ refw).bfloat16())
        torch.testing.assert_close(weights.main_grad, g.flatten(0, 1).float().T @ refx)
        self.assertTrue(weights.grad_added_to_main_grad)
        with torch.no_grad():
            weights.zero_()
            self.assertEqual(linear(x, weights, None, recipe=rec).abs().max().item(), 0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class CUDANumerical(Numerical):
    device = "cuda"


class Launch(unittest.TestCase):
    def test_model_routes_and_one_update_per_rollout(self):
        root = Path("/tmp/recipe-test")
        for gpus in (2, 8):
            args = arguments(root, root, root, precision=MX, gpus=gpus)

            def flag(k, argv=args):
                return argv[argv.index(k) + 1]

            self.assertEqual(
                flag("--custom-model-provider-path"), "slime_plugins.mxfp4_fa.megatron.model_provider"
            )
            self.assertEqual(flag("--spec"), "slime_plugins.mxfp4_fa.megatron")
            self.assertEqual(
                json.loads(flag("--sglang-json-model-override-args"))["architectures"],
                ["MXFP4W4A4C4V16Qwen3ForCausalLM"],
            )
            self.assertEqual(int(flag("--rollout-num-gpus")), gpus)
            self.assertEqual(
                int(flag("--rollout-batch-size")) * int(flag("--n-samples-per-prompt")),
                int(flag("--global-batch-size")),
            )
            self.assertEqual(flag("--advantage-estimator"), "grpo")
            self.assertEqual(flag("--num-steps-per-rollout"), "1")
            self.assertEqual(flag("--save-interval"), "5")
        self.assertNotEqual(identity(NV), identity(MX))
