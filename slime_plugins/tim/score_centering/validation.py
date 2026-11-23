"""Small CPU oracle for the pinned engine's actual SC and binary transport."""
import base64
import json


def validate_cpu():
    import numpy as np
    import torch
    from slime.utils.score_centering import decode_score_centering_response, score_centering_correction

    # Retain a genuine tail outside a 128-token head, including sampled actions
    # outside that head. No head renormalization or sampler gradients allowed.
    generator = torch.Generator(device='cpu').manual_seed(1711)
    logits = torch.randn(4, 257, generator=generator, requires_grad=True)
    sampler_logits = torch.randn(4, 257, generator=generator, requires_grad=True)
    q = sampler_logits.log_softmax(-1)
    q_head, ids = q.topk(128)
    p = logits.log_softmax(-1)
    correction, _, _ = score_centering_correction(p.gather(-1, ids), q_head)
    tokens = ids[:, -1].clone()
    tokens[1] = q[1].argmin()  # outside top128
    advantage = torch.tensor([1.0, -1.5, 0.0, 0.7])
    actual = (-advantage * (p.gather(-1, tokens[:, None]).squeeze(-1) - correction)).sum()
    # Independent dense oracle: explicitly reconstruct each omitted token.
    with torch.no_grad():
        rho = (1-q_head.exp().sum(-1)).clamp_min(1e-6)/(1-p.exp().gather(-1, ids).sum(-1)).clamp_min(1e-6)
        reconstructed = p.exp() * rho[:, None]
        reconstructed.scatter_(-1, ids, q_head.exp())
    dense = (-advantage * (p.gather(-1, tokens[:, None]).squeeze(-1) - (reconstructed*p).sum(-1))).sum()
    grad = torch.autograd.grad(actual, logits, retain_graph=True)[0]
    reference = torch.autograd.grad(dense, logits, retain_graph=True)[0]
    torch.testing.assert_close(grad, reference, atol=2e-6, rtol=2e-6)
    assert torch.autograd.grad(actual, sampler_logits, allow_unused=True)[0] is None
    assert torch.count_nonzero(grad[2]) == 0
    matched, _, _ = score_centering_correction(p.gather(-1, ids), p.detach().gather(-1, ids))
    assert torch.equal(matched, torch.zeros_like(matched))
    # Compare PPO at the fresh single-update ratio=1 with uncorrected REINFORCE.
    z = torch.randn(5, generator=generator, requires_grad=True)
    a = torch.tensor([1., -1., .5, -.5, 0.])
    ratio = (z-z.detach()).exp()
    ppo = torch.maximum(-a*ratio, -a*ratio.clamp(.8, 1.28)).sum()
    torch.testing.assert_close(torch.autograd.grad(ppo, z)[0], torch.autograd.grad((-a*z).sum(), z)[0])
    # Exercise the actual compact binary decoder used before Ray transport.
    ids_np = ids.detach().numpy().astype('<i4')
    values_np = q_head.detach().numpy().astype('<f4')
    meta = dict(output_topk_token_ids=base64.b64encode(ids_np.tobytes()).decode(),
        output_topk_log_probs=base64.b64encode(values_np.tobytes()).decode(),
        output_topk_shape=[4, 128], output_token_logprobs=[[float(q[i, t]), int(t), None] for i,t in enumerate(tokens)])
    decoded = decode_score_centering_response(json.dumps({'meta_info': meta}), 128)['meta_info']
    actual_ids, actual_values = decoded['score_centering_topk']
    assert np.array_equal(actual_ids, ids_np) and np.array_equal(actual_values, values_np)
    assert 'output_topk_token_ids' not in decoded
    assert not torch.cuda.is_initialized()
    return dict(passed=True, top_k=128, dense_gradient_max_abs_error=float((grad-reference).abs().max()),
        sampler_gradient_detached=True, matched_distribution_correction_zero=True,
        zero_advantage_gradient_zero=True, binary_roundtrip=True,
        fresh_ppo_reinforce_gradient_equal=True, cuda_initialized=False)
