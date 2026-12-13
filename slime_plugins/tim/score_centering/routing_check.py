"""Exercise the production gradient routing on CPU, with distinct autograd references."""
from types import SimpleNamespace

import torch

from .routing import LAYERS, NATIVE_TIS, PARTS, SHARED, mixed_backward


def check_cpu(scope):
    class Model:
        def __init__(self):
            self.params = {}
            self.selected = set()
            for i in range(LAYERS):
                for family, suffixes in PARTS.items():
                    for suffix in suffixes:
                        name = f"module.module.decoder.layers.{i}.{suffix}"
                        self.params[name] = torch.nn.Parameter(torch.ones(1))
                        if family == scope:
                            self.selected.add(name)
            for name in SHARED:
                self.params["module.module."+name] = torch.nn.Parameter(torch.ones(1))
            self.zero_grad_buffer()

        def named_parameters(self):
            return self.params.items()

        def zero_grad_buffer(self):
            for p in self.params.values():
                p.main_grad = torch.zeros_like(p)
    model = Model()
    args = SimpleNamespace(use_score_centering=True, pg_loss_type="reinforce", get_mismatch_metrics=False,
                           custom_tis_function_path=None, _tim_sc_scope=scope)
    iterator = SimpleNamespace(offset=3)
    opt = SimpleNamespace(zero_grad=lambda: None, _tim_sc_context={})
    starts = []
    def schedule(forward_step_func, model, data_iterator):
        it, = data_iterator
        starts.append(it.offset)
        if args.use_score_centering:
            assert args.pg_loss_type == "reinforce" and not args.get_mismatch_metrics
        else:
            assert args.pg_loss_type == "ppo" and args.get_mismatch_metrics and args.custom_tis_function_path == NATIVE_TIS
        for _ in range(2):
            grad_weight = (it.offset + 1) * (3 if args.use_score_centering else -2)
            params = list(model[0].params.values())
            grads = torch.autograd.grad(torch.cat(params).sum() * grad_weight, params)
            for p, g in zip(params, grads, strict=True):
                p.main_grad.add_(g)
            it.offset += 1
        return args.pg_loss_type
    result = mixed_backward(schedule, args, opt, None, model=[model], data_iterator=[iterator], forward_step_func=None)
    assert result == "reinforce" and starts == [3,3] and iterator.offset == 5
    for name, p in model.named_parameters():
        assert p.main_grad.item() == (27 if name in model.selected else -18)
    return dict(**opt._tim_sc_context["routing"], passed=True, tested_tensors=len(model.params))
