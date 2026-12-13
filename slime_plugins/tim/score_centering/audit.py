"""Observe native score-centering terms; never change the loss or gradients."""
import json
from pathlib import Path
from types import MethodType


def before_train_step(args, rollout_id, step_id, models, optimizer, scheduler):
    import torch
    from slime.backends.megatron_utils import loss
    from slime_plugins.tim.bf16.training_validation import before_train_step as bf16_before

    if not args.use_score_centering or args.score_centering_top_k != 128 or args.use_tis:
        raise ValueError("Expected native, unweighted top-128 score centering")
    bf16_before(args, rollout_id, step_id, models, optimizer, scheduler)
    if not hasattr(optimizer, '_tim_sc_context'):
        context = {'terms': []}
        original_terms = loss.get_score_centering_terms

        def observed_terms(native_args, batch, logits):
            result = original_terms(native_args, batch, logits)
            with torch.no_grad():
                correction = result['sc_correction'].detach().float()
                q, p = result['sc_sampler_head_mass'].detach(), result['sc_train_head_mass'].detach()
                context['terms'].append(torch.stack([
                    correction.new_tensor(correction.numel()), correction.abs().sum(),
                    q.sum(), p.sum(),
                    (torch.isfinite(correction).all() & torch.isfinite(q).all() & torch.isfinite(p).all()).float(),
                ]))
            return result

        loss.get_score_centering_terms = observed_terms
        original_step = optimizer.step

        def observed_step(self, *step_args, **step_kwargs):
            terms = context['terms']
            if not terms:
                raise RuntimeError('Optimizer step reached without executed SC terms')
            values = torch.stack(terms)
            total = values[:, :4].sum(0).cpu().tolist()
            finite = bool(values[:, 4].all())
            if not finite or total[0] <= 0:
                raise RuntimeError('Invalid or nonfinite executed SC terms')
            outcome = original_step(*step_args, **step_kwargs)
            record = dict(rollout_id=context['rollout_id'], step_id=context['step_id'],
                enabled=True, top_k=128, is_mode='none', training_precision='bf16',
                executed_term_calls=len(terms), response_tokens=int(total[0]), finite=finite,
                mean_abs_correction=total[1]/total[0], sampler_head_mass=total[2]/total[0],
                train_head_mass=total[3]/total[0], optimizer_success=bool(outcome[0]))
            if hasattr(args, "_tim_sc_scope"):
                record["routing"] = context.pop("routing")
            path = Path(args.save).parent / 'score-centering-audit.jsonl'
            with path.open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            return outcome

        optimizer.step = MethodType(observed_step, optimizer)
        optimizer._tim_sc_context = context
    optimizer._tim_sc_context.update(rollout_id=rollout_id, step_id=step_id, terms=[])
