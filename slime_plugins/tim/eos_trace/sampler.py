"""Export one stable log probability through SGLang's selected-token channel."""

import json
import os
from functools import wraps
from pathlib import Path

import torch

from . import EOS_ID, MODEL_STOP_IDS, paired_stop_probabilities, top1_sc_enabled
from . import logit_cache
from .probability import eos_logprob, reference_error


def observe_sampler(forward):
    checked = False

    @wraps(forward)
    def observed(self, logits_output, sampling_info, return_logprob,
                 top_logprobs_nums, token_ids_logprobs, positions):
        nonlocal checked
        selected = token_ids_logprobs if return_logprob else ()
        if (os.environ.get("TIM_PHASE55") == "a16" and selected
                and selected[0] and len(selected[0]) == 4 and selected[0][:2] == list(MODEL_STOP_IDS)):
            from .phase55 import force
            return force(forward, self, logits_output, sampling_info, return_logprob,
                         top_logprobs_nums, selected, positions)
        curvature = logit_cache.enabled()
        paired_stops = paired_stop_probabilities() or bool(os.environ.get("TIM_PHASE55"))
        top1 = top1_sc_enabled()
        if curvature:
            rows = [i for i, ids in enumerate(selected) if ids and len(ids) == 2 and ids[0] == EOS_ID]
        else:
            expected = list(MODEL_STOP_IDS) if paired_stops else [EOS_ID]
            rows = [i for i, ids in enumerate(selected) if ids == expected]
        values = None
        if rows:
            if (sampling_info.is_all_greedy or sampling_info.need_top_k_sampling
                    or sampling_info.need_top_p_sampling or sampling_info.need_min_p_sampling
                    or sampling_info.has_custom_logit_processor or self.rl_on_policy_target is not None
                    or self.use_ascend_backend):
                raise ValueError("EOS collection requires the historical untruncated CUDA sampling path")
            logits = logits_output.next_token_logits
            values = eos_logprob(logits)
            if paired_stops:
                alt = eos_logprob(logits, MODEL_STOP_IDS[1])
            if top1:
                from .top1_sc import deployed_top1

                if any(top_logprobs_nums[row] != 1 for row in rows):
                    raise ValueError("Top-1 SC requires one returned top logprob per decision")
                top_ids, top_logp = deployed_top1(logits)
            if not checked:
                error = reference_error(logits, values)
                if paired_stops:
                    error = max(error, reference_error(logits, alt, MODEL_STOP_IDS[1]))
                path = Path(os.environ["TIM_EOS_TRACE_ROOT"]) / "sampler-reference.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(max_abs_error=error, rows=min(3, len(values)),
                                               eos_id=EOS_ID, **({"stop_ids": list(MODEL_STOP_IDS)}
                                                                 if paired_stops else {}))) + "\n")
                checked = True
            if curvature:
                if logits.shape[-1] != logit_cache.VOCAB_SIZE or positions.numel() != logits.shape[0]:
                    raise ValueError("Sampler logits are not aligned with the native decision positions")
                # The native sampler overwrites its input with probabilities.
                cached = logits.detach()[rows].to(device="cpu", dtype=torch.float32, copy=True).contiguous().numpy()
                offsets = positions.flatten()[rows].tolist()
        tokens = forward(self, logits_output, sampling_info, return_logprob,
                         top_logprobs_nums, token_ids_logprobs, positions)
        if rows:
            # The stock sampler has already picked tokens and computed their
            # logprobs. Improve only the explicitly requested EOS observations.
            reported = logits_output.next_token_token_ids_logprobs_val
            if curvature:
                sampled = tokens[rows].tolist()
                for row, position, token, logits in zip(rows, offsets, sampled, cached, strict=True):
                    logit_cache.append(selected[row][1], position, token, logits)
                    others = torch.as_tensor(reported[row][1:], device=values.device, dtype=values.dtype)
                    reported[row] = torch.cat((values[row : row + 1], others))
            elif paired_stops:
                for i in rows:
                    reported[i] = torch.stack((values[i], alt[i]))
            else:
                for i in rows:
                    reported[i] = values[i : i + 1]
            if top1:
                for i in rows:
                    logits_output.next_token_top_logprobs_val[i] = top_logp[i : i + 1]
                    logits_output.next_token_top_logprobs_idx[i] = top_ids[i : i + 1]
        return tokens

    return observed


def install():
    from sglang.srt.layers.sampler import Sampler

    if not getattr(Sampler.forward, "_tim_eos_trace", False):
        Sampler.forward = observe_sampler(Sampler.forward)
        Sampler.forward._tim_eos_trace = True
