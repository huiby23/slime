"""Collect EOS observations and original sample metadata without altering the rollout."""

import hashlib
import os
from pathlib import Path

import numpy as np

from . import EOS_ID, MODEL_STOP_IDS, paired_stop_probabilities, top1_sc_enabled
from . import logit_cache
from .archive import atomic_npz, encode_json, root

TRACE_KEY = "_tim_eos_trace"


def selected_ids(sample_id):
    if paired_stop_probabilities() or os.environ.get("TIM_PHASE55"):
        return list(MODEL_STOP_IDS)
    return logit_cache.marker(sample_id) if logit_cache.enabled() else [EOS_ID]


def request(sampling_params, payload, evaluation, sample_id=None):
    if evaluation or os.environ["TIM_EOS_TRACE_MODE"] == "pilot-control":
        return
    required = dict(temperature=1.0, top_p=1.0, top_k=-1)
    if any(sampling_params.get(key) != value for key, value in required.items()):
        raise ValueError("EOS trace requires the historical sampler temperature and top-k/p")
    if paired_stop_probabilities() or os.environ.get("TIM_PHASE55"):
        if (sampling_params.get("ignore_eos") or sampling_params.get("stop")
                or sampling_params.get("stop_regex") or not sampling_params.get("no_stop_trim")
                or set(sampling_params.get("stop_token_ids") or ()).difference(MODEL_STOP_IDS)):
            raise ValueError("Paired SC requires the pinned model stops and untrimmed sampled tokens")
    payload["token_ids_logprob"] = selected_ids(sample_id)
    if top1_sc_enabled():
        payload["top_logprobs_num"] = 1


def capture(sample, sampling_params, metadata, tokens, evaluation):
    finish = metadata.get("finish_reason")
    if not isinstance(finish, dict):
        raise ValueError("Expected the actual SGLang finish reason")
    row = dict(finish=finish)
    if not evaluation:
        if sample.response_length:
            raise ValueError("Phase 3 EOS trace expects single-turn training rollouts")
        row["rules"] = dict(
            canonical_eos_id=EOS_ID,
            model_eos_ids=MODEL_STOP_IDS,
            request_stop_token_ids=sampling_params.get("stop_token_ids"),
            request_stop=sampling_params.get("stop"),
            ignore_eos=sampling_params.get("ignore_eos", False),
            no_stop_trim=sampling_params.get("no_stop_trim"),
            max_new_tokens=sampling_params["max_new_tokens"],
            length_checked_before_stop=True,
        )
        if os.environ["TIM_EOS_TRACE_MODE"] != "pilot-control":
            selected = metadata.get("output_token_ids_logprobs")
            if selected is None or len(selected) != len(tokens):
                raise ValueError("SGLang did not report an EOS logprob for every sampled token")
            expected = selected_ids(sample.index)
            if any([item[1] for item in items] != expected for items in selected):
                raise ValueError("Unexpected SGLang selected-token response")
            row["eos_logp_q"] = np.asarray([items[0][0] for items in selected], dtype="<f4")
            if not np.isfinite(row["eos_logp_q"]).all() or (row["eos_logp_q"] > 0).any():
                raise ValueError("Invalid sampler EOS logprob")
            if paired_stop_probabilities() or os.environ.get("TIM_PHASE55"):
                backup = np.asarray([items[1][0] for items in selected], dtype="<f4")
                if not np.isfinite(backup).all() or (backup > 0).any():
                    raise ValueError("Invalid alternate EOS logprob")
                if os.environ.get("TIM_PHASE55"):
                    row["backup_logp_q"] = backup
                total = np.logaddexp(row["eos_logp_q"], backup)
                if (total > 2e-6).any():
                    raise ValueError("Sampler stop probabilities exceed unit mass")
                row["stop_logp_q"] = np.minimum(total, 0.)
            if top1_sc_enabled():
                from slime.utils.score_centering import extract_sampler_topk

                ids, logp = extract_sampler_topk(metadata, len(tokens), 1)
                if (ids >= logit_cache.VOCAB_SIZE).any():
                    raise ValueError("Deployed top-1 token outside the model vocabulary")
                row.update(top1_token_ids=ids[:, 0], top1_logp_q=logp[:, 0])
        if paired_stop_probabilities() and finish["type"] == "stop" and finish.get("matched") not in MODEL_STOP_IDS:
            raise ValueError("Unexpected natural stop for the configured stop set")
        if finish["type"] == "stop" and isinstance(finish.get("matched"), int):
            if not tokens or tokens[-1] != finish["matched"]:
                raise ValueError("The engine's final sampled stop token is missing")
    sample.metadata[TRACE_KEY] = row


def token_hash(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest()


def natural_stop(finish):
    return finish["type"] == "stop" and isinstance(finish.get("matched"), int)


def record_training(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    if len(samples) != args.global_batch_size or len({s.index for s in samples}) != len(samples):
        raise ValueError("Unexpected training rollout batch")
    if logit_cache.enabled():
        logit_cache.validate_batch(s.index for s in samples)
    records, token_rows, q_rows, stop_rows, offsets = [], [], [], [], [0]
    head_ids, head_logp, backup_rows = [], [], []
    for sample in samples:
        observation = sample.metadata.pop(TRACE_KEY)
        q = observation.pop("eos_logp_q", None)
        if q is not None:
            q_rows.append(q)
        if paired_stop_probabilities() or os.environ.get("TIM_PHASE55"):
            assert sample.weight_versions == [str(rollout_id + 1)], sample.weight_versions
            stop_rows.append(observation["stop_logp_q"])
            if os.environ.get("TIM_PHASE55"):
                backup_rows.append(observation["backup_logp_q"])
        if top1_sc_enabled():
            head_ids.append(observation["top1_token_ids"])
            head_logp.append(observation["top1_logp_q"])
        n = sample.response_length
        if n <= 0 or len(sample.tokens) <= n:
            raise ValueError("Missing a nonempty response or its prompt")
        token_rows.append(np.asarray(sample.tokens, dtype="<i4"))
        offsets.append(offsets[-1] + len(sample.tokens))
        extra = {}
        if os.environ.get("TIM_PHASE55"):
            from ..length.common import regions, vocabulary
            from .stop_metrics import first_correct, tokenizer_bytes

            ids = list(sample.tokens[-n:])
            extra = regions(ids, vocabulary(args.hf_checkpoint))
            extra["first_correct_box_end"] = first_correct(
                ids, str(sample.label), tokenizer_bytes(str(Path(args.hf_checkpoint) / "tokenizer.json")))
        records.append(dict(
            sample_id=sample.index, group_id=sample.group_index,
            question_sha256=token_hash(sample.tokens[:-n]),
            source_index=sample.metadata.get("source_index"),
            response_length=n, reward=sample.reward, label=sample.label,
            weight_versions=sample.weight_versions, status=sample.status.value, **extra,
            finish=observation["finish"], rules=observation["rules"],
        ))
    output = root(args)
    fields = dict(metadata=encode_json(dict(update=rollout_id + 1, samples=records)),
                  token_ids=np.concatenate(token_rows), token_offsets=np.asarray(offsets, dtype="<i4"))
    if q_rows:
        fields["eos_logp_q"] = np.concatenate(q_rows)
    if stop_rows:
        fields["stop_logp_q"] = np.concatenate(stop_rows)
    if backup_rows:
        fields["backup_logp_q"] = np.concatenate(backup_rows)
    if head_ids:
        fields.update(top1_token_ids=np.concatenate(head_ids), top1_logp_q=np.concatenate(head_logp))
    atomic_npz(output / f"sampler-{rollout_id + 1:04d}.npz", **fields)
    return False


def write_evaluation_metrics(args, completed, samples):
    from .archive import append_json

    finish = [sample.metadata[TRACE_KEY]["finish"] for sample in samples]
    if os.environ.get("TIM_PHASE55"):
        ids = [np.asarray(s.tokens[-s.response_length:], dtype="<i4") for s in samples]
        rows = [dict(question_sha256=token_hash(s.tokens[:-s.response_length]), label=s.label,
                     reward=s.reward, finish=f) for s, f in zip(samples, finish, strict=True)]
        atomic_npz(root(args) / f"eval-{completed:04d}.npz", metadata=encode_json(rows),
                   token_ids=np.concatenate(ids), response_offsets=np.asarray([0, *np.cumsum(list(map(len, ids)))], dtype="<i4"))
    append_json(root(args) / "evaluation.jsonl", dict(
        completed_updates=completed, samples=len(samples),
        reward=sum(sample.reward for sample in samples) / len(samples),
        mean_length=sum(sample.response_length for sample in samples) / len(samples),
        truncated=sum(reason["type"] == "length" for reason in finish),
        correct_natural_stop=sum(sample.reward == 1 and natural_stop(reason)
                                 for sample, reason in zip(samples, finish, strict=True)),
        natural_stop=sum(map(natural_stop, finish)),
    ))
