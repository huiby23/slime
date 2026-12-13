"""Paired EOS observations and stopping-score correction for GSM8K."""

import os

EOS_ID = 151645
MODEL_STOP_IDS = (151645, 151643)


def stop_sc_enabled():
    return os.environ.get("TIM_EOS_TRACE_MODE") == "stop-sc"


def top1_sc_enabled():
    return os.environ.get("TIM_EOS_TRACE_MODE") == "top1-sc"


def paired_stop_probabilities():
    return stop_sc_enabled() or top1_sc_enabled()
