from slime_plugins.int8_sim.sglang_models.qwen3 import INT8SimQwen3ForCausalLM
from slime_plugins.tim.eos_trace.sampler import install
from slime_plugins.tim.fixed_noise.sglang_models.qwen3 import FixedNoiseQwen3ForCausalLM

install()

EntryClass = [FixedNoiseQwen3ForCausalLM, INT8SimQwen3ForCausalLM]
