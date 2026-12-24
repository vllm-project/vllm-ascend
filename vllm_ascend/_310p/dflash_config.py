# SPDX-License-Identifier: Apache-2.0
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig


def validate_dflash(spec):
    config = spec.speculator_config
    if type(config) is not DFlashSpeculatorConfig or spec.draft_sample_method != "greedy":
        raise NotImplementedError("310P requires a DFlash v1 draft and greedy drafting.")
    if config.sample_from_anchor:
        raise NotImplementedError("310P DFlash only supports fill-in drafting.")
    if getattr(spec, "prefill_context_kv_only", False):
        raise NotImplementedError("310P DFlash requires the full draft model during prefill.")
    # recurrent_gated_delta_rule_v310 returns without writing output when
    # a verification span (bonus plus K candidates) exceeds MAX_MTP.
    target = spec.target_model_config.hf_text_config
    if "linear_attention" in (getattr(target, "layer_types", None) or ()) and spec.num_speculative_tokens > 7:
        raise NotImplementedError("310P GDN verification requires num_speculative_tokens <= 7.")
