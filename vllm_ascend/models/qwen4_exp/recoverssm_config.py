# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Next-only policy; safe before model/operator initialization."""

from copy import copy


def is_next_gdn_model(config) -> bool:
    model = config.model_config
    hf = getattr(model, "hf_text_config", None)
    architectures = getattr(getattr(model, "hf_config", hf), "architectures", None)
    return getattr(hf, "model_type", None) == "qwen4_exp_text" and (
        not architectures
        or any(a in {"Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"} for a in architectures)
    )


def isolate_mtp_cache_config(config) -> None:
    speculative = getattr(config, "speculative_config", None)
    if (
        config.cache_config.use_replayssm
        and getattr(config.model_config, "architecture", None) == "Qwen4ExpMTP"
        and speculative is not None
        and config.model_config is getattr(speculative, "draft_model_config", None)
    ):
        # Qwen4Exp constructs an internal draft VllmConfig by replacing only
        # ModelConfig. CacheConfig is still shared with the target at this
        # point. Its QSA-only MTP blocks must not inherit target GDN recovery;
        # copy before clearing flags, or target recovery is disabled as well.
        config.cache_config = copy(config.cache_config)
        config.cache_config.use_replayssm = False
        config.cache_config.use_kda_recoverssm = False


def validate_execution_config(config, ascend_config) -> None:
    requested = (
        ascend_config.gdn_recoverssm_backend != "triton" or ascend_config.gdn_recoverssm_execution_config.capture_commit
    )
    # The internal QSA-only draft inherits additional_config but not recovery.
    if getattr(config.model_config, "architecture", None) == "Qwen4ExpMTP":
        return
    if requested and (not is_next_gdn_model(config) or not config.cache_config.use_replayssm):
        raise ValueError("Next GDN execution options require a Qwen4Exp target with --use-replayssm")
