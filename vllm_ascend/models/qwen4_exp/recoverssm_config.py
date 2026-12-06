# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp (Next) RecoverSSM model identification and MTP config isolation.

Keep this module free of worker/operator imports: platform validation runs
before NPU workers and their custom operators are initialized.
"""

from copy import copy

_QWEN4_EXP_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    }
)


def is_qwen4_exp_gdn_model(config) -> bool:
    """Return whether config targets a Qwen4Exp GDN model."""
    model = config.model_config
    hf = getattr(model, "hf_text_config", None) if model is not None else None
    if hf is None:
        return False
    architectures = getattr(getattr(model, "hf_config", hf), "architectures", None)
    return getattr(hf, "model_type", None) == "qwen4_exp_text" and (
        not architectures or any(architecture in _QWEN4_EXP_ARCHITECTURES for architecture in architectures)
    )


def isolate_qwen4_exp_mtp_cache_config(config) -> None:
    """Detach Qwen4Exp's internal QSA-only MTP draft from target GDN recovery."""
    speculative = getattr(config, "speculative_config", None)
    if (
        config.cache_config.use_replayssm
        and getattr(config.model_config, "architecture", None) == "Qwen4ExpMTP"
        and speculative is not None
        and config.model_config is getattr(speculative, "draft_model_config", None)
    ):
        # Qwen4Exp constructs an internal draft VllmConfig by replacing only
        # ModelConfig. CacheConfig is still shared with the target at this
        # point. Copy before clearing flags, or target recovery is disabled.
        config.cache_config = copy(config.cache_config)
        config.cache_config.use_replayssm = False
        config.cache_config.use_kda_recoverssm = False
