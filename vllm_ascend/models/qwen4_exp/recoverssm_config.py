# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp model eligibility and ownership of the MTP cache configuration."""

from copy import copy

from vllm_ascend.attention.gdn_recoverssm_backend import supports_tilelang_gdn_model

_QWEN4_MTP_ARCHITECTURES = frozenset({"Qwen4ExpMTP", "Qwen4MoeMTP"})


def is_qwen4_exp_gdn_model(config) -> bool:
    return supports_tilelang_gdn_model(config)


def isolate_qwen4_exp_mtp_cache_config(config) -> None:
    spec = config.speculative_config
    if (
        config.cache_config.use_replayssm
        and getattr(config.model_config, "architecture", None) in _QWEN4_MTP_ARCHITECTURES
        and spec is not None
        and config.model_config is getattr(spec, "draft_model_config", None)
    ):
        config.cache_config = copy(config.cache_config)
        config.cache_config.use_replayssm = False
        config.cache_config.use_kda_recoverssm = False
