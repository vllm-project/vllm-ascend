# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 model eligibility and ownership of the MTP cache configuration.

Keep this module free of worker/operator imports: platform validation runs
before NPU workers and their custom operators are initialized.
"""

from collections.abc import Sequence
from copy import copy
from typing import Any

# Must stay 1:1 aligned with architectures registered to vllm_ascend.models.qwen4_exp
# in vllm_ascend/models/__init__.py.
QWEN4_GDN_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    }
)

# Covers both #24922 normalized "qwen4_exp_text" and native vLLM #71659 "qwen4_moe_text".
QWEN4_GDN_TEXT_MODEL_TYPES = frozenset({"qwen4_exp_text", "qwen4_moe_text"})

# Covers both #24922 derived "Qwen4ExpMTP" and native vLLM #71659 "Qwen4MoeMTP".
QWEN4_MTP_ARCHITECTURES = frozenset({"Qwen4ExpMTP", "Qwen4MoeMTP"})


def _iter_config_architectures(model_config: Any) -> Sequence[str]:
    architecture = getattr(model_config, "architecture", None)
    if architecture is not None:
        return (architecture,)
    return (
        getattr(model_config, "architectures", None)
        or getattr(getattr(model_config, "hf_config", None), "architectures", None)
        or ()
    )


def is_qwen4_exp_gdn_model(config: Any) -> bool:
    model = getattr(config, "model_config", None)
    spec = getattr(config, "speculative_config", None)
    if model is None or (spec is not None and model is getattr(spec, "draft_model_config", None)):
        return False
    hf_text = getattr(model, "hf_text_config", None)
    if getattr(hf_text, "model_type", None) not in QWEN4_GDN_TEXT_MODEL_TYPES:
        return False
    return any(name in QWEN4_GDN_ARCHITECTURES for name in _iter_config_architectures(model))


def isolate_qwen4_exp_mtp_cache_config(config: Any) -> None:
    spec = getattr(config, "speculative_config", None)
    model = getattr(config, "model_config", None)
    if (
        getattr(config.cache_config, "use_replayssm", False)
        and model is not None
        and spec is not None
        and model is getattr(spec, "draft_model_config", None)
        and any(name in QWEN4_MTP_ARCHITECTURES for name in _iter_config_architectures(model))
    ):
        config.cache_config = copy(config.cache_config)
        config.cache_config.use_replayssm = False
        config.cache_config.use_kda_recoverssm = False
