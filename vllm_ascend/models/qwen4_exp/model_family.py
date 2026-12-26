# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target and draft model identifiers shared by QSA and GDN.

Keep this module free of worker/operator imports: platform validation runs
before NPU workers and their custom operators are initialized.
"""

from collections.abc import Sequence
from typing import Any

# Must stay 1:1 aligned with architectures registered to vllm_ascend.models.qwen4_exp
# in vllm_ascend/models/__init__.py.
QWEN4_TARGET_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    }
)

# Covers both #24922 normalized "qwen4_exp_text" and native vLLM #71659 "qwen4_moe_text".
QWEN4_TEXT_MODEL_TYPES = frozenset({"qwen4_exp_text", "qwen4_moe_text"})

# Covers both #24922 derived "Qwen4ExpMTP" and native vLLM #71659 "Qwen4MoeMTP".
QWEN4_MTP_ARCHITECTURES = frozenset({"Qwen4ExpMTP", "Qwen4MoeMTP"})


QWEN4_MODEL_TYPES = QWEN4_TEXT_MODEL_TYPES | {"qwen4_exp", "qwen4_moe"}


def model_architectures(model_config: Any) -> Sequence[str]:
    architecture = getattr(model_config, "architecture", None)
    if architecture is not None:
        return (architecture,)
    return (
        getattr(model_config, "architectures", None)
        or getattr(getattr(model_config, "hf_config", None), "architectures", None)
        or ()
    )


def is_qwen4_target(model_config: Any) -> bool:
    """Prefer the registered architecture. Early cache planning may only have a HF config."""
    architectures = model_architectures(model_config)
    if architectures:
        return not QWEN4_TARGET_ARCHITECTURES.isdisjoint(architectures)
    hf = getattr(model_config, "hf_config", None)
    text = getattr(model_config, "hf_text_config", None)
    model_type = getattr(hf, "model_type", None) or getattr(text, "model_type", None)
    return model_type in QWEN4_MODEL_TYPES
