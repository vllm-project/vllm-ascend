# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 model eligibility selectors for GDN RecoverSSM.

Keep this module free of worker/operator imports: platform validation runs
before NPU workers and their custom operators are initialized.
"""

from typing import Any

from .model_family import (
    QWEN4_MTP_ARCHITECTURES as QWEN4_MTP_ARCHITECTURES,
)
from .model_family import (
    QWEN4_TARGET_ARCHITECTURES as QWEN4_GDN_ARCHITECTURES,
)
from .model_family import (
    QWEN4_TEXT_MODEL_TYPES as QWEN4_GDN_TEXT_MODEL_TYPES,
)
from .model_family import (
    model_architectures,
)


def is_qwen4_exp_gdn_model(config: Any) -> bool:
    model = getattr(config, "model_config", None)
    spec = getattr(config, "speculative_config", None)
    if model is None or (spec is not None and model is getattr(spec, "draft_model_config", None)):
        return False
    hf_text = getattr(model, "hf_text_config", None)
    if getattr(hf_text, "model_type", None) not in QWEN4_GDN_TEXT_MODEL_TYPES:
        return False
    return any(name in QWEN4_GDN_ARCHITECTURES for name in model_architectures(model))
