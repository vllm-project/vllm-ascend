# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Expose Qwen4 MoE (`qwen4_moe`) checkpoints through the existing Qwen4Exp stack.

Temporary compatibility bridge until upstream vLLM and Transformers provide
native `qwen4_moe` support in both pinned vLLM baselines.
"""

from __future__ import annotations

from typing import Any

import transformers
from transformers import CONFIG_MAPPING
from vllm.config import vllm as vllm_config_module
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils.config import _CONFIG_REGISTRY

try:
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig,
    )
except ImportError:
    Qwen4ExpForConditionalGenerationConfig = None  # type: ignore[assignment]

_QWEN4_MOE_ARCH = "Qwen4MoeForConditionalGeneration"
_QWEN4_MOE_MODEL_TYPE = "qwen4_moe"


def _normalize_qwen4_moe_config_dict(config_dict: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(config_dict)
    for section in ("text", "vision"):
        section_key = f"{section}_config"
        section_cfg = normalized.get(section_key)
        if isinstance(section_cfg, dict):
            normalized[section_key] = {
                **section_cfg,
                "model_type": f"qwen4_exp_{section}",
            }
    normalized["model_type"] = "qwen4_exp"
    return normalized


def _build_qwen4_moe_config_adapter() -> type | None:
    qwen4_exp_config_cls: Any = getattr(transformers, "Qwen4ExpConfig", None)
    if qwen4_exp_config_cls is None:
        return None
    base_config_cls: Any = qwen4_exp_config_cls

    class Qwen4MoeConfigAdapter(base_config_cls):  # type: ignore[valid-type, misc]
        """Map `qwen4_moe` configs onto `Qwen4ExpConfig` instances."""

        model_type = _QWEN4_MOE_MODEL_TYPE

        def __init__(self, text_config=None, vision_config=None, **kwargs: Any) -> None:
            if isinstance(text_config, dict):
                text_config = {**text_config, "model_type": "qwen4_exp_text"}
            if isinstance(vision_config, dict):
                vision_config = {**vision_config, "model_type": "qwen4_exp_vision"}
            super().__init__(text_config=text_config, vision_config=vision_config, **kwargs)
            self.model_type = "qwen4_exp"

        @classmethod
        def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any):
            # Return a genuine Qwen4ExpConfig so Transformers AutoProcessor
            # and vLLM speculative MTP (`qwen4_exp` -> `qwen4_exp_mtp`) resolve
            # through exact class and model_type lookups.
            return base_config_cls.from_dict(
                _normalize_qwen4_moe_config_dict(config_dict),
                **kwargs,
            )

    return Qwen4MoeConfigAdapter


def apply_qwen4_moe_config_patch() -> None:
    """Register Qwen4 MoE config and runtime metadata unless already present upstream."""
    if Qwen4ExpForConditionalGenerationConfig is None:
        return

    if _QWEN4_MOE_MODEL_TYPE not in CONFIG_MAPPING and _QWEN4_MOE_MODEL_TYPE not in _CONFIG_REGISTRY:
        adapter_cls = _build_qwen4_moe_config_adapter()
        if adapter_cls is not None:
            _CONFIG_REGISTRY[_QWEN4_MOE_MODEL_TYPE] = adapter_cls

    MODELS_CONFIG_MAP.setdefault(_QWEN4_MOE_ARCH, Qwen4ExpForConditionalGenerationConfig)

    default_breakable = getattr(vllm_config_module, "DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES", None)
    if isinstance(default_breakable, frozenset) and _QWEN4_MOE_ARCH not in default_breakable:
        vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = default_breakable | {_QWEN4_MOE_ARCH}
        cache_clear = getattr(
            getattr(vllm_config_module, "default_breakable_cudagraph_architectures", None),
            "cache_clear",
            None,
        )
        if callable(cache_clear):
            cache_clear()


apply_qwen4_moe_config_patch()
