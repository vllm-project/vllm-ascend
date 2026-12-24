# SPDX-License-Identifier: Apache-2.0
"""Shared model-config normalization for cache layout providers."""

from __future__ import annotations

import re
from typing import Any


def model_configs(vllm_config: Any) -> tuple[Any, Any]:
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "hf_config", None), getattr(model_config, "hf_text_config", None)


def normalized_model_types(vllm_config: Any) -> set[str]:
    hf_config, hf_text_config = model_configs(vllm_config)
    return {
        str(getattr(config, "model_type", "")).lower().replace("-", "_").replace(".", "_")
        for config in (hf_config, hf_text_config)
        if getattr(config, "model_type", None)
    }


def primary_model_type(vllm_config: Any) -> str:
    hf_config, hf_text_config = model_configs(vllm_config)
    config = hf_text_config if getattr(hf_text_config, "model_type", None) else hf_config
    return str(getattr(config, "model_type", "unknown")).lower().replace("-", "_").replace(".", "_")


def normalize_model_family(model_type: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", model_type).strip("_") or "unknown"
