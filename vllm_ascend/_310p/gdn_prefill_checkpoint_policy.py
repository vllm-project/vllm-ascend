# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Resolve 310P GDN prefill checkpoint enablement without core config edits."""

from __future__ import annotations

from typing import Any


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def gdn_prefill_checkpoints_enabled(vllm_config: Any, typed_setting: bool) -> bool:
    """Honor an explicit user value; otherwise auto-enable in the 310P path.

    ``gdn_internal_prefill_checkpoints`` keeps its legacy ``bool`` field in
    ``AscendConfig``. When the raw additional_config dict exists and does not
    contain the key, the 310P implementation defaults to enabled while
    explicit ``true``/``false`` still override it.
    """
    additional = getattr(vllm_config, "additional_config", None)
    if isinstance(additional, dict):
        if "gdn_internal_prefill_checkpoints" in additional:
            return _coerce_bool(additional["gdn_internal_prefill_checkpoints"])
        return True
    return bool(typed_setting)
