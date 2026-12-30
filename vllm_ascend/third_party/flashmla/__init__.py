# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend FlashMLA dispatcher and Python calling interface."""

from vllm_ascend.ops.third_party_ops.flash_mla import (
    LIBRARY_PATH,
    UNAVAILABLE_REASON,
    is_flashmla_available,
)

from .fused_norm_rope_attn_rope_cast import decode, prefill

__all__ = [
    "LIBRARY_PATH",
    "UNAVAILABLE_REASON",
    "decode",
    "is_flashmla_available",
    "prefill",
]
