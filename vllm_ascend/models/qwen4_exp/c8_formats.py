# SPDX-License-Identifier: Apache-2.0
"""Resolve QSA formats before cache allocation.

Keep ModelSlim recipe recognition here so unsupported A2/A3 checkpoints
fail at construction instead of silently using BF16 storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

import torch

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.core.kv_cache_interface import KVCacheComponentLayout, KVCacheComponentLayoutProvider
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile

INT8_C8_QSA_QUANT_TYPE: Final = "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL"
INT8_C8_INDEXER_QUANT_TYPE: Final = "QK_INT8_DYNAMIC"
FP8_INDEXER_QUANT_TYPE: Final = "QK_FP8_DYNAMIC"


class QSAKVCacheFormat(str, Enum):
    """Logical QSA KV-cache format decoupled from Ascend chip generation."""

    BF16 = "bf16"
    MXFP8_C8 = "mxfp8_c8"
    INT8_C8 = "int8_c8"


class QSAIndexerFormat(str, Enum):
    """Logical QSA LightningIndexerV2 compressed-key cache format."""

    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    INT8_DYNAMIC = "int8_dynamic"


@dataclass(frozen=True)
class QSAMXFP8Spec(FullAttentionSpec, KVCacheComponentLayoutProvider):
    """QSA FP8 E4M3 payload with separately budgeted contiguous E8M0 scales (A5)."""

    # The layerwise allocator exposes one window and cannot address the separate scale banks.
    supports_layerwise_reuse = False

    def get_kv_cache_component_layouts(self, kv_cache_layout: Any) -> tuple[KVCacheComponentLayout, ...]:
        # Import lazily because the allocator imports this spec.
        from vllm_ascend.models.qwen4_exp.cache_config import use_hnd_kv_cache_layout
        from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, MXFP8_GROUP_SIZE

        hnd = use_hnd_kv_cache_layout(kv_cache_layout)

        def component(rows: int, width: int, dtype: torch.dtype) -> KVCacheComponentLayout:
            axes = (self.num_kv_heads, rows) if hnd else (rows, self.num_kv_heads)
            return KVCacheComponentLayout((*axes, width), dtype, 0 if hnd else 1)

        # V scales store two groups per page and paired E8M0 slots per channel.
        return (
            component(GBSA_PAGE_SIZE, self.head_size, self.dtype),
            component(GBSA_PAGE_SIZE, self.head_size, self.dtype),
            component(GBSA_PAGE_SIZE, self.head_size // MXFP8_GROUP_SIZE, torch.uint8),
            component(2, self.head_size * 2, torch.uint8),
        )


def layer_kv_format(layer: Any, fallback_dtype: str = "auto") -> QSAKVCacheFormat:
    fmt = getattr(layer, "qsa_kv_format", None)
    if isinstance(fmt, QSAKVCacheFormat):
        return fmt
    if getattr(layer, "kv_cache_dtype", fallback_dtype) == "mxfp8":
        return QSAKVCacheFormat.MXFP8_C8
    return QSAKVCacheFormat.BF16


def resolve_qsa_kv_cache_format(
    quant_config: Any,
    prefix: str,
    *,
    effective_cache_dtype: str,
) -> QSAKVCacheFormat:
    """Resolve the format backend for one QSA main attention layer."""
    if effective_cache_dtype == "mxfp8":
        return QSAKVCacheFormat.MXFP8_C8
    if uses_qsa_int8_c8_quantization(quant_config, prefix, indexer=False):
        return QSAKVCacheFormat.INT8_C8
    return QSAKVCacheFormat.BF16


def resolve_qsa_indexer_format(
    quant_config: Any,
    prefix: str,
    *,
    main_format: QSAKVCacheFormat,
) -> QSAIndexerFormat:
    """Resolve the compressed-key format for one QSA LightningIndexerV2."""
    description = getattr(quant_config, "quant_description", {}) or {}
    if main_format is QSAKVCacheFormat.MXFP8_C8:
        recipe_key = f"{prefix}.indexer.quant_type"
        if description.get(recipe_key, description.get(f"model.{recipe_key}")) == FP8_INDEXER_QUANT_TYPE:
            return QSAIndexerFormat.FP8_E4M3
        return QSAIndexerFormat.BF16
    indexer_prefix = prefix if prefix.endswith(".indexer") else f"{prefix}.indexer"
    if uses_qsa_int8_c8_quantization(quant_config, indexer_prefix, indexer=True):
        return QSAIndexerFormat.INT8_DYNAMIC
    return QSAIndexerFormat.BF16


def uses_qsa_int8_c8_quantization(quant_config: Any, prefix: str, *, indexer: bool = False) -> bool:
    """Check whether ModelSlim declares the A2/A3 INT8 C8 recipe on ``prefix``."""
    description = getattr(quant_config, "quant_description", {}) or {}
    key = f"{prefix}.quant_type"
    if key not in description:
        return False
    mode = description[key]
    expected = INT8_C8_INDEXER_QUANT_TYPE if indexer else INT8_C8_QSA_QUANT_TYPE
    # A skipped MXFP8 layer still carries its checkpoint recipe but runs in BF16.
    if mode == (FP8_INDEXER_QUANT_TYPE if indexer else "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"):
        return False
    if mode != expected:
        raise ValueError(f"Unsupported QSA FA3 mode {mode!r} for {prefix}; expected {expected}")
    return True


def validate_qsa_format_hardware_support(
    kv_format: QSAKVCacheFormat,
    indexer_format: QSAIndexerFormat,
) -> None:
    """Validate format compatibility against HardwareProfile capabilities."""
    # TODO(A2/A3): Add INT8 cache views, weight loading and GBSA/Indexer kernels
    # together with Union restoration and P/D validation. Replace this guard
    # and its rejection test with capability checks and an A3 startup test.
    if kv_format is QSAKVCacheFormat.INT8_C8 or indexer_format is QSAIndexerFormat.INT8_DYNAMIC:
        raise NotImplementedError("Qwen4 A2/A3 INT8 C8 cache-store and attention kernels are not implemented.")
    if kv_format is QSAKVCacheFormat.BF16 and indexer_format is QSAIndexerFormat.BF16:
        return
    profile = get_current_hardware_profile()
    if kv_format is QSAKVCacheFormat.MXFP8_C8:
        # Note: CPU unit tests run under mocked profiles; enforce strict MXFP8
        # capability checks when executing on a real NPU device.
        if torch.npu.is_available() and not profile.supports_weight_format(WeightFormat.MXFP8):
            raise ValueError("QSA MXFP8 C8 KV cache requires Ascend A5 MXFP8 hardware support.")
    if indexer_format is QSAIndexerFormat.FP8_E4M3:
        if torch.npu.is_available() and not profile.supports(HardwareCapability.INDEXER_QUANT_CACHE):
            raise ValueError("QSA FP8 E4M3 LightningIndexerV2 requires INDEXER_QUANT_CACHE capability.")


__all__ = [
    "FP8_INDEXER_QUANT_TYPE",
    "INT8_C8_INDEXER_QUANT_TYPE",
    "INT8_C8_QSA_QUANT_TYPE",
    "QSAIndexerFormat",
    "QSAKVCacheFormat",
    "QSAMXFP8Spec",
    "layer_kv_format",
    "resolve_qsa_indexer_format",
    "resolve_qsa_kv_cache_format",
    "uses_qsa_int8_c8_quantization",
    "validate_qsa_format_hardware_support",
]
