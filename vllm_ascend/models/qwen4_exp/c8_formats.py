# SPDX-License-Identifier: Apache-2.0
"""Resolve QSA formats before cache allocation.

Keep ModelSlim recipe recognition here so unsupported A2/A3 checkpoints
fail at construction instead of silently using BF16 storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Final

import torch

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.gbsa import GBSAQuantMode

from .qsa_quantization import modelslim_layer_recipe

INT8_C8_QSA_QUANT_TYPE: Final = "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL"
INT8_C8_INDEXER_QUANT_TYPE: Final = "QK_INT8_DYNAMIC"
FP8_INDEXER_QUANT_TYPE: Final = "QK_FP8_DYNAMIC"
MXFP4_QSA_QUANT_TYPE: Final = "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"
MXFP4_INDEXER_QUANT_TYPE: Final = "QK_MXFP4_DYNAMIC"


class QSAKVCacheFormat(str, Enum):
    """Logical QSA KV-cache format decoupled from Ascend chip generation."""

    BF16 = "bf16"
    MXFP8_C8 = "mxfp8_c8"
    MXFP4_C4 = "mxfp4_c4"
    INT8_C8 = "int8_c8"

    @property
    def gbsa_metadata(self) -> tuple[str, GBSAQuantMode]:
        """Metadata field and CANN mode shared by graph preparation and execution."""
        if self is QSAKVCacheFormat.MXFP4_C4:
            return "qsa_mxfp4_gbsa_metadata", GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
        if self is QSAKVCacheFormat.MXFP8_C8:
            return "qsa_mxfp8_gbsa_metadata", GBSAQuantMode.MXFP8
        if self is QSAKVCacheFormat.BF16:
            return "qsa_gbsa_metadata", GBSAQuantMode.NO_QUANT
        raise NotImplementedError("Qwen4 A2/A3 INT8 C8 GBSA is not implemented.")


class QSAIndexerFormat(str, Enum):
    """Logical QSA LightningIndexerV2 compressed-key cache format."""

    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    MXFP4 = "mxfp4"
    INT8_DYNAMIC = "int8_dynamic"

    @property
    def quant_mode(self) -> int:
        """CANN QuantLightningIndexerV2 mode, or zero for BF16 LightningIndexerV2."""
        if self is QSAIndexerFormat.INT8_DYNAMIC:
            raise NotImplementedError("Qwen4 A2/A3 INT8 C8 LightningIndexer is not implemented.")
        return {QSAIndexerFormat.BF16: 0, QSAIndexerFormat.FP8_E4M3: 1, QSAIndexerFormat.MXFP4: 5}[self]


@dataclass(frozen=True)
class QSAMXSpec(FullAttentionSpec):
    """QSA payload with logical head dimensions and separate E8M0 scale pages."""

    # The layerwise allocator exposes one window and cannot address the separate scale banks.
    supports_layerwise_reuse = False
    values_per_byte: ClassVar[int] = 1


@dataclass(frozen=True)
class QSAMXFP8Spec(QSAMXSpec):
    """One E4M3 value per payload byte."""


@dataclass(frozen=True)
class QSAMXFP4Spec(QSAMXSpec):
    """Two packed E2M1 values per payload byte."""

    values_per_byte: ClassVar[int] = 2


def layer_kv_format(layer: Any, fallback_dtype: str = "auto") -> QSAKVCacheFormat:
    fmt = getattr(layer, "qsa_kv_format", None)
    if isinstance(fmt, QSAKVCacheFormat):
        return fmt
    dtype = getattr(layer, "kv_cache_dtype", fallback_dtype)
    if dtype == "mxfp4":
        return QSAKVCacheFormat.MXFP4_C4
    if dtype == "mxfp8":
        return QSAKVCacheFormat.MXFP8_C8
    return QSAKVCacheFormat.BF16


def resolve_qsa_kv_cache_format(
    quant_config: Any,
    prefix: str,
    *,
    effective_cache_dtype: str,
) -> QSAKVCacheFormat:
    """Resolve the format backend for one QSA main attention layer."""
    description = getattr(quant_config, "quant_description", {}) or {}
    if effective_cache_dtype == "mxfp4":
        if modelslim_layer_recipe(description, prefix, "quant_type") != MXFP4_QSA_QUANT_TYPE:
            raise ValueError(f"{prefix}: --kv-cache-dtype mxfp4 requires a QSA MXFP4 per-channel V recipe")
        return QSAKVCacheFormat.MXFP4_C4
    if effective_cache_dtype == "mxfp8":
        if modelslim_layer_recipe(description, prefix, "quant_type") == MXFP4_QSA_QUANT_TYPE:
            raise ValueError(f"{prefix}: use --kv-cache-dtype mxfp4 for this C4 checkpoint")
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
    if main_format in (QSAKVCacheFormat.MXFP8_C8, QSAKVCacheFormat.MXFP4_C4):
        recipe = modelslim_layer_recipe(description, prefix.removesuffix(".indexer"), "indexer.quant_type")
        if recipe == FP8_INDEXER_QUANT_TYPE:
            return QSAIndexerFormat.FP8_E4M3
        if main_format is QSAKVCacheFormat.MXFP4_C4 and recipe is not None:
            if recipe == MXFP4_INDEXER_QUANT_TYPE:
                return QSAIndexerFormat.MXFP4
            raise ValueError(f"{prefix}: unsupported QSA indexer recipe {recipe}")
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
    # A skipped MX layer still carries its checkpoint recipe but runs in BF16.
    mx_recipes = (
        (FP8_INDEXER_QUANT_TYPE, MXFP4_INDEXER_QUANT_TYPE)
        if indexer
        else ("QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL", MXFP4_QSA_QUANT_TYPE)
    )
    if mode in mx_recipes:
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
    if kv_format is QSAKVCacheFormat.MXFP4_C4 or indexer_format is QSAIndexerFormat.MXFP4:
        if not profile.supports_weight_format(WeightFormat.MXFP4):
            raise ValueError("QSA MXFP4 requires Ascend 950 hardware support.")
    if kv_format is QSAKVCacheFormat.MXFP8_C8:
        # Note: CPU unit tests run under mocked profiles; enforce strict MXFP8
        # capability checks when executing on a real NPU device.
        if torch.npu.is_available() and not profile.supports_weight_format(WeightFormat.MXFP8):
            raise ValueError("QSA MXFP8 C8 KV cache requires Ascend A5 MXFP8 hardware support.")
    if indexer_format in (QSAIndexerFormat.FP8_E4M3, QSAIndexerFormat.MXFP4):
        if torch.npu.is_available() and not profile.supports(HardwareCapability.INDEXER_QUANT_CACHE):
            raise ValueError("Quantized QSA LightningIndexerV2 requires INDEXER_QUANT_CACHE capability.")


__all__ = [
    "FP8_INDEXER_QUANT_TYPE",
    "INT8_C8_INDEXER_QUANT_TYPE",
    "INT8_C8_QSA_QUANT_TYPE",
    "QSAIndexerFormat",
    "QSAKVCacheFormat",
    "QSAMXFP4Spec",
    "QSAMXFP8Spec",
    "QSAMXSpec",
    "layer_kv_format",
    "resolve_qsa_indexer_format",
    "resolve_qsa_kv_cache_format",
    "uses_qsa_int8_c8_quantization",
    "validate_qsa_format_hardware_support",
]
