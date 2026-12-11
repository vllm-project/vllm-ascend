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
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile

INT8_C8_SCALE_BYTES: Final = 4
INT8_C8_QUANT_MAX: Final = 127
INT8_C8_SCALE_MIN: Final = torch.finfo(torch.float32).eps
INT8_C8_QSA_QUANT_TYPE: Final = "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL"
INT8_C8_INDEXER_QUANT_TYPE: Final = "QK_INT8_DYNAMIC"
FP8_INDEXER_QUANT_TYPE: Final = "QK_FP8_DYNAMIC"


class QSAKVCacheFormat(str, Enum):
    """Logical QSA KV-cache format decoupled from Ascend chip generation."""

    BF16 = "bf16"
    MXFP8_C8 = "mxfp8_c8"
    INT8_C8 = "int8_c8"


def qsa_c8_key_scale_bytes(kv_format: QSAKVCacheFormat, head_dim: int) -> int:
    """Return the byte width of one head's dynamic K scale in a HiSparse row."""
    if kv_format is QSAKVCacheFormat.INT8_C8 and head_dim > 0 and head_dim % INT8_C8_SCALE_BYTES == 0:
        return INT8_C8_SCALE_BYTES
    if kv_format is QSAKVCacheFormat.MXFP8_C8 and head_dim > 0 and head_dim % 32 == 0:
        return head_dim // 32
    raise ValueError("QSA C8 HiSparse requires aligned INT8 or MXFP8 head geometry")


def qsa_c8_row_width(kv_format: QSAKVCacheFormat, num_kv_heads: int, head_dim: int) -> int:
    """Return the byte width of a padded opaque QSA C8 HiSparse token row."""
    if num_kv_heads <= 0:
        raise ValueError("QSA C8 HiSparse requires at least one KV head")
    head_width = 2 * head_dim + qsa_c8_key_scale_bytes(kv_format, head_dim)
    return num_kv_heads * ((head_width + 31) // 32 * 32)


class QSAIndexerFormat(str, Enum):
    """Logical QSA LightningIndexerV2 compressed-key cache format."""

    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    INT8_DYNAMIC = "int8_dynamic"


@dataclass(frozen=True)
class QSAMXFP8Spec(FullAttentionSpec):
    """QSA FP8 E4M3 payload with separately budgeted contiguous E8M0 scales (A5)."""

    # The layerwise allocator exposes one window and cannot address the separate scale banks.
    supports_layerwise_reuse = False


@dataclass(frozen=True, kw_only=True)
class QSAInt8C8Spec(FullAttentionSpec):
    """QSA INT8 payload keeping logical head dimensions while accounting for FP32 K scales (A2/A3)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dtype != torch.int8 or self.head_size != self.head_size_v or self.head_size % INT8_C8_SCALE_BYTES:
            raise ValueError("QSA INT8 C8 requires INT8 storage and equal, FP32-aligned logical K/V widths")
        object.__setattr__(self, "num_head_slots", 2)
        object.__setattr__(self, "state_content_bytes", self.num_kv_heads * self.storage_head_size)

    @property
    def storage_head_size(self) -> int:
        return self.head_size + INT8_C8_SCALE_BYTES


# Alias retained for Mooncake P/D transfer and unit-test compatibility.
QSAC8Spec = QSAInt8C8Spec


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
    if kv_format is QSAKVCacheFormat.BF16 and indexer_format is QSAIndexerFormat.BF16:
        return
    profile = get_current_hardware_profile()
    if kv_format is QSAKVCacheFormat.INT8_C8 or indexer_format is QSAIndexerFormat.INT8_DYNAMIC:
        if torch.npu.is_available() and not profile.supports(HardwareCapability.INT8_QLI_V2_REQUEST_BATCHED_DECODE):
            raise ValueError("QSA INT8 C8 requires an Ascend A3 INT8 LightningIndexerV2 backend.")
    if kv_format is QSAKVCacheFormat.MXFP8_C8:
        # Note: CPU unit tests run under mocked profiles; enforce strict MXFP8
        # capability checks when executing on a real NPU device.
        if torch.npu.is_available() and not profile.supports_weight_format(WeightFormat.MXFP8):
            raise ValueError("QSA MXFP8 C8 KV cache requires Ascend A5 MXFP8 hardware support.")
    if indexer_format is QSAIndexerFormat.FP8_E4M3:
        if torch.npu.is_available() and not profile.supports(HardwareCapability.INDEXER_QUANT_CACHE):
            raise ValueError("QSA FP8 E4M3 LightningIndexerV2 requires INDEXER_QUANT_CACHE capability.")


class QSAStaticInt8VParameters(torch.nn.Module):
    """Load ModelSlim's flattened FP32 (KV head, channel) V scales for A2/A3 INT8 C8."""

    def __init__(self, total_heads: int, dim: int, tp_size: int, tp_rank: int) -> None:
        super().__init__()
        if min(total_heads, dim, tp_size) <= 0 or not 0 <= tp_rank < tp_size:
            raise ValueError("Invalid QSA V-scale tensor-parallel geometry")
        if max(total_heads, tp_size) % min(total_heads, tp_size):
            raise ValueError("QSA KV heads and TP size must divide each other")
        self.total_heads, self.dim = total_heads, dim
        self.local_heads = max(1, total_heads // tp_size)
        replicas = max(1, tp_size // total_heads)
        self.head_start = (tp_rank // replicas) * self.local_heads
        self.scale = torch.nn.Parameter(
            torch.full((self.local_heads, dim), float("nan"), dtype=torch.float32),
            requires_grad=False,
        )
        self.offset = torch.nn.Parameter(torch.zeros((self.local_heads, dim), dtype=torch.int8), requires_grad=False)
        self.scale.weight_loader = self.load_scale  # type: ignore[attr-defined]
        self.offset.weight_loader = self.load_offset  # type: ignore[attr-defined]

    def _shard(self, weight: torch.Tensor) -> torch.Tensor:
        if weight.numel() != self.total_heads * self.dim:
            raise ValueError("QSA V parameter must contain one value per global KV head/channel")
        return weight.reshape(self.total_heads, self.dim).narrow(0, self.head_start, self.local_heads)

    def load_scale(self, param: torch.Tensor, weight: torch.Tensor) -> None:
        if weight.dtype != torch.float32:
            raise ValueError("QSA INT8 V scale must be FP32")
        shard = self._shard(weight)
        if not torch.isfinite(shard).all() or not (shard > 0).all():
            raise ValueError("QSA INT8 V scale must be finite and positive")
        param.data.copy_(shard)

    def load_offset(self, param: torch.Tensor, weight: torch.Tensor) -> None:
        shard = self._shard(weight)
        if not (shard == 0).all():
            raise ValueError("Native INT8 GBSA requires symmetric V with zero offset")
        param.data.copy_(shard)

    def process_weights_after_loading(self) -> None:
        scale, offset = self.scale.detach().cpu(), self.offset.detach().cpu()
        if not torch.isfinite(scale).all() or not (scale > 0).all() or (offset != 0).any():
            raise ValueError("Missing or invalid calibrated QSA INT8 V quantization parameters")


def qsa_int8_c8_indexer_cache_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose dense INT8 codes and FP16 scales within each A2/A3 indexer page."""
    if cache.ndim != 4 or cache.dtype != torch.int8 or min(cache.shape) <= 0:
        raise ValueError("QSA INT8 C8 indexer cache must be a nonempty 4-D INT8 tensor")
    width = cache.shape[-1] - INT8_C8_SCALE_BYTES
    if width <= 0 or width % INT8_C8_SCALE_BYTES or cache.stride(-1) != 1:
        raise ValueError("QSA INT8 C8 head width must be positive and FP32 aligned")
    if (
        any(stride % INT8_C8_SCALE_BYTES for stride in cache.stride()[:-1])
        or cache.storage_offset() % INT8_C8_SCALE_BYTES
    ):
        raise ValueError("QSA INT8 C8 page and record offsets must be FP32 aligned")
    if cache.shape[2] != 1:
        raise ValueError("QSA INT8 C8 indexer requires one KV head")
    pages, states = cache.shape[:2]
    codes = cache.as_strided((pages, states, 1, width), (cache.stride(0), width, width, 1))
    scale_storage = cache.view(torch.float16)
    scales = scale_storage.as_strided(
        (pages, states, 1),
        (cache.stride(0) // 2, 1, 1),
        storage_offset=cache.storage_offset() // 2 + states * width // 2,
    )
    return codes, scales


__all__ = [
    "FP8_INDEXER_QUANT_TYPE",
    "INT8_C8_INDEXER_QUANT_TYPE",
    "INT8_C8_QSA_QUANT_TYPE",
    "INT8_C8_QUANT_MAX",
    "INT8_C8_SCALE_BYTES",
    "INT8_C8_SCALE_MIN",
    "QSAC8Spec",
    "QSAInt8C8Spec",
    "QSAStaticInt8VParameters",
    "qsa_int8_c8_indexer_cache_views",
    "QSAIndexerFormat",
    "QSAKVCacheFormat",
    "QSAMXFP8Spec",
    "layer_kv_format",
    "qsa_c8_key_scale_bytes",
    "qsa_c8_row_width",
    "resolve_qsa_indexer_format",
    "resolve_qsa_kv_cache_format",
    "uses_qsa_int8_c8_quantization",
    "validate_qsa_format_hardware_support",
]
