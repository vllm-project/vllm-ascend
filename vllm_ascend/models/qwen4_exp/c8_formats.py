# SPDX-License-Identifier: Apache-2.0
"""Unified KV-cache format descriptors and scale contracts for Qwen3.8 QSA C8.

Architecture Overview:
- Layer 1 (Common QSA Framework): ``qsa.py``, ``cache_config.py``,
  ``input_adapter.py``, ``lightning_indexer.py``, ``union_layout.py``, ``mtp.py``
  drive scheduling, P/D transfer, MTP mapping, and Union page planning without
  branching on chip model names.
- Layer 2 (KV Cache Format Backends): :class:`QSAKVCacheFormat` decouples data
  representation from hardware platform:
  * ``BF16`` (fallback / skipped draft layers)
  * ``MXFP8_C8`` (Ascend A5: dynamic MXFP8 Q/K + calibrated per-channel E8M0 V,
    with separate ``qsa_k_scale`` / ``qsa_v_scale`` slab regions)
  * ``INT8_C8`` (Ascend A2 / A3: dynamic INT8 Q/K with FP32 scales
    packed per 128-token page + calibrated per-channel FP32 V scales)
- Layer 3 (Hardware Operator Dispatch): ``HardwareProfile`` capabilities select
  chip-specific GBSA / QLI / cache-store kernels and alignment rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

import torch

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE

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

    def validate_head_major_scale_page(self, cache: torch.Tensor) -> None:
        valid_shapes = ((self.num_kv_heads, GBSA_PAGE_SIZE, 1), (self.num_kv_heads, GBSA_PAGE_SIZE))
        if cache.dtype != torch.float32 or cache.shape[1:] not in valid_shapes:
            raise ValueError(
                f"QSA INT8 K scales require FP32 pages shaped [kv_heads, {GBSA_PAGE_SIZE}, 1] "
                f"(or [kv_heads, {GBSA_PAGE_SIZE}])."
            )

    @property
    def storage_head_size(self) -> int:
        return self.head_size + INT8_C8_SCALE_BYTES


def layer_kv_format(layer: Any, fallback_dtype: str = "auto") -> QSAKVCacheFormat:
    fmt = getattr(layer, "qsa_kv_format", None)
    if isinstance(fmt, QSAKVCacheFormat):
        return fmt
    if getattr(layer, "kv_cache_dtype", fallback_dtype) == "mxfp8":
        return QSAKVCacheFormat.MXFP8_C8
    return QSAKVCacheFormat.BF16


def is_qsa_kv_cache_layer_skipped(cache_config: Any, prefix: str) -> bool:
    """Return whether ``prefix`` is opted out via ``--kv-cache-dtype-skip-layers``."""
    skip_layers = getattr(cache_config, "kv_cache_dtype_skip_layers", None) or ()
    if not skip_layers:
        return False
    if prefix in skip_layers:
        return True
    from vllm.model_executor.models.utils import extract_layer_index

    try:
        return str(extract_layer_index(prefix)) in skip_layers
    except (IndexError, ValueError):
        return False


def resolve_qsa_kv_cache_format(
    quant_config: Any,
    prefix: str,
    *,
    effective_cache_dtype: str,
    cache_config: Any = None,
) -> QSAKVCacheFormat:
    """Resolve the format backend for one QSA main attention layer."""
    if is_qsa_kv_cache_layer_skipped(cache_config, prefix):
        return QSAKVCacheFormat.BF16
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
    cache_config: Any = None,
) -> QSAIndexerFormat:
    """Resolve the compressed-key format for one QSA LightningIndexerV2."""
    if is_qsa_kv_cache_layer_skipped(cache_config, prefix):
        return QSAIndexerFormat.BF16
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


def uses_qsa_int8_c8_target_layers(quant_config: Any) -> bool:
    """Return whether described target QSA main layers use INT8 C8 storage."""
    description = getattr(quant_config, "quant_description", None) or {}
    target_modes = [
        mode
        for key, mode in description.items()
        if key.endswith(".self_attn.quant_type") and "mtp" not in key.split(".")
    ]
    return bool(target_modes) and all(mode == INT8_C8_QSA_QUANT_TYPE for mode in target_modes)


def validate_qsa_format_hardware_support(
    kv_format: QSAKVCacheFormat,
    indexer_format: QSAIndexerFormat,
) -> None:
    """Validate format compatibility against HardwareProfile capabilities."""
    if kv_format is QSAKVCacheFormat.BF16 and indexer_format is QSAIndexerFormat.BF16:
        return
    profile = get_current_hardware_profile()
    if kv_format is QSAKVCacheFormat.MXFP8_C8:
        # Note: CPU unit tests run under mocked profiles; enforce strict MXFP8
        # capability checks when executing on a real NPU device.
        if torch.npu.is_available() and not profile.supports_weight_format(WeightFormat.MXFP8):
            raise ValueError("QSA MXFP8 C8 KV cache requires Ascend A5 MXFP8 hardware support.")
    elif kv_format is QSAKVCacheFormat.INT8_C8:
        if torch.npu.is_available() and not profile.supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION):
            raise ValueError("QSA INT8 C8 KV cache requires Ascend A2/A3 INT8 sparse attention hardware support.")
    if indexer_format is QSAIndexerFormat.FP8_E4M3:
        if torch.npu.is_available() and not profile.supports(HardwareCapability.INDEXER_QUANT_CACHE):
            raise ValueError("QSA FP8 E4M3 LightningIndexerV2 requires INDEXER_QUANT_CACHE capability.")
    elif indexer_format is QSAIndexerFormat.INT8_DYNAMIC:
        if torch.npu.is_available() and not (
            profile.supports(HardwareCapability.NATIVE_INT8_SPARSE)
            or profile.supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION)
        ):
            raise ValueError("QSA INT8 LightningIndexerV2 requires Ascend A2/A3 INT8 sparse indexer hardware support.")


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


def quantize_qsa_values(rows: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Static V reference with ModelSlim's signed INT8 saturation limits."""
    if rows.ndim != 3 or rows.shape[1:] != scale.shape or scale.dtype != torch.float32:
        raise ValueError("QSA V requires [tokens,heads,dim] and FP32 [heads,dim] scales")
    return (rows.float() / scale).round().clamp(-128, INT8_C8_QUANT_MAX).to(torch.int8)


def quantize_qsa_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token/head INT8 reference, also used for small queries."""
    if rows.ndim != 3 or rows.shape[-1] == 0 or not rows.is_floating_point():
        raise ValueError("QSA quantization requires floating [tokens, heads, dim] rows")
    values = rows.float()
    scales = (values.abs().amax(dim=-1) / INT8_C8_QUANT_MAX).clamp_min(INT8_C8_SCALE_MIN)
    codes = (values / scales.unsqueeze(-1)).round().clamp(-INT8_C8_QUANT_MAX, INT8_C8_QUANT_MAX).to(torch.int8)
    return codes, scales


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
    "QSAIndexerFormat",
    "QSAInt8C8Spec",
    "QSAKVCacheFormat",
    "QSAMXFP8Spec",
    "QSAStaticInt8VParameters",
    "is_qsa_kv_cache_layer_skipped",
    "layer_kv_format",
    "qsa_int8_c8_indexer_cache_views",
    "quantize_qsa_rows",
    "quantize_qsa_values",
    "resolve_qsa_indexer_format",
    "resolve_qsa_kv_cache_format",
    "uses_qsa_int8_c8_quantization",
    "uses_qsa_int8_c8_target_layers",
    "validate_qsa_format_hardware_support",
]
