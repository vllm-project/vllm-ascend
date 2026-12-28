# SPDX-License-Identifier: Apache-2.0
"""Unified KV-cache format descriptors and scale contracts for Qwen3.8 QSA.

Architecture Overview:
- Layer 1 (Common QSA Framework): ``qsa.py``, ``cache_config.py``,
  ``input_adapter.py``, ``lightning_indexer.py``, ``union_layout.py``, ``mtp.py``
  drive scheduling, P/D transfer, MTP mapping, and Union page planning without
  branching on chip model names.
- Layer 2 (KV Cache Format Backends): :class:`QSAKVCacheFormat` decouples data
  representation from hardware platform:
  * ``BF16`` (fallback / skipped draft layers)
  * ``MXFP4_C4`` (Ascend 950: packed E2M1 Q/K/V with E8M0 scales)
  * ``MXFP8_C8`` (Ascend A5: dynamic MXFP8 Q/K + calibrated per-channel E8M0 V,
    with separate ``qsa_k_scale`` / ``qsa_v_scale`` slab regions)
  * ``INT8_C8`` (Ascend A2 / A3: dynamic INT8 Q/K with FP32 scales
    packed per 128-token page + calibrated per-channel FP32 V scales)
- Layer 3 (Hardware Operator Dispatch): ``HardwareProfile`` capabilities select
  chip-specific GBSA / QLI / cache-store kernels and alignment rules.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from enum import Enum
from typing import Any, ClassVar, Final

import torch
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.kv_cache_interface import (
    AscendCacheComponents,
    CircularBufferSpec,
    create_cache_component_views,
    create_contiguous_cache_component_views,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.gbsa import GBSAQuantMode
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    INDEXER_HEAD_DIM,
    INDEXER_MXFP4_KEY_BYTES,
    INDEXER_MXFP4_SCALE_BYTES,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
    MXFP4_VALUES_PER_BYTE,
)

from .qsa_quantization import INDEXER_MXFP4_PACKET_BYTES, modelslim_layer_recipe

INT8_C8_SCALE_BYTES: Final = 4
INT8_C8_QUANT_MAX: Final = 127
INT8_C8_SCALE_MIN: Final = torch.finfo(torch.float32).eps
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
    def is_mx(self) -> bool:
        return self in (QSAKVCacheFormat.MXFP4_C4, QSAKVCacheFormat.MXFP8_C8)

    @property
    def gbsa_metadata(self) -> tuple[str, GBSAQuantMode]:
        """Metadata field and CANN mode shared by graph preparation and execution."""
        if self is QSAKVCacheFormat.MXFP4_C4:
            return "qsa_mxfp4_gbsa_metadata", GBSAQuantMode.FP4_E2M1_DYNAMIC_CX
        if self is QSAKVCacheFormat.MXFP8_C8:
            return "qsa_mxfp8_gbsa_metadata", GBSAQuantMode.MXFP8
        if self is QSAKVCacheFormat.BF16:
            return "qsa_gbsa_metadata", GBSAQuantMode.NO_QUANT
        if self is QSAKVCacheFormat.INT8_C8:
            return "qsa_c8_gbsa_metadata", GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC
        raise ValueError(f"Unsupported QSA KV format {self}")


class QSAIndexerFormat(str, Enum):
    """Logical QSA LightningIndexerV2 compressed-key cache format."""

    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    MXFP4 = "mxfp4"
    INT8_DYNAMIC = "int8_dynamic"

    @property
    def quant_mode(self) -> int:
        """CANN QuantLightningIndexerV2 mode, or zero for BF16 LightningIndexerV2."""
        if self is QSAIndexerFormat.MXFP4:
            return 5
        if self is QSAIndexerFormat.FP8_E4M3:
            return 1
        if self is QSAIndexerFormat.BF16:
            return 0
        if self is QSAIndexerFormat.INT8_DYNAMIC:
            return 2
        raise ValueError(f"Unsupported QSA indexer format {self}")


def _qsa_view_shape(
    runtime_blocks: int, num_kv_heads: int, tokens: int, width: int, layout: KVCacheLayout
) -> tuple[int, ...]:
    if layout is KVCacheLayout.LBHNC:
        return (runtime_blocks, num_kv_heads, tokens, width)
    if layout is KVCacheLayout.LBNHC:
        return (runtime_blocks, tokens, num_kv_heads, width)
    raise ValueError(f"QWEN4_EXP_QSA_ASCEND does not support KV cache layout {layout.name}.")


@dataclass(frozen=True, kw_only=True)
class QSAAttentionSpec(AttentionSpec):
    """Keep token addressing while exposing each GBSA subpage as K/V slots."""

    packed_manager_page: bool = False

    @property
    def num_heads(self) -> int:
        slots = super().num_heads
        return slots * (self.block_size // GBSA_PAGE_SIZE) if self.packed_manager_page else slots

    def get_num_kernel_states(self, kernel_block_size: int) -> int:
        if self.packed_manager_page:
            return GBSA_PAGE_SIZE
        return super().get_num_kernel_states(kernel_block_size)


@dataclass(frozen=True)
class QSAPageSpec:
    """GBSA stores a complete K/V pair in each 128-token kernel page."""

    spec: AttentionSpec

    @staticmethod
    def resolve_allocation_spec(spec: AttentionSpec, allocation_size: int) -> AttentionSpec:
        if allocation_size == GBSA_PAGE_SIZE:
            # Core already expands B, including the common-page DCP path.
            if isinstance(spec, QSAAttentionSpec) and spec.packed_manager_page:
                return replace(spec, packed_manager_page=False)
            return spec
        # Core has retained one B per manager block. Fold the subpage index
        # into H so N already matches GBSA, without compressing token slots.
        if allocation_size != spec.block_size or spec.block_size % GBSA_PAGE_SIZE:
            raise ValueError("QSA expects 128-token pages or whole manager blocks divisible by 128")
        if isinstance(spec, QSAAttentionSpec):
            return replace(spec, packed_manager_page=True)
        return QSAAttentionSpec(
            **{f.name: getattr(spec, f.name) for f in fields(AttentionSpec) if f.init},
            packed_manager_page=True,
        )

    def split(self, pages: torch.Tensor, block_size: int, layout: KVCacheLayout) -> tuple[torch.Tensor, ...]:
        spec = self.spec
        if spec.head_size != spec.head_size_v:
            raise ValueError("QSA page-major K/V slots require symmetric head sizes")
        if isinstance(spec, (QSAMXSpec, QSAInt8C8Spec)):
            return spec.split(pages, block_size, layout=layout)
        if block_size != GBSA_PAGE_SIZE or spec.block_size % block_size:
            raise ValueError("QSA manager blocks must split into 128-token kernel pages")
        blocks = pages.shape[0] * (spec.block_size // block_size)
        shape = _qsa_view_shape(blocks, spec.num_kv_heads, block_size, spec.head_size, layout)
        if spec.page_size_bytes != 2 * spec.block_size * spec.num_kv_heads * spec.head_size * spec.dtype.itemsize:
            raise ValueError("QSA manager pages must contain contiguous kernel K/V pairs")
        return create_cache_component_views(pages, (shape, shape), (spec.dtype, spec.dtype))


@dataclass(frozen=True)
class QSAIndexerSpec:
    """Raw key rings and compressed indexer packets always use token-major order."""

    spec: AttentionSpec

    def split(self, pages: torch.Tensor, kernel_block_size: int, *, contiguous: bool) -> tuple[torch.Tensor, ...]:
        spec = self.spec
        if isinstance(spec, CircularBufferSpec):
            # A request owns one full raw ring, independent of GBSA's pages.
            block_size = spec.block_size
        else:
            block_size = kernel_block_size
        if block_size <= 0 or spec.block_size % block_size or block_size % spec.tokens_per_state:
            raise ValueError("QSA indexer block size must divide the manager block and align to compression")
        runtime_blocks = pages.shape[0] * (spec.block_size // block_size)
        num_states = spec.get_num_kernel_states(block_size)
        shapes: tuple[tuple[int, ...], ...]
        dtypes: tuple[torch.dtype, ...]
        if not isinstance(spec, CircularBufferSpec) and spec.dtype == torch.uint8:
            if spec.num_kv_heads != 1:
                raise ValueError("Quantized QSA indexer requires a single key head")
            if spec.head_size == INDEXER_MXFP4_PACKET_BYTES:
                shapes = (
                    (runtime_blocks, num_states, 1, INDEXER_MXFP4_KEY_BYTES),
                    (
                        runtime_blocks,
                        num_states,
                        1,
                        INDEXER_MXFP4_SCALE_BYTES // MX_SCALE_PACK_SIZE,
                        MX_SCALE_PACK_SIZE,
                    ),
                )
                dtypes = (torch.uint8, torch.float8_e8m0fnu)
            elif spec.head_size == INDEXER_HEAD_DIM + torch.float32.itemsize:
                shapes = ((runtime_blocks, num_states, 1, INDEXER_HEAD_DIM), (runtime_blocks, num_states, 1, 1))
                dtypes = (torch.float8_e4m3fn, torch.float32)
            else:
                raise ValueError(f"Unsupported quantized QSA indexer packet width {spec.head_size}")
        else:
            # Indexer caches (raw_key_cache / compressed_key_cache) are single-head
            # and downstream indexer kernels always consume [B, N, H, D] views even
            # when main QSA negotiates HND (LBHNC / BLHNC).
            shapes = ((runtime_blocks, num_states, spec.num_kv_heads, spec.head_size),)
            dtypes = (spec.dtype,)
        if contiguous and len(shapes) > 1:
            return create_contiguous_cache_component_views(pages, shapes, dtypes, pages.nbytes)
        return create_cache_component_views(pages, shapes, dtypes)


@dataclass(frozen=True)
class QSAMXSpec(QSAAttentionSpec, AscendCacheComponents):
    """QSA payload with logical head dimensions and separate E8M0 scale pages."""

    # The layerwise allocator exposes one window and cannot address the separate scale banks.
    supports_layerwise_reuse = False
    values_per_byte: ClassVar[int] = 1

    def split(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        kernel_block_size: int | None = None,
        page_stride: int | None = None,
        *,
        contiguous: bool | None = None,
        min_blocks: int = 1,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
    ) -> tuple[torch.Tensor, ...]:
        block_size = GBSA_PAGE_SIZE if kernel_block_size is None else kernel_block_size
        if block_size != GBSA_PAGE_SIZE or self.block_size % block_size:
            raise ValueError("QSA manager blocks must split into 128-token kernel pages")
        num_blocks, pitch = self._resolve_raw_blocks(raw, page_stride, min_blocks)
        runtime_blocks = num_blocks * (self.block_size // block_size)
        kv_shape = _qsa_view_shape(
            runtime_blocks, self.num_kv_heads, block_size, self.head_size // self.values_per_byte, layout
        )
        shapes = (
            kv_shape,
            kv_shape,
            _qsa_view_shape(runtime_blocks, self.num_kv_heads, block_size, self.head_size // 32, layout),
            _qsa_view_shape(runtime_blocks, self.num_kv_heads, 2, self.head_size * 2, layout),
        )
        dtypes = (self.dtype, self.dtype, torch.uint8, torch.uint8)
        return self._slice_component_views(raw, shapes, dtypes, num_blocks, pitch, contiguous=contiguous)


def qsa_mx_slot_bytes(num_kv_heads: int, head_size: int, values_per_byte: int) -> int:
    """Return packed payload + E8M0 scale bytes per token for one K or V slot."""
    if head_size % MX_GROUP_SIZE:
        raise ValueError(f"QSA MX head size must be a multiple of {MX_GROUP_SIZE}, got {head_size}")
    return num_kv_heads * (head_size // values_per_byte + head_size // MX_GROUP_SIZE)


@dataclass(frozen=True)
class QSAMXFP8Spec(QSAMXSpec):
    """One E4M3 value per payload byte."""


@dataclass(frozen=True)
class QSAMXFP4Spec(QSAMXSpec):
    """Two packed E2M1 values per payload byte."""

    values_per_byte: ClassVar[int] = MXFP4_VALUES_PER_BYTE


@dataclass(frozen=True, kw_only=True)
class QSAInt8C8Spec(QSAAttentionSpec, AscendCacheComponents):
    """QSA INT8 payload keeping logical head dimensions while accounting for FP32 K scales (A2/A3)."""

    # INT8 C8 packs FP32 K scales alongside INT8 payloads and is not yet
    # supported by layerwise cache reuse.
    supports_layerwise_reuse = False

    def split(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        kernel_block_size: int | None = None,
        page_stride: int | None = None,
        *,
        contiguous: bool | None = None,
        min_blocks: int = 1,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
    ) -> tuple[torch.Tensor, ...]:
        block_size = GBSA_PAGE_SIZE if kernel_block_size is None else kernel_block_size
        if block_size != GBSA_PAGE_SIZE or self.block_size % block_size:
            raise ValueError("QSA manager blocks must split into 128-token kernel pages")
        num_blocks, pitch = self._resolve_raw_blocks(raw, page_stride, min_blocks)
        runtime_blocks = num_blocks * (self.block_size // block_size)
        kv_shape = _qsa_view_shape(runtime_blocks, self.num_kv_heads, block_size, self.head_size, layout)
        # Expose head-major FP32 K scales as a 4D HND view [pages, kv_heads, kernel_block_size, 1]
        # so Mooncake P2P KV transfer handles K scales natively with zero connector special cases.
        k_scale_shape = (runtime_blocks, self.num_kv_heads, block_size, 1)
        shapes = (kv_shape, kv_shape, k_scale_shape)
        dtypes = (torch.int8, torch.int8, torch.float32)
        return self._slice_component_views(raw, shapes, dtypes, num_blocks, pitch, contiguous=contiguous)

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
    dtype = getattr(layer, "kv_cache_dtype", fallback_dtype)
    if dtype == "mxfp4":
        return QSAKVCacheFormat.MXFP4_C4
    if dtype == "mxfp8":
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
    if effective_cache_dtype in ("mxfp4", "mxfp8"):
        description = getattr(quant_config, "quant_description", None) or {}
        recipe = modelslim_layer_recipe(description, prefix, "quant_type")
        if effective_cache_dtype == "mxfp4":
            if recipe != MXFP4_QSA_QUANT_TYPE:
                raise ValueError(f"{prefix}: --kv-cache-dtype mxfp4 requires a QSA MXFP4 per-channel V recipe")
            return QSAKVCacheFormat.MXFP4_C4
        if recipe == MXFP4_QSA_QUANT_TYPE:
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
    cache_config: Any = None,
) -> QSAIndexerFormat:
    """Resolve the compressed-key format for one QSA LightningIndexerV2."""
    if is_qsa_kv_cache_layer_skipped(cache_config, prefix):
        return QSAIndexerFormat.BF16
    if main_format.is_mx:
        description = getattr(quant_config, "quant_description", None) or {}
        recipe = modelslim_layer_recipe(description, prefix.removesuffix(".indexer"), "indexer.quant_type")
        if main_format is QSAKVCacheFormat.MXFP4_C4:
            if recipe != MXFP4_INDEXER_QUANT_TYPE:
                raise ValueError(
                    f"{prefix}: --kv-cache-dtype mxfp4 requires indexer recipe "
                    f"{MXFP4_INDEXER_QUANT_TYPE}, got {recipe!r}"
                )
            return QSAIndexerFormat.MXFP4
        if recipe == FP8_INDEXER_QUANT_TYPE:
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
    if kv_format is QSAKVCacheFormat.MXFP4_C4 or indexer_format is QSAIndexerFormat.MXFP4:
        if not profile.supports_weight_format(WeightFormat.MXFP4):
            raise ValueError("QSA MXFP4 requires Ascend 950 hardware support.")
    if kv_format is QSAKVCacheFormat.MXFP8_C8:
        # Note: CPU unit tests run under mocked profiles; enforce strict MXFP8
        # capability checks when executing on a real NPU device.
        if torch.npu.is_available() and not profile.supports_weight_format(WeightFormat.MXFP8):
            raise ValueError("QSA MXFP8 C8 KV cache requires Ascend A5 MXFP8 hardware support.")
    elif kv_format is QSAKVCacheFormat.INT8_C8:
        if torch.npu.is_available() and not profile.supports(HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION):
            raise ValueError("QSA INT8 C8 KV cache requires Ascend A2/A3 INT8 sparse attention hardware support.")
    if indexer_format in (QSAIndexerFormat.FP8_E4M3, QSAIndexerFormat.MXFP4):
        if torch.npu.is_available() and not profile.supports(HardwareCapability.INDEXER_QUANT_CACHE):
            raise ValueError("Quantized QSA LightningIndexerV2 requires INDEXER_QUANT_CACHE capability.")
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
    "QSAMXFP4Spec",
    "QSAMXFP8Spec",
    "QSAMXSpec",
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
