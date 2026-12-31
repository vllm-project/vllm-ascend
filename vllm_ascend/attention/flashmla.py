# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 FlashMLA backend and operator wrappers for floating-point and FP8 decode.

Load the selected adapter after selecting the worker device. Importing this
module does not load cann_ops_transformer. Each adapter wraps its operator contract.
MLADeviceMetadataBuilder owns per-batch inputs, stable buffers, and per-build refreshes.
Callers own stream ordering and persistent KV writes. Tensor-content checks belong
in preflight tests: the decode hot path must not copy lengths or tables to the CPU.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import torch
from vllm.distributed.parallel_state import get_pcp_group

from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl, AscendMlaDCPMetadataBuilder
from vllm_ascend.attention.mla_v1 import (
    FLASHMLA_BAND_MASK_MODE,
    FLASHMLA_BLOCK_SIZE,
    FLASHMLA_CAUSAL_MASK_MODE,
    FLASHMLA_MAX_BATCH_SIZE,
    FLASHMLA_NON_CAUSAL_MASK_MODE,
    FLASHMLA_NUM_KV_HEADS,
    FLASHMLA_QK_DIM,
    FLASHMLA_V_DIM,
    AscendMLACommonBackend,
    AscendMLACommonImpl,
    AscendMLACommonMetadataBuilder,
    MLADecodeKernels,
    MLADecodeLayer,
    MLADeviceMetadataBuilder,
    is_k3_dspark_draft,
    mla_history_num_heads,
)
from vllm_ascend.attention.utils import (
    MLA_FLASH_SUPPORTED_Q_HEADS,
    flashmla_supports_band,
    get_flashmla_ops,
    get_quant_flashmla_ops,
    is_dcp_enabled,
    use_component_major_mla_pd_layout,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_sfa

FLASHMLA_MASK_SIZE = 2048
FLASHMLA_KV_LAYOUT = "PA_BBND"


def _check_mask_and_kv_layout(mask_mode: int, layout_kv: str, sliding_window: int | None = None) -> None:
    if sliding_window is not None:
        if mask_mode != FLASHMLA_BAND_MASK_MODE or not 1 <= sliding_window <= 2**31:
            raise ValueError("FlashMLA sliding_window requires BAND mask_mode=4 and an int32 left bound")
    elif mask_mode not in (FLASHMLA_NON_CAUSAL_MASK_MODE, FLASHMLA_CAUSAL_MASK_MODE):
        raise ValueError("FlashMLA mask_mode must be 0 or 3")
    if layout_kv != FLASHMLA_KV_LAYOUT:
        raise ValueError(f"FlashMLA layout_kv must be {FLASHMLA_KV_LAYOUT}")


@dataclass(frozen=True)
class FlashMLAConfig:
    num_heads: int
    softmax_scale: float
    mask_mode: int = FLASHMLA_CAUSAL_MASK_MODE
    layout_kv: str = FLASHMLA_KV_LAYOUT
    return_softmax_lse: bool = False
    sliding_window: int | None = None

    def __post_init__(self) -> None:
        if self.num_heads not in MLA_FLASH_SUPPORTED_Q_HEADS:
            heads = MLA_FLASH_SUPPORTED_Q_HEADS
            raise ValueError(f"FlashMLA requires Q heads in [{min(heads)}, {max(heads)}], got {self.num_heads}")
        _check_mask_and_kv_layout(self.mask_mode, self.layout_kv, self.sliding_window)

    def window_kwargs(self) -> dict[str, int]:
        # Omitting the attributes preserves the ABI of pre-BAND CANN wheels.
        if self.sliding_window is None:
            return {}
        return {"win_left": self.sliding_window - 1, "win_right": 0}


@dataclass(frozen=True)
class QuantFlashMLAConfig:
    # Immutable CANN ABI constraints, not module-level runtime state.
    FP8_QUANT_MODE: ClassVar[int] = 1
    NON_CAUSAL_MASK_MODE: ClassVar[int] = FLASHMLA_NON_CAUSAL_MASK_MODE
    CAUSAL_MASK_MODE: ClassVar[int] = FLASHMLA_CAUSAL_MASK_MODE
    NUM_KV_HEADS: ClassVar[int] = FLASHMLA_NUM_KV_HEADS
    METADATA_PLANES: ClassVar[int] = 2
    SUPPORTED_Q_HEADS: ClassVar[frozenset[int]] = frozenset((1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128))

    num_heads: int
    softmax_scale: float
    mask_mode: int = CAUSAL_MASK_MODE
    layout_kv: str = FLASHMLA_KV_LAYOUT
    return_softmax_lse: bool = False
    quant_mode: int = FP8_QUANT_MODE

    def __post_init__(self) -> None:
        if self.num_heads not in self.SUPPORTED_Q_HEADS:
            raise ValueError(f"QuantFlashMLA requires local Q heads in {self.SUPPORTED_Q_HEADS}, got {self.num_heads}")
        if self.quant_mode != self.FP8_QUANT_MODE:
            raise ValueError("The vLLM Ascend QuantFlashMLA adapter currently supports FP8 E4M3 quant_mode=1 only")
        _check_mask_and_kv_layout(self.mask_mode, self.layout_kv)


def _check_tensor(name: str, tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    if tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f"FlashMLA {name} requires shape={shape}, dtype={dtype}; got {tensor.shape}, {tensor.dtype}")


def _check_lengths(
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_q: torch.Tensor | None,
) -> int:
    if cache_seqlens.ndim != 1 or not 0 < cache_seqlens.numel() <= FLASHMLA_MAX_BATCH_SIZE:
        raise ValueError("FlashMLA cache_seqlens must be a nonempty vector with fewer than 65536 requests")
    batch_size = cache_seqlens.numel()
    _check_tensor("cache_seqlens", cache_seqlens, (batch_size,), torch.int32)
    _check_tensor("cu_seqlens_q", cu_seqlens_q, (batch_size + 1,), torch.int32)
    if cu_seqlens_q.device != cache_seqlens.device:
        raise ValueError("FlashMLA query and KV lengths must be on the same device")
    if seqused_q is not None:
        _check_tensor("seqused_q", seqused_q, (batch_size,), torch.int32)
        if seqused_q.device != cache_seqlens.device:
            raise ValueError("FlashMLA seqused_q must be on the same device as cache_seqlens")
    return batch_size


def _check_attention_inputs(
    config: FlashMLAConfig | QuantFlashMLAConfig,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    metadata: torch.Tensor,
    seqused_q: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
) -> None:
    batch_size = _check_lengths(cache_seqlens, cu_seqlens_q, seqused_q)
    if q.ndim != 3 or q.shape[0] == 0 or q.shape[1:] != (config.num_heads, FLASHMLA_QK_DIM):
        raise ValueError(f"FlashMLA q must be nonempty TND with configured heads and head dimension {FLASHMLA_QK_DIM}")
    cache_tail = (FLASHMLA_BLOCK_SIZE, FLASHMLA_NUM_KV_HEADS, FLASHMLA_QK_DIM)
    if k_cache.ndim != len(cache_tail) + 1 or k_cache.shape[1:] != cache_tail or k_cache.shape[0] == 0:
        raise ValueError(f"FlashMLA {config.layout_kv} cache must have shape (pages, {cache_tail})")
    if k_cache.dtype != q.dtype:
        raise ValueError("FlashMLA q and k_cache must have the same dtype")
    if block_table.ndim != 2 or block_table.shape[0] != batch_size or block_table.shape[1] == 0:
        raise ValueError("FlashMLA block_table must have shape (batch_size, positive_table_capacity)")
    if block_table.dtype != torch.int32:
        raise ValueError("FlashMLA block_table must be int32")
    if metadata.dtype != torch.int32 or metadata.numel() == 0:
        raise ValueError("FlashMLA metadata must be a nonempty int32 tensor from the metadata operator")
    if config.mask_mode == FLASHMLA_NON_CAUSAL_MASK_MODE and attn_mask is not None:
        raise ValueError("FlashMLA mask_mode=0 requires attn_mask=None")
    if config.mask_mode in (FLASHMLA_CAUSAL_MASK_MODE, FLASHMLA_BAND_MASK_MODE):
        if attn_mask is None:
            raise ValueError(f"FlashMLA mask_mode={config.mask_mode} requires the upper-triangular int8 mask")
        _check_tensor("attn_mask", attn_mask, (FLASHMLA_MASK_SIZE, FLASHMLA_MASK_SIZE), torch.int8)
    for tensor in (k_cache, block_table, cache_seqlens, metadata, attn_mask):
        if tensor is not None and tensor.device != q.device:
            raise ValueError("FlashMLA inputs must be on the same device")


@dataclass(frozen=True)
class FlashMLADecodeImpl:
    """Keep metadata and attention attributes identical, preserving input storage.

    The installed package remains responsible for its hardware/stride support
    and metadata capacity. Accepting a view here is not evidence that the NPU
    binary supports it. No exception from an operator call is silently retried
    with a contiguous cache or a different attention backend.
    """

    config: FlashMLAConfig
    attention_op: Callable
    metadata_op: Callable

    @classmethod
    def load(cls, config: FlashMLAConfig) -> "FlashMLADecodeImpl":
        available_ops = get_flashmla_ops()
        if available_ops is None:
            raise RuntimeError(
                "FlashMLA requires cann_ops_transformer.ops.flash_mla "
                "and flash_mla_metadata. Install a package matching the worker's "
                "CANN and torch_npu versions."
            )
        attention_op, metadata_op = available_ops
        return cls(config, attention_op, metadata_op)

    def build_metadata(
        self,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seqused_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate metadata for these device lengths, or query capacity on Meta.

        The package Meta implementation may query NPU core counts; select the
        worker device first. Do not replace -1 with CPU maximum-length bounds.
        """
        _check_lengths(cache_seqlens, cu_seqlens_q, seqused_q)
        return self.metadata_op(
            cache_seqlens,
            num_heads_q=self.config.num_heads,
            num_heads_kv=FLASHMLA_NUM_KV_HEADS,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            max_seqlen_q=-1,
            max_seqlen_kv=-1,
            head_dim_qk=FLASHMLA_QK_DIM,
            head_dim_v=FLASHMLA_V_DIM,
            mask_mode=self.config.mask_mode,
            layout_q="TND",
            **self.config.window_kwargs(),
        )

    def attention(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        *,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        metadata: torch.Tensor,
        seqused_q: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume caller-owned paged KV and return latent output in NTD order.

        Metadata must have been generated from these same lengths and this
        config. Regenerate it when lengths change, including graph replay.
        """
        _check_attention_inputs(
            self.config, q, k_cache, block_table, cache_seqlens, cu_seqlens_q, metadata, seqused_q, attn_mask
        )
        if q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("FlashMLA q must be BF16 or FP16")
        if metadata.ndim != 1:
            raise ValueError("FlashMLA metadata must be a vector")
        output, lse = self.attention_op(
            q,
            k_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            attn_mask=attn_mask,
            metadata=metadata,
            head_dim_v=FLASHMLA_V_DIM,
            softmax_scale=self.config.softmax_scale,
            mask_mode=self.config.mask_mode,
            max_seqlen_q=-1,
            max_seqlen_kv=-1,
            layout_q="TND",
            layout_kv=self.config.layout_kv,
            layout_out="NTD",
            return_softmax_lse=self.config.return_softmax_lse,
            **self.config.window_kwargs(),
        )
        if self.config.return_softmax_lse:
            # TND queries return NTD latent output and NT FP32 statistics.
            # DCP must not guess an installed package's LSE layout or precision.
            _check_tensor("output", output, (self.config.num_heads, q.shape[0], FLASHMLA_V_DIM), q.dtype)
            _check_tensor("softmax_lse", lse, (self.config.num_heads, q.shape[0]), torch.float32)
        return output, lse


@dataclass(frozen=True)
class QuantFlashMLADecodeImpl:
    """Wrap the FP8 MLA attention and device-side metadata operators."""

    config: QuantFlashMLAConfig
    attention_op: Callable
    metadata_op: Callable

    @classmethod
    def load(cls, config: QuantFlashMLAConfig) -> "QuantFlashMLADecodeImpl":
        available_ops = get_quant_flashmla_ops()
        if available_ops is None:
            raise RuntimeError(
                "QuantFlashMLA requires cann_ops_transformer.ops.quant_flash_mla "
                "and quant_flash_mla_metadata. Install an ops-transformer package "
                "matching the worker's CANN and torch_npu versions."
            )
        attention_op, metadata_op = available_ops
        return cls(config, attention_op, metadata_op)

    def build_metadata(
        self,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seqused_q: torch.Tensor | None = None,
        *,
        max_seqlen_q: int = -1,
        max_seqlen_kv: int = -1,
    ) -> torch.Tensor:
        """Build the AICPU/device tiling schedule for the current batch."""
        _check_lengths(cache_seqlens, cu_seqlens_q, seqused_q)
        return self.metadata_op(
            cache_seqlens,
            self.config.num_heads,
            self.config.NUM_KV_HEADS,
            self.config.quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            head_dim_qk=FLASHMLA_QK_DIM,
            head_dim_v=FLASHMLA_V_DIM,
            mask_mode=self.config.mask_mode,
            layout_q="TND",
        )

    def attention(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        *,
        q_descale: torch.Tensor,
        k_descale: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        metadata: torch.Tensor,
        seqused_q: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full-quant MLA over one shared 576-wide paged KV cache."""
        _check_attention_inputs(
            self.config, q, k_cache, block_table, cache_seqlens, cu_seqlens_q, metadata, seqused_q, attn_mask
        )
        if q.dtype != torch.float8_e4m3fn:
            raise ValueError("QuantFlashMLA FP8 mode requires q dtype float8_e4m3fn")
        if metadata.ndim != 2 or metadata.shape[0] != self.config.METADATA_PLANES:
            raise ValueError("QuantFlashMLA metadata must have shape (2, schedule_size)")
        _check_tensor("q_descale", q_descale, (q.shape[0], self.config.num_heads), torch.float32)
        _check_tensor("k_descale", k_descale, (1,), torch.float32)
        if q_descale.device != q.device or k_descale.device != q.device:
            raise ValueError("QuantFlashMLA descales must be on the same device as q")
        output, lse = self.attention_op(
            q,
            k_cache,
            q_descale,
            k_descale,
            block_table,
            cache_seqlens,
            self.config.quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            attn_mask=attn_mask,
            metadata=metadata,
            head_dim_v=FLASHMLA_V_DIM,
            softmax_scale=self.config.softmax_scale,
            mask_mode=self.config.mask_mode,
            max_seqlen_q=-1,
            max_seqlen_kv=-1,
            layout_q="TND",
            layout_kv=self.config.layout_kv,
            layout_out="NTD",
            return_softmax_lse=self.config.return_softmax_lse,
        )
        _check_tensor("output", output, (self.config.num_heads, q.shape[0], FLASHMLA_V_DIM), torch.bfloat16)
        if self.config.return_softmax_lse:
            _check_tensor("softmax_lse", lse, (self.config.num_heads, q.shape[0]), torch.float32)
        return output, lse


# HY V4 Flash and other direct callers use the existing public adapter API.
FlashMLAImpl = FlashMLADecodeImpl
QuantFlashMLAImpl = QuantFlashMLADecodeImpl


class AscendFlashMLABackend(AscendMLACommonBackend):
    @staticmethod
    def select_kernels(layer: MLADecodeLayer, *, dflash_draft_window: bool = False) -> MLADecodeKernels | None:
        config = layer.vllm_config
        heads = QuantFlashMLAConfig.SUPPORTED_Q_HEADS if layer.fa_quant_layer else MLA_FLASH_SUPPORTED_Q_HEADS
        hardware = get_current_hardware_profile()
        if (
            not hardware.supports(HardwareCapability.MLA_FLASH)
            or layer.num_heads not in heads
            or layer.kv_lora_rank != FLASHMLA_V_DIM
            or layer.qk_rope_head_dim != FLASHMLA_QK_DIM - FLASHMLA_V_DIM
            or layer.use_pcp
            or not use_component_major_mla_pd_layout(config)
        ):
            return None

        method = getattr(config.speculative_config, "method", None)
        if layer.sliding_window is not None:
            # BAND needs unsharded history and the floating-point operator ABI.
            if layer.use_dcp or layer.fa_quant_layer or layer.sliding_window <= 0:
                return None
            if not (dflash_draft_window or method == "dspark"):
                return None

        dcp_size = config.parallel_config.decode_context_parallel_size
        pcp_size = get_pcp_group().world_size if layer.use_dcp else 1
        if mla_history_num_heads(layer.num_heads, dcp_size, pcp_size) not in heads:
            return None

        if layer.fa_quant_layer:
            if (
                not is_k3_dspark_draft(config)
                or not hardware.supports(HardwareCapability.FP8_ATTENTION)
                or layer.dtype != torch.float8_e4m3fn
                or config.model_config.dtype != torch.bfloat16
            ):
                return None
            quant_ops = get_quant_flashmla_ops()
            return MLADecodeKernels(quant_ops, quantized=True) if quant_ops is not None else None

        if layer.dtype not in (torch.bfloat16, torch.float16):
            return None
        if config.speculative_config is None:
            if enable_sfa(config):
                return None
        elif method not in ("dspark", "dflash"):
            return None
        ops = get_flashmla_ops()
        if ops is None or (layer.sliding_window is not None and not flashmla_supports_band(ops)):
            return None
        # DSpark applies its window to the non-causal history adapter in the batch builder.
        window = layer.sliding_window if method == "dflash" else None
        return MLADecodeKernels(ops, window)

    @staticmethod
    def get_name() -> str:
        return "ASCEND_FLASHMLA"

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls():
        return AscendFlashMLADCPMetadataBuilder if is_dcp_enabled() else FlashMLAMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return AscendFlashMLADCPImpl if is_dcp_enabled() else AscendFlashMLAImpl


class FlashMLAMetadataBuilder(AscendMLACommonMetadataBuilder):
    def _make_decode_state(self, impl, device, max_num_seqs) -> MLADeviceMetadataBuilder:
        kernels = impl.decode_kernels
        adapter: FlashMLADecodeImpl | QuantFlashMLADecodeImpl
        if impl.use_quant_flashmla:
            quant_config = QuantFlashMLAConfig(impl.num_heads, impl.scale, return_softmax_lse=impl.use_dcp)
            adapter = QuantFlashMLADecodeImpl(quant_config, *kernels.ops)
        else:
            config = FlashMLAConfig(
                impl.num_heads,
                impl.scale,
                return_softmax_lse=impl.use_dcp,
                mask_mode=FLASHMLA_BAND_MASK_MODE if kernels.window is not None else FLASHMLA_CAUSAL_MASK_MODE,
                sliding_window=kernels.window,
            )
            adapter = FlashMLADecodeImpl(config, *kernels.ops)
        return MLADeviceMetadataBuilder(
            impl,
            device,
            max_num_seqs,
            attn_mask=self.attn_mask_builder.get_splitfuse_attn_mask(),
            adapter=adapter,
            max_query_len=self.decode_threshold,
        )


class AscendFlashMLAImpl(AscendMLACommonImpl):
    # The runner and KV writer use this flag for fused A5 pages.
    use_flashmla = True

    def _init_decode_backend(self, **kwargs) -> None:
        self.decode_kernels = kwargs["decode_kernels"]
        self.fa_quant_layer = self.use_quant_flashmla = self.decode_kernels.quantized
        self.dtype = torch.float8_e4m3fn if self.fa_quant_layer else self.vllm_config.model_config.dtype

    def _forward_external_flashmla(self, preprocessed, fused_cache, metadata):
        flash = metadata.external_flashmla
        assert flash is not None
        inputs = flash.draft_window or flash
        kwargs = {}
        if not isinstance(fused_cache, torch.Tensor):
            raise RuntimeError(
                "External FlashMLA requires the original fused BBND cache; component-major tuples are invalid"
            )
        packed_query = getattr(preprocessed, "packed_query", None)
        if packed_query is None:
            packed_query = flash.query
            packed_query[..., : self.kv_lora_rank].copy_(preprocessed.ql_nope)
            packed_query[..., self.kv_lora_rank :].copy_(preprocessed.q_pe)
        if self.use_quant_flashmla:
            q_descale = preprocessed.dequant_scale_q_nope
            if q_descale is None:
                raise RuntimeError("QuantFlashMLA requires the per-token-head query descale from MLA preprocessing")
            kwargs["q_descale"] = q_descale.view(packed_query.shape[0], self.num_heads)
            kwargs["k_descale"] = self.fak_descale_float.view(1)
        latent, _ = flash.adapter.attention(
            packed_query,
            fused_cache,
            attn_mask=flash.attn_mask,
            block_table=inputs.block_table,
            cache_seqlens=inputs.cache_lens,
            cu_seqlens_q=inputs.cu,
            seqused_q=inputs.used_q,
            metadata=flash.schedule,
            **kwargs,
        )
        return self._v_up_proj(latent)


# DCP owns rank-local lengths, history/current dispatch and LSE reduction.
class AscendFlashMLADCPMetadataBuilder(AscendMlaDCPMetadataBuilder, FlashMLAMetadataBuilder):
    """Build the common device schedule using DCP metadata."""


class AscendFlashMLADCPImpl(AscendMlaDCPImpl, AscendFlashMLAImpl):
    """Use the selected adapter for both DCP attention calls."""


AscendFlashMLAMetadataBuilder = FlashMLAMetadataBuilder
