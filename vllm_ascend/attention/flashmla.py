# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External floating-point and FP8 FlashMLA adapters and metadata builder.

Load the selected adapter after selecting the worker device. Importing this
module does not load cann_ops_transformer. Each adapter wraps its operator contract.
FlashMLAMetadataBuilder owns per-batch inputs, stable buffers, and per-build refreshes.
Callers own stream ordering and persistent KV writes. Tensor-content checks belong
in preflight tests: the decode hot path must not copy lengths or tables to the CPU.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import ceil
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from vllm_ascend.attention.utils import (
    MLA_FLASH_SUPPORTED_Q_HEADS,
    apply_prefill_as_decode_mask,
    get_flashmla_ops,
    get_quant_flashmla_ops,
)
from vllm_ascend.ops.rotary_embedding import gather_mla_rope, get_cos_and_sin_mla

from .a3_mla_sink import A3MLAAdapter

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.utils import AttentionGroup

FLASHMLA_QK_DIM = 576
FLASHMLA_V_DIM = 512
FLASHMLA_BLOCK_SIZE = 128
FLASHMLA_NUM_KV_HEADS = 1
FLASHMLA_MASK_SIZE = 2048
FLASHMLA_NON_CAUSAL_MASK_MODE = 0
FLASHMLA_CAUSAL_MASK_MODE = 3
FLASHMLA_BAND_MASK_MODE = 4
FLASHMLA_KV_LAYOUT = "PA_BBND"
FLASHMLA_MAX_BATCH_SIZE = 65535


def target_attn_groups_without_draft_flashmla(
    attn_groups: list[list["AttentionGroup"]], draft_layer_names: set[str]
) -> list[list["AttentionGroup"]]:
    """Keep cache-group indices while leaving draft metadata to its own runner.

    Only dedicated A3 MLA draft groups are removed. Other backends and
    mixed target/draft groups retain their existing metadata preparation.
    """
    target_groups = attn_groups
    for index, groups in enumerate(attn_groups):
        kept = [
            group
            for group in groups
            if not (
                group.layer_names
                and all(name in draft_layer_names for name in group.layer_names)
                and group.metadata_builders
                and getattr(group.get_metadata_builder(0), "use_a3_mla_sink", False)
            )
        ]
        if len(kept) != len(groups):
            if target_groups is attn_groups:
                target_groups = attn_groups.copy()
            target_groups[index] = kept
    return target_groups


def prepare_flashmla_batch_req_state(
    batch_state: "BatchReqState", uniform_token_count: int | None
) -> tuple["BatchReqState", int | None]:
    """Order real decode before FIA prefill before inputs and graph dispatch.

    Reorder the release request-state fields together so positions, KV slots
    and sampling indices inherit the same order. Cached one-token prompt tails
    use the PCP decode classification, while fresh one-token prompts remain
    FIA prefills.
    """
    effective_is_prefilling = apply_prefill_as_decode_mask(
        batch_state.is_prefilling_np, getattr(batch_state, "prefill_runs_as_decode_np", None)
    )
    order = np.argsort(effective_is_prefilling, kind="stable")
    reordered_fields: dict[str, Any] = dict(
        req_ids=[batch_state.req_ids[index] for index in order],
        num_scheduled_tokens=batch_state.num_scheduled_tokens[order],
        idx_mapping_np=batch_state.idx_mapping_np[order],
        prefill_len_np=batch_state.prefill_len_np[order],
        num_computed_prefill_tokens_np=batch_state.num_computed_prefill_tokens_np[order],
        is_prefilling_np=batch_state.is_prefilling_np[order],
    )
    # Main carries additional per-request arrays; release lanes may omit them.
    for field in ("num_draft_tokens_np", "prefill_runs_as_decode_np", "max_seq_len_np"):
        if field in batch_state._fields:
            values = getattr(batch_state, field)
            reordered_fields[field] = values[order] if values is not None else None
    batch_state = batch_state._replace(**reordered_fields)
    if effective_is_prefilling.any():
        if "decode_graph_eligible" in batch_state._fields:
            batch_state = batch_state._replace(decode_graph_eligible=False)
        uniform_token_count = None
    elif "decode_graph_eligible" in batch_state._fields and not batch_state.decode_graph_eligible:
        # Retain upstream's restrictive graph gate after PD reclassification.
        uniform_token_count = None
    return batch_state, uniform_token_count


def split_flashmla_requests(common) -> tuple[int, int, int, int]:
    """Split real generation stages after the runner's stable phase ordering.

    Read only CPU scheduler metadata. Query length alone must never opt a
    fresh prompt into FlashMLA; PCP supplies an explicit override for cached
    one-token prompt tails.
    """
    flags = common.is_prefilling
    offsets = common.query_start_loc_cpu[: common.num_reqs + 1]
    if flags is None or flags.device.type != "cpu" or offsets.device.type != "cpu":
        raise RuntimeError("FlashMLA requires CPU is_prefilling and query boundaries from the runner")
    boundaries = offsets.clamp_max(common.num_actual_tokens).tolist()
    stages = flags[: common.num_reqs].tolist()
    if len(stages) < common.num_reqs:
        if any(boundaries[i + 1] != boundaries[i] for i in range(len(stages), common.num_reqs)):
            raise RuntimeError("FlashMLA is_prefilling does not cover the active request batch")
        stages.extend([False] * (common.num_reqs - len(stages)))
    # FIA may append a dummy request to own graph padding. Exclude trailing
    # empty rows so they cannot change our captured buffer capacity or route.
    request_count = common.num_reqs
    while request_count and boundaries[request_count] == boundaries[request_count - 1]:
        request_count -= 1
    first_prefill = request_count
    for index, is_prefill in enumerate(stages[:request_count]):
        if boundaries[index + 1] == boundaries[index]:
            continue
        if is_prefill:
            first_prefill = min(first_prefill, index)
        elif first_prefill != request_count:
            raise RuntimeError("FlashMLA requires real decode requests before prefill requests; check runner ordering")
    decode_tokens = boundaries[first_prefill]
    return first_prefill, request_count - first_prefill, decode_tokens, common.num_actual_tokens - decode_tokens


def _check_mask_and_kv_layout(mask_mode: int, layout_kv: str, sliding_window: int | None = None) -> None:
    if sliding_window is not None:
        if mask_mode != FLASHMLA_BAND_MASK_MODE or not 1 <= sliding_window <= 2**31:
            raise ValueError("FlashMLA sliding_window requires BAND mask_mode=4 and an int32 left bound")
    elif mask_mode not in (FLASHMLA_NON_CAUSAL_MASK_MODE, FLASHMLA_CAUSAL_MASK_MODE):
        raise ValueError("FlashMLA mask_mode must be 0 or 3")
    if layout_kv != FLASHMLA_KV_LAYOUT:
        raise ValueError(f"FlashMLA layout_kv must be {FLASHMLA_KV_LAYOUT}")


def _check_int8_attention_inputs(
    config: "QuantFlashMLAConfig",
    q: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache: torch.Tensor,
    k_rope: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    metadata: torch.Tensor,
    seqused_q: torch.Tensor | None,
) -> None:
    """Validate the arch22 INT8 ABI: INT8 NoPE plane plus BF16 RoPE plane."""
    batch_size = _check_lengths(cache_seqlens, cu_seqlens_q, seqused_q)
    tokens = q.shape[0]
    _check_tensor("q", q, (tokens, config.num_heads, config.INT8_HEAD_DIM_QK), torch.int8)
    _check_tensor("q_rope", q_rope, (tokens, config.num_heads, config.ROPE_DIM), torch.bfloat16)
    # PA_NZ stores the NoPE plane as (pages, 1, D//32, block_size, 32).
    nope_tail = (config.NUM_KV_HEADS, config.INT8_HEAD_DIM_QK // 32, FLASHMLA_BLOCK_SIZE, 32)
    if k_cache.ndim != len(nope_tail) + 1 or tuple(k_cache.shape[1:]) != nope_tail or k_cache.shape[0] == 0:
        raise ValueError(f"QuantFlashMLA INT8 k_cache must have shape (pages, {nope_tail})")
    if k_cache.dtype != torch.int8:
        raise ValueError("QuantFlashMLA INT8 requires an int8 k_cache")
    if not k_cache.is_contiguous() or not k_rope.is_contiguous():
        # arch22 derives block addresses from the plane shape and ignores
        # view strides, so a strided plane would read the wrong cache blocks.
        raise ValueError("QuantFlashMLA INT8 requires contiguous PA_NZ planes")
    # The RoPE plane keeps its own 16-wide NZ fragment: (pages, 1, 4, block_size, 16).
    rope_tail = (config.NUM_KV_HEADS, config.ROPE_DIM // 16, FLASHMLA_BLOCK_SIZE, 16)
    if k_rope.ndim != len(rope_tail) + 1 or tuple(k_rope.shape[1:]) != rope_tail:
        raise ValueError(f"QuantFlashMLA INT8 k_rope must have shape (pages, {rope_tail})")
    if k_rope.dtype != torch.bfloat16:
        raise ValueError("QuantFlashMLA INT8 requires a bfloat16 k_rope")
    if k_rope.shape[0] != k_cache.shape[0]:
        raise ValueError("QuantFlashMLA INT8 k_rope and k_cache must cover the same pages")
    if block_table.ndim != 2 or block_table.shape[0] != batch_size or block_table.shape[1] == 0:
        raise ValueError("QuantFlashMLA block_table must have shape (batch_size, positive_table_capacity)")
    if block_table.dtype != torch.int32:
        raise ValueError("QuantFlashMLA block_table must be int32")
    if metadata.dtype != torch.int32 or metadata.numel() == 0:
        raise ValueError("QuantFlashMLA metadata must be a nonempty int32 tensor from the metadata operator")
    if metadata.ndim != 2 or metadata.shape[0] != config.METADATA_PLANES:
        raise ValueError("QuantFlashMLA metadata must have shape (2, schedule_size)")
    for tensor in (q_rope, k_cache, k_rope, block_table, cache_seqlens, metadata):
        if tensor.device != q.device:
            raise ValueError("QuantFlashMLA inputs must be on the same device")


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
    INT8_QUANT_MODE: ClassVar[int] = 2
    NON_CAUSAL_MASK_MODE: ClassVar[int] = FLASHMLA_NON_CAUSAL_MASK_MODE
    CAUSAL_MASK_MODE: ClassVar[int] = FLASHMLA_CAUSAL_MASK_MODE
    NUM_KV_HEADS: ClassVar[int] = FLASHMLA_NUM_KV_HEADS
    METADATA_PLANES: ClassVar[int] = 2
    # arch22 INT8 splits RoPE out of the query and the cache, so the latent
    # plane is 512 wide instead of the fused 576-wide FP8 plane.
    FP8_HEAD_DIM_QK: ClassVar[int] = FLASHMLA_QK_DIM
    INT8_HEAD_DIM_QK: ClassVar[int] = FLASHMLA_V_DIM
    ROPE_DIM: ClassVar[int] = FLASHMLA_QK_DIM - FLASHMLA_V_DIM
    INT8_KV_LAYOUT: ClassVar[str] = "PA_NZ"
    SUPPORTED_Q_HEADS: ClassVar[frozenset[int]] = frozenset((1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128))
    # The arch22 kernel exposes a narrower head set than the FP8 one. Models
    # whose local head count is not a power of two (e.g. Kimi-K3 at 96) are
    # zero-padded to the next entry, mirroring the FIA path.
    INT8_SUPPORTED_Q_HEADS: ClassVar[frozenset[int]] = frozenset((1, 2, 4, 8, 16, 32, 64, 128))

    num_heads: int
    softmax_scale: float
    mask_mode: int = CAUSAL_MASK_MODE
    layout_kv: str = FLASHMLA_KV_LAYOUT
    return_softmax_lse: bool = False
    quant_mode: int = FP8_QUANT_MODE

    @property
    def is_int8(self) -> bool:
        return self.quant_mode == self.INT8_QUANT_MODE

    @property
    def head_dim_qk(self) -> int:
        return self.INT8_HEAD_DIM_QK if self.is_int8 else self.FP8_HEAD_DIM_QK

    @property
    def supported_q_heads(self) -> frozenset[int]:
        return self.INT8_SUPPORTED_Q_HEADS if self.is_int8 else self.SUPPORTED_Q_HEADS

    def __post_init__(self) -> None:
        if self.num_heads not in self.supported_q_heads:
            raise ValueError(f"QuantFlashMLA requires local Q heads in {self.supported_q_heads}, got {self.num_heads}")
        if self.is_int8:
            if self.layout_kv != self.INT8_KV_LAYOUT:
                raise ValueError(f"QuantFlashMLA INT8 requires layout_kv={self.INT8_KV_LAYOUT}, got {self.layout_kv}")
            if self.return_softmax_lse:
                raise ValueError("QuantFlashMLA INT8 does not return softmax_lse")
            if self.mask_mode not in (self.NON_CAUSAL_MASK_MODE, self.CAUSAL_MASK_MODE):
                raise ValueError("QuantFlashMLA INT8 mask_mode must be 0 or 3")
            return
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
class FlashMLAImpl:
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
    def load(cls, config: FlashMLAConfig) -> "FlashMLAImpl":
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
class QuantFlashMLAImpl:
    """Wrap the FP8 MLA attention and device-side metadata operators."""

    config: QuantFlashMLAConfig
    attention_op: Callable
    metadata_op: Callable

    @classmethod
    def load(cls, config: QuantFlashMLAConfig) -> "QuantFlashMLAImpl":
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
            head_dim_qk=self.config.head_dim_qk,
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
        q_rope: torch.Tensor | None = None,
        k_rope: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full-quant MLA over one shared paged KV cache."""
        if self.config.is_int8:
            return self._attention_int8(
                q,
                q_rope,
                k_cache,
                k_rope,
                q_descale=q_descale,
                k_descale=k_descale,
                block_table=block_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                metadata=metadata,
                seqused_q=seqused_q,
                attn_mask=attn_mask,
            )
        if q_rope is not None or k_rope is not None:
            raise ValueError("QuantFlashMLA q_rope/k_rope are only supported in INT8 mode")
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

    def _attention_int8(
        self,
        q: torch.Tensor,
        q_rope: torch.Tensor | None,
        k_cache: torch.Tensor,
        k_rope: torch.Tensor | None,
        *,
        q_descale: torch.Tensor,
        k_descale: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        metadata: torch.Tensor,
        seqused_q: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the arch22 INT8 kernel: INT8 NoPE plane plus BF16 RoPE plane."""
        config = self.config
        if q_rope is None or k_rope is None:
            raise ValueError("QuantFlashMLA INT8 requires q_rope and k_rope")
        _check_int8_attention_inputs(
            config, q, q_rope, k_cache, k_rope, block_table, cache_seqlens, cu_seqlens_q, metadata, seqused_q
        )
        if config.mask_mode == config.CAUSAL_MASK_MODE and attn_mask is None:
            raise ValueError("QuantFlashMLA INT8 mask_mode=3 requires the upper-triangular int8 mask")
        if config.mask_mode == config.NON_CAUSAL_MASK_MODE and attn_mask is not None:
            raise ValueError("QuantFlashMLA INT8 mask_mode=0 requires attn_mask=None")
        if attn_mask is not None:
            _check_tensor("attn_mask", attn_mask, (FLASHMLA_MASK_SIZE, FLASHMLA_MASK_SIZE), torch.int8)
            if attn_mask.device != q.device:
                raise ValueError("QuantFlashMLA inputs must be on the same device")
        _check_tensor("q_descale", q_descale, (q.shape[0], config.num_heads), torch.float32)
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
            config.quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            attn_mask=attn_mask,
            metadata=metadata,
            q_rope=q_rope,
            k_rope=k_rope,
            head_dim_v=FLASHMLA_V_DIM,
            softmax_scale=config.softmax_scale,
            mask_mode=config.mask_mode,
            max_seqlen_q=-1,
            max_seqlen_kv=-1,
            layout_q="TND",
            layout_kv=config.INT8_KV_LAYOUT,
            # arch22 rejects NTD; its int8 kernel only writes TND or BSH.
            layout_out="TND",
            return_softmax_lse=False,
        )
        _check_tensor("output", output, (q.shape[0], config.num_heads, FLASHMLA_V_DIM), torch.bfloat16)
        return output, lse


@dataclass
class FlashMLACurrent:
    """Replicated current chunk, independent of persistent KV and prefix pages."""

    adapter: Any
    query: torch.Tensor | None
    schedule: torch.Tensor | None
    cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    block_table: torch.Tensor
    slots: torch.Tensor
    attn_mask: torch.Tensor | None
    output_mask: torch.Tensor | None = None

    @classmethod
    def allocate_split(cls, adapter, tokens, rows, columns, device):
        adapter = adapter.for_capacity(columns, tokens)
        return cls(
            adapter=adapter,
            query=None,
            schedule=None,
            cache=adapter.allocate_cache(columns + rows, device=device),
            block_table=torch.zeros((rows, columns), dtype=torch.int32, device=device),
            slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            attn_mask=None,
            output_mask=torch.empty(tokens, dtype=torch.bool, device=device),
        )


@dataclass
class FlashMLADraftWindow:
    cu: torch.Tensor
    used_q: torch.Tensor
    cache_lens: torch.Tensor
    block_table: torch.Tensor

    def refresh(self, flash: "FlashMLADecode", window_size: int) -> None:
        token_live = flash.token_live
        assert token_live is not None
        # Treat each query as a separate one-token sequence. The right-aligned
        # band then ends at the same last KV token for every draft query.
        reqs = torch.searchsorted(flash.cu[1:], self.cu[:-1], right=True).clamp_max(flash.used_q.numel() - 1)
        lengths = flash.cache_lens.index_select(0, reqs)
        first_pages = (lengths - window_size).clamp_min(0) // FLASHMLA_BLOCK_SIZE
        columns = first_pages[:, None] + torch.arange(self.block_table.shape[1], device=self.cu.device)
        columns = columns.clamp_max(flash.block_table.shape[1] - 1)
        self.used_q.copy_(token_live)
        self.cache_lens.copy_(lengths - first_pages * FLASHMLA_BLOCK_SIZE)
        self.cache_lens.masked_fill_(~token_live, 0)
        self.block_table.copy_(flash.block_table[reqs[:, None], columns])


@dataclass
class FlashMLADecode:
    adapter: FlashMLAImpl | QuantFlashMLAImpl | A3MLAAdapter
    query: torch.Tensor | None
    schedule: torch.Tensor | None
    cu: torch.Tensor
    used_q: torch.Tensor
    cache_lens: torch.Tensor
    block_table: torch.Tensor
    slots: torch.Tensor
    positions: torch.Tensor
    token_live: torch.Tensor | None
    live_boundaries: torch.Tensor | None
    attn_mask: torch.Tensor | None
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    current: FlashMLACurrent | None = None
    draft_window: FlashMLADraftWindow | None = None
    output_mask: torch.Tensor | None = None


class FlashMLAMetadataBuilder:
    def __init__(
        self,
        impl,
        device: torch.device,
        max_num_reqs: int,
        attn_mask: torch.Tensor | None,
        adapter: Any | None = None,
        *,
        max_query_len: int | None = None,
    ):
        self.dcp_size = getattr(impl, "dcp_size", 1)
        self.dcp_rank = getattr(impl, "dcp_rank", 0)
        # Materialize once: an integer rank would trigger a blocking H2D copy
        # inside get_dcp_local_seq_lens on every metadata refresh.
        self.dcp_rank_tensor = (
            torch.tensor(self.dcp_rank, dtype=torch.int32, device=device) if self.dcp_size > 1 else None
        )
        # Keep the DCP execution structure fixed across capture and replay.
        # Ordinary decode reads current KV from its owning rank's cache;
        # speculative causal queries need the replicated current chunk.
        self.use_spec_decode = impl.vllm_config.speculative_config is not None
        spec_config = impl.vllm_config.speculative_config
        is_dspark = spec_config is not None and getattr(spec_config, "method", None) == "dspark"
        sliding_window = getattr(impl, "sliding_window", None) if is_dspark else None
        if sliding_window is not None and self.dcp_size > 1:
            # Refuse rather than drop the window, which is what reading it only
            # at dcp_size == 1 used to do: the draft then attends over the whole
            # cache instead of the band it was trained on, which costs
            # acceptance without raising anything.
            #
            # FlashMLADraftWindow.refresh takes the band as a contiguous run of
            # block-table columns from (length - window) // block_size. Under
            # DCP the table and the lengths are the rank's own, and the sequence
            # is interleaved across ranks by cp_kv_cache_interleave_size, so a
            # band that is contiguous in global positions is not a contiguous
            # run of local columns. Masking it would need a different layout.
            raise NotImplementedError(
                "A windowed DSpark draft does not support decode context parallelism "
                f"(effective draft DCP is {self.dcp_size}): the sliding window cannot "
                "be masked across interleaved DCP shards. Run the draft with "
                "decode_context_parallel_size=1, or use an unwindowed draft."
            )
        self.window_size = sliding_window
        self.cp_interleave = impl.vllm_config.parallel_config.cp_kv_cache_interleave_size if self.dcp_size > 1 else 1
        if adapter is None:
            adapter = getattr(impl, "a3_mla_adapter", None)
            # Model wrappers may finalize the scale after the A3 adapter is created.
            # Bind it before deriving the current and history adapters.
            if adapter is not None and adapter.config.softmax_scale != impl.scale:
                adapter = replace(adapter, config=replace(adapter.config, softmax_scale=impl.scale))
        if adapter is None:
            window = getattr(impl, "sliding_window", None) if not is_dspark and self.use_spec_decode else None
            adapter = FlashMLAImpl.load(
                FlashMLAConfig(
                    impl.num_heads,
                    impl.scale,
                    mask_mode=FLASHMLA_BAND_MASK_MODE if window is not None else FLASHMLA_CAUSAL_MASK_MODE,
                    return_softmax_lse=self.dcp_size > 1,
                    sliding_window=window,
                )
            )
        self._query_position_limit: tuple[torch.Tensor, int] | None = None
        self.current_adapter = adapter
        self.adapters = {True: adapter}
        self._split_window_queries = (
            isinstance(adapter, A3MLAAdapter) and adapter.config.mask_mode == FLASHMLA_BAND_MASK_MODE
        )
        if adapter.config.mask_mode == FLASHMLA_BAND_MASK_MODE:
            if self.dcp_size > 1:
                raise ValueError("FlashMLA BAND requires the full unsharded KV sequence")
        else:
            # Match DCPImplMixin: PCP ranks replicate the same DSpark Q heads.
            pcp_size = impl.pcp_group.world_size if self.dcp_size > 1 else 1
            query_gather_size = max(1, self.dcp_size // pcp_size)
            history_config = replace(
                adapter.config,
                num_heads=adapter.config.num_heads * query_gather_size,
                mask_mode=FLASHMLA_NON_CAUSAL_MASK_MODE,
            )
            history_adapter = replace(adapter, config=history_config)
            self.adapters[False] = history_adapter
            if self.dcp_size > 1:
                self.adapters[True] = history_adapter
            if self.window_size is not None:
                self.adapters[False] = replace(
                    history_adapter,
                    config=replace(history_config, mask_mode=FLASHMLA_BAND_MASK_MODE, sliding_window=self.window_size),
                )
        self.device = device
        self.dtype = impl.dtype
        self.rope_dtype = getattr(getattr(impl.vllm_config, "model_config", None), "dtype", impl.dtype)
        self.use_rope = impl.use_mla_rope
        self.rope_metadata_source = getattr(impl, "rope_metadata_source", None)
        self.max_num_reqs = max_num_reqs
        self.quant_max_cache_len = impl.vllm_config.model_config.max_model_len if impl.use_quant_flashmla else None
        # Use the parent's stable decode/speculative capacity for every graph
        # shape and replay. Batch/padding storage capacity is not a query length.
        self.quant_max_query_len = max_query_len if self.quant_max_cache_len is not None else None
        if self.quant_max_cache_len is not None and (
            not isinstance(max_query_len, int) or isinstance(max_query_len, bool) or max_query_len < 1
        ):
            raise ValueError("QuantFlashMLA requires a positive per-request decode query capacity")
        self.buffers: dict[tuple, FlashMLADecode] = {}
        self.attn_mask = attn_mask

    @contextmanager
    def limit_query_positions(self, first_positions: torch.Tensor, max_model_len: int) -> Iterator[None]:
        """Limit this build to query positions strictly below the model length."""
        previous = self._query_position_limit
        self._query_position_limit = (first_positions, max_model_len)
        try:
            yield
        finally:
            self._query_position_limit = previous

    def _metadata_bounds(self, *, current: bool = False) -> dict[str, int]:
        max_cache_len = self.quant_max_cache_len
        if max_cache_len is None:
            return {}
        max_query_len = self.quant_max_query_len
        assert max_query_len is not None
        # With inferred maxima an entirely empty DCP shard produces a zero
        # tiling extent in QuantFlashMlaMetadata. These are capacity bounds;
        # cache_lens/used_q still carry the actual lengths, including zero.
        return {
            "max_seqlen_q": max_query_len,
            "max_seqlen_kv": max_query_len if current else max_cache_len,
        }

    def _allocate_schedule(self, adapter, tokens, columns, lengths, cu, used):
        if isinstance(adapter, A3MLAAdapter):
            return adapter.for_capacity(columns, tokens), None
        schedule_meta = adapter.build_metadata(
            torch.empty_like(lengths, device="meta"),
            torch.empty_like(cu, device="meta"),
            torch.empty_like(used, device="meta"),
            **self._metadata_bounds(),
        )
        return adapter, torch.empty_like(schedule_meta, device=self.device)

    def _refresh_schedule(self, batch, lengths, cu, used):
        schedule = batch.adapter.build_metadata(lengths, cu, used, **self._metadata_bounds())
        if batch.schedule is None:
            # The first real A3 schedule provides the buffer retained by graph capture.
            batch.schedule = schedule
        else:
            batch.schedule.copy_(schedule)

    def _allocate(self, tokens: int, rows: int, columns: int, causal: bool) -> FlashMLADecode:
        ints = {"dtype": torch.int32, "device": self.device}
        cu = torch.zeros(rows + 1, **ints)
        used = torch.zeros(rows, **ints)
        lengths = torch.zeros(rows, **ints)
        if causal not in self.adapters:
            raise ValueError("FlashMLA sliding-window drafts require causal attention")
        draft_window = None
        if not causal and self.window_size is not None:
            # Include one partial page at the beginning of the window.
            pages = (self.window_size + 2 * FLASHMLA_BLOCK_SIZE - 2) // FLASHMLA_BLOCK_SIZE
            draft_window = FlashMLADraftWindow(
                cu=torch.arange(tokens + 1, **ints),
                used_q=torch.zeros(tokens, **ints),
                cache_lens=torch.zeros(tokens, **ints),
                block_table=torch.zeros((tokens, min(pages, columns)), **ints),
            )
        schedule_inputs = (lengths, cu, used)
        if draft_window is not None:
            schedule_inputs = (draft_window.cache_lens, draft_window.cu, draft_window.used_q)
        adapter, schedule = self._allocate_schedule(self.adapters[causal], tokens, columns, *schedule_inputs)
        rope_shape = (tokens, 1, 1, FLASHMLA_QK_DIM - FLASHMLA_V_DIM)
        split_current = self.dcp_size > 1 and causal and self.use_spec_decode
        a3 = isinstance(adapter, A3MLAAdapter)
        use_boundaries = not (a3 and split_current)
        flash = FlashMLADecode(
            adapter=adapter,
            query=None
            if a3 or getattr(adapter.config, "is_int8", False)
            else torch.empty(
                (tokens, adapter.config.num_heads, FLASHMLA_QK_DIM), dtype=self.dtype, device=self.device
            ),
            schedule=schedule,
            cu=cu,
            used_q=used,
            cache_lens=lengths,
            block_table=torch.zeros((rows, columns), **ints),
            slots=torch.full((tokens,), -1, dtype=torch.int64, device=self.device),
            positions=torch.zeros(tokens, dtype=torch.int64, device=self.device),
            token_live=torch.zeros(tokens, dtype=torch.bool, device=self.device) if use_boundaries else None,
            live_boundaries=torch.zeros(tokens + 1, **ints) if use_boundaries else None,
            attn_mask=self.attn_mask if adapter.config.mask_mode != FLASHMLA_NON_CAUSAL_MASK_MODE else None,
            cos=torch.empty(rope_shape, dtype=self.rope_dtype, device=self.device) if self.use_rope else None,
            sin=torch.empty(rope_shape, dtype=self.rope_dtype, device=self.device) if self.use_rope else None,
            draft_window=draft_window,
            output_mask=torch.empty(tokens, dtype=torch.bool, device=self.device) if a3 else None,
        )
        if self.dcp_size > 1 and causal and self.use_spec_decode:
            # As in split DCP attention, each rank retains every current row.
            # Only persistent history writes use the runner's rank-owned slots.
            block_columns = (tokens + FLASHMLA_BLOCK_SIZE - 1) // FLASHMLA_BLOCK_SIZE
            if a3:
                flash.current = FlashMLACurrent.allocate_split(
                    self.current_adapter, tokens, rows, block_columns, self.device
                )
                return flash
            current_schedule = self.current_adapter.build_metadata(
                torch.empty_like(used, device="meta"),
                torch.empty_like(cu, device="meta"),
                torch.empty_like(used, device="meta"),
                **self._metadata_bounds(current=True),
            )
            flash.current = FlashMLACurrent(
                adapter=self.current_adapter,
                query=torch.empty(
                    (tokens, self.current_adapter.config.num_heads, FLASHMLA_QK_DIM),
                    dtype=self.dtype,
                    device=self.device,
                ),
                schedule=torch.empty_like(current_schedule, device=self.device),
                cache=torch.empty(
                    (block_columns + rows, FLASHMLA_BLOCK_SIZE, 1, FLASHMLA_QK_DIM),
                    dtype=self.dtype,
                    device=self.device,
                ),
                block_table=torch.zeros((rows, block_columns), **ints),
                slots=torch.full_like(flash.slots, -1),
                attn_mask=self.attn_mask,
            )
        return flash

    def build(
        self, common, num_decodes: int, num_decode_tokens: int, has_prefill: bool, *, retain_for_graph: bool = False
    ) -> FlashMLADecode:
        max_query_len = self.quant_max_query_len
        if max_query_len is not None:
            # Use only decode rows: a mixed batch's global max_query_len may
            # belong to FIA prefill. CPU boundaries also exclude graph padding.
            decode_cu = common.query_start_loc_cpu[: num_decodes + 1].clamp_max(num_decode_tokens)
            query_lengths = decode_cu[1:] - decode_cu[:-1]
            if query_lengths.numel() and (int(query_lengths.min()) < 0 or int(query_lengths.max()) > max_query_len):
                raise ValueError(
                    "QuantFlashMLA decode query length exceeds configured per-request capacity "
                    f"{max_query_len}: {query_lengths.tolist()}"
                )
        # Mixed batches run outside FULL graph. Do not retain every prefill
        # shape. Retain only explicitly captured decode capacities: retaining
        # every eager token count grows total query storage quadratically.
        # Replay (and eager with that capacity) reuses the captured addresses.
        tokens = num_decode_tokens if has_prefill else max(common.num_actual_tokens, common.num_input_tokens)
        rows = num_decodes + 1 if has_prefill else max(num_decodes, min(tokens, self.max_num_reqs)) + 1
        padding_tokens = tokens - num_decode_tokens
        padding_rows = ceil(padding_tokens / max_query_len) if max_query_len is not None else 0
        if max_query_len is not None and num_decodes + padding_rows > FLASHMLA_MAX_BATCH_SIZE:
            raise ValueError("QuantFlashMLA decode and padding rows exceed the metadata batch limit")
        # The A3 ABI takes packed Q boundaries. Reserve a zero-KV segment after
        # each real request for its clipped suffix, keeping query token offsets stable.
        stride = 2 if self._split_window_queries else 1
        rows = (rows - 1) * stride + 1
        columns = common.block_table_tensor.shape[1]
        key = tokens, rows, columns, common.causal
        if has_prefill and retain_for_graph:
            raise ValueError("FlashMLA graph buffers require a decode-only batch")
        flash = None if has_prefill else self.buffers.get(key)
        if flash is None:
            if not has_prefill and max_query_len is not None:
                if retain_for_graph:
                    # Replay can have fewer live tokens than capture, even an empty rank.
                    rows += max(0, ceil(tokens / max_query_len) - 1)
                rows = min(FLASHMLA_MAX_BATCH_SIZE, max(rows, num_decodes + padding_rows))
            flash = self._allocate(tokens, rows, columns, common.causal)

        def refresh():
            flash.cu.fill_(tokens)
            real_rows = slice(0, num_decodes * stride, stride)
            query_starts = flash.cu[::stride][: num_decodes + 1]
            query_starts.copy_(common.query_start_loc[: num_decodes + 1].clamp_max(num_decode_tokens))
            if padding_rows > 1:
                # QuantFlashMLA can inspect padded spans even when their used Q is zero.
                width = ceil(padding_tokens / padding_rows)
                torch.arange(
                    num_decode_tokens + width,
                    tokens,
                    width,
                    out=flash.cu[num_decodes + 1 : num_decodes + padding_rows],
                )
            flash.used_q.zero_()
            used_q = query_starts[1:] - query_starts[:-1]
            if flash.adapter.config.mask_mode == FLASHMLA_BAND_MASK_MODE and self._query_position_limit is not None:
                first_positions, limit = self._query_position_limit
                available = (limit - first_positions[:num_decodes]).clamp_min_(0)
                used_q = torch.minimum(used_q, available)
            flash.used_q[real_rows].copy_(used_q)
            flash.used_q[real_rows].masked_fill_(common.seq_lens[:num_decodes] <= 0, 0)
            if self._split_window_queries:
                flash.cu[1 : num_decodes * stride : stride].copy_(query_starts[:-1] + flash.used_q[real_rows])
            flash.cache_lens.zero_()
            lengths = common.seq_lens[:num_decodes]
            if flash.current is not None:
                # Remove the query globally before interleave-aware sharding.
                # Ordinary decode and noncausal draft see the entire local sequence.
                lengths = (lengths - flash.used_q[:num_decodes]).clamp_min(0)
            if self.dcp_size > 1:
                lengths = get_dcp_local_seq_lens(
                    lengths,
                    dcp_size=self.dcp_size,
                    dcp_rank=self.dcp_rank_tensor,
                    cp_kv_cache_interleave_size=self.cp_interleave,
                )
            flash.cache_lens[real_rows].copy_(lengths)
            flash.cache_lens.masked_fill_(flash.used_q == 0, 0)
            flash.block_table.zero_()
            flash.block_table[real_rows].copy_(common.block_table_tensor[:num_decodes])
            flash.slots.fill_(-1)
            slots = common.slot_mapping[:num_decode_tokens]
            flash.slots[: slots.numel()].copy_(slots)
            current = flash.current
            if current is not None and current.output_mask is not None:
                indices = torch.arange(tokens, device=self.device, dtype=torch.int32)
                requests = torch.searchsorted(flash.cu[1:], indices, right=True)
                # Empty local history and an empty replicated query are independent.
                torch.le(flash.cache_lens[requests], 0, out=flash.output_mask)
                padding = current.output_mask
                torch.eq(flash.used_q[requests], 0, out=padding)
            else:
                assert flash.live_boundaries is not None and flash.token_live is not None
                flash.live_boundaries.zero_()
                live = (flash.used_q > 0).to(torch.int32)
                flash.live_boundaries.scatter_add_(0, flash.cu[:-1].long(), live)
                flash.live_boundaries.scatter_add_(0, (flash.cu[:-1] + flash.used_q).long(), -live)
                flash.token_live.copy_(flash.live_boundaries.cumsum(0)[:tokens] > 0)
                padding = ~flash.token_live
            flash.slots.masked_fill_(padding, -1)
            flash.positions.zero_()
            positions = common.positions[:num_decode_tokens]
            flash.positions[: positions.numel()].copy_(positions)
            if self.use_rope:
                assert flash.cos is not None and flash.sin is not None
                if self.rope_metadata_source is None:
                    cos, sin = get_cos_and_sin_mla(flash.positions)
                else:
                    cos, sin = gather_mla_rope(self.rope_metadata_source.cos_sin_cache, flash.positions)
                flash.cos.copy_(cos)
                flash.sin.copy_(sin)
            if flash.draft_window is not None:
                assert self.window_size is not None
                flash.draft_window.refresh(flash, self.window_size)
            schedule_inputs = flash.draft_window or flash
            self._refresh_schedule(flash, schedule_inputs.cache_lens, schedule_inputs.cu, schedule_inputs.used_q)
            if flash.output_mask is not None and flash.current is None:
                assert isinstance(flash.adapter, A3MLAAdapter)
                flash.output_mask.copy_(flash.adapter.build_output_mask(flash.cache_lens, flash.cu, tokens))
            if flash.current is not None:
                current = flash.current
                page_counts = (flash.used_q + FLASHMLA_BLOCK_SIZE - 1) // FLASHMLA_BLOCK_SIZE
                page_starts = page_counts.cumsum(0) - page_counts
                columns = torch.arange(current.block_table.shape[1], device=self.device)
                current.block_table.copy_(page_starts[:, None] + columns)
                current.block_table.masked_fill_(columns >= page_counts[:, None], 0)
                if current.output_mask is None:
                    indices = torch.arange(tokens, device=self.device)
                    requests = torch.searchsorted(flash.cu[1:], indices.to(torch.int32), right=True)
                current.slots.copy_(page_starts[requests] * FLASHMLA_BLOCK_SIZE + indices - flash.cu[requests])
                current.slots.masked_fill_(padding, -1)
                schedule = current.adapter.build_metadata(
                    flash.used_q, flash.cu, flash.used_q, **self._metadata_bounds(current=True)
                )
                if current.schedule is None:
                    current.schedule = schedule
                else:
                    current.schedule.copy_(schedule)

        # Refresh on the caller's stream before return; captured buffer caching
        # preserves the addresses used by graph replay.
        refresh()
        if retain_for_graph:
            self.buffers[key] = flash
        return flash
