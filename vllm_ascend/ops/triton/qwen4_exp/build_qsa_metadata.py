# SPDX-License-Identifier: Apache-2.0
"""Ascend Triton fast path for uniform small-query QSA indexer metadata."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.triton_utils import tl, triton

_BLOCK_SIZE = 128
# Covers standard decode (Q=1) and MTP speculative decode up to 3 draft tokens (Q=4),
# keeping long uniform prefills on the Torch fallback path.
_MAX_UNIFORM_QUERY_LEN = 4

_ACTIVE_BUILDER_ADAPTIVE_VERIFICATION: ContextVar[bool | None] = ContextVar(
    "ascend_qsa_active_builder_adaptive_verification",
    default=None,
)


def is_adaptive_verification_enabled(vllm_config: Any) -> bool:
    """Return True when adaptive verification is enabled or config is unknown (fail-closed)."""
    if vllm_config is None:
        return True
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None:
        return False
    return bool(getattr(spec_config, "enable_adaptive_verification", False))


@contextmanager
def qsa_metadata_builder_context(vllm_config: Any) -> Iterator[None]:
    """Bind a QSA metadata builder's own ``vllm_config`` during ``build()``."""
    token = _ACTIVE_BUILDER_ADAPTIVE_VERIFICATION.set(is_adaptive_verification_enabled(vllm_config))
    try:
        yield
    finally:
        _ACTIVE_BUILDER_ADAPTIVE_VERIFICATION.reset(token)


@triton.jit
def _build_qsa_metadata_uniform_kernel(
    seq_lens_ptr,
    block_table_ptr,
    common_slot_mapping_ptr,
    token_to_req_ptr,
    logical_positions_ptr,
    visible_blocks_ptr,
    slot_mapping_ptr,
    k_work_metadata_ptr,
    block_table_stride_0,
    block_table_stride_1,
    num_block_cols,
    num_reqs,
    num_tokens,
    slot_buffer_len,
    query_len,
    storage_block_size,
    circular_buffer_size,
    max_num_work,
    COMPRESS_RATIO: tl.constexpr,
    IS_CIRCULAR: tl.constexpr,
    HAS_WORK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Build QSA metadata in one launch for uniform small-query batches.

    Fuses token-level metadata (token_to_req, logical_positions, visible_blocks,
    slot_mapping with full-buffer sentinel clearing) and compressed-cache k_work
    metadata into a single 1-D grid launch.
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK
    idx = block_start + tl.arange(0, BLOCK)

    # 1. Token-level metadata and full slot_mapping_buffer sentinel clearing.
    if block_start < num_tokens:
        tok_mask = idx < num_tokens
        req = idx // query_len
        in_req = idx % query_len
        seq_len = tl.load(seq_lens_ptr + req, mask=tok_mask, other=0).to(tl.int32)
        pos = seq_len + in_req - query_len
        safe_pos = tl.maximum(pos, 0)

        tl.store(token_to_req_ptr + idx, req.to(tl.int32), mask=tok_mask)
        tl.store(logical_positions_ptr + idx, pos.to(tl.int64), mask=tok_mask)

        vis_pos = (safe_pos + 1) // COMPRESS_RATIO
        vis_seq = tl.maximum(seq_len, 0) // COMPRESS_RATIO
        visible = tl.where(pos >= 0, tl.minimum(vis_pos, vis_seq), 0).to(tl.int32)
        tl.store(visible_blocks_ptr + idx, visible, mask=tok_mask)

        if IS_CIRCULAR:
            has_cols = num_block_cols > 0
            phys_block = tl.load(
                block_table_ptr + req.to(tl.int64) * block_table_stride_0,
                mask=tok_mask & has_cols,
                other=-1,
            ).to(tl.int32)
            # Only the trailing circular_buffer_size tokens of each query are written.
            valid = tok_mask & (pos >= 0) & (in_req + circular_buffer_size >= query_len) & has_cols & (phys_block > 0)
            slot = phys_block.to(tl.int64) * circular_buffer_size + (safe_pos % circular_buffer_size)
        else:
            comp_pos = safe_pos // COMPRESS_RATIO
            col = comp_pos // storage_block_size
            valid_col = col < num_block_cols
            phys_block = tl.load(
                block_table_ptr + req.to(tl.int64) * block_table_stride_0 + col.to(tl.int64) * block_table_stride_1,
                mask=tok_mask & valid_col,
                other=-1,
            ).to(tl.int32)
            base_slot = tl.load(common_slot_mapping_ptr + idx, mask=tok_mask, other=-1)
            valid = (
                tok_mask
                & (pos >= 0)
                & ((safe_pos + 1) % COMPRESS_RATIO == 0)
                & valid_col
                & (phys_block >= 0)
                & (base_slot >= 0)
            )
            slot = phys_block.to(tl.int64) * storage_block_size + (comp_pos % storage_block_size)

        # Match upstream Torch contract: clear unused tail entries to PAD_SLOT_ID (-1).
        tl.store(
            slot_mapping_ptr + idx,
            tl.where(valid, slot, -1).to(tl.int64),
            mask=idx < slot_buffer_len,
        )
    elif block_start < slot_buffer_len:
        tl.store(
            slot_mapping_ptr + idx,
            tl.full((BLOCK,), -1, dtype=tl.int64),
            mask=idx < slot_buffer_len,
        )

    # 2. Compressed-cache k_work metadata.
    # For uniform 1 <= query_len <= COMPRESS_RATIO, each request spans at most
    # one compressed boundary, so clamp_min(1) yields exactly 1 work item per request.
    if HAS_WORK and block_start < max_num_work:
        work_mask = idx < max_num_work
        active_work = idx < num_reqs
        work_req = tl.where(active_work, idx, -1).to(tl.int32)
        work_in_req = tl.where(active_work, 0, -1).to(tl.int32)
        tl.store(k_work_metadata_ptr + idx * 2, work_req, mask=work_mask)
        tl.store(k_work_metadata_ptr + idx * 2 + 1, work_in_req, mask=work_mask)


def _is_contiguous_1d(tensor: torch.Tensor, min_len: int, dtype: torch.dtype, device: torch.device) -> bool:
    return (
        tensor.ndim == 1
        and tensor.is_contiguous()
        and tensor.numel() >= min_len
        and tensor.dtype == dtype
        and tensor.device == device
    )


def _resolve_adaptive_verification(adaptive_verification_enabled: bool | None) -> bool:
    if adaptive_verification_enabled is not None:
        return adaptive_verification_enabled
    builder_flag = _ACTIVE_BUILDER_ADAPTIVE_VERIFICATION.get()
    if builder_flag is not None:
        return builder_flag
    return is_adaptive_verification_enabled(get_current_vllm_config_or_none())


def can_use_ascend_uniform_qsa_metadata(
    common_attn_metadata,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    visible_blocks_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: torch.Tensor | None = None,
    max_uniform_query_len: int = _MAX_UNIFORM_QUERY_LEN,
    adaptive_verification_enabled: bool | None = None,
) -> bool:
    """Return True iff the batch qualifies for the single-launch Triton fast path."""
    num_reqs = int(common_attn_metadata.num_reqs)
    num_tokens = int(common_attn_metadata.num_actual_tokens)
    query_len = int(common_attn_metadata.max_query_len)
    if num_reqs <= 0 or num_tokens <= 0 or query_len <= 0:
        return False
    if query_len > max_uniform_query_len:
        return False
    if num_tokens != num_reqs * query_len:
        return False

    # Defer PCP batches and adaptive speculative verification (or unknown config,
    # where device query_start_loc boundaries may diverge from query_start_loc_cpu).
    if getattr(common_attn_metadata, "pcp_context", None) is not None:
        return False
    if _resolve_adaptive_verification(adaptive_verification_enabled):
        return False

    is_circular = circular_buffer_size > 0
    if is_circular:
        if compress_ratio != 1:
            return False
        if k_work_metadata_buffer is not None and k_work_metadata_buffer.shape[0] > 0:
            return False
    else:
        if compress_ratio <= 1 or storage_block_size <= 0:
            return False
        if query_len > compress_ratio:
            return False

    q_cpu = common_attn_metadata.query_start_loc_cpu
    if q_cpu.device.type != "cpu" or q_cpu.ndim != 1 or q_cpu.shape[0] != num_reqs + 1:
        return False
    if common_attn_metadata.query_start_loc.shape[0] != num_reqs + 1:
        return False
    if int(q_cpu[0].item()) != 0 or int(q_cpu[-1].item()) != num_tokens:
        return False
    if num_reqs > 1 and not bool((q_cpu[1:] - q_cpu[:-1]).eq(query_len).all().item()):
        return False

    seq_lens = common_attn_metadata.seq_lens
    device = seq_lens.device
    if device.type != "npu":
        return False
    if not _is_contiguous_1d(seq_lens, num_reqs, torch.int32, device):
        return False
    if not _is_contiguous_1d(token_to_req_buffer, num_tokens, torch.int32, device):
        return False
    if not _is_contiguous_1d(logical_positions_buffer, num_tokens, torch.int64, device):
        return False
    if not _is_contiguous_1d(visible_blocks_buffer, num_tokens, torch.int32, device):
        return False
    if not _is_contiguous_1d(slot_mapping_buffer, num_tokens, torch.int64, device):
        return False

    block_table = common_attn_metadata.block_table_tensor
    if (
        block_table.ndim != 2
        or block_table.shape[0] < num_reqs
        or block_table.dtype != torch.int32
        or block_table.device != device
    ):
        return False

    if not is_circular:
        base_slot = common_attn_metadata.slot_mapping
        if (
            base_slot.ndim != 1
            or not base_slot.is_contiguous()
            or base_slot.numel() < num_tokens
            or base_slot.dtype not in (torch.int32, torch.int64)
            or base_slot.device != device
        ):
            return False

    if k_work_metadata_buffer is not None and k_work_metadata_buffer.shape[0] > 0:
        if (
            k_work_metadata_buffer.ndim != 2
            or k_work_metadata_buffer.shape[1] != 2
            or not k_work_metadata_buffer.is_contiguous()
            or k_work_metadata_buffer.dtype != torch.int32
            or k_work_metadata_buffer.device != device
        ):
            return False

    return True


def build_qsa_metadata_ascend(
    common_attn_metadata,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    visible_blocks_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: torch.Tensor | None = None,
    request_capacity: int | None = None,
    fallback_fn=None,
    adaptive_verification_enabled: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ascend Triton replacement for ``qsa_indexer.build_qsa_metadata``.

    Uses a single-launch Triton kernel on uniform small-query batches
    (``1 <= query_len <= min(4, compress_ratio)`` in compressed mode,
    ``1 <= query_len <= 4`` in circular mode) and delegates all other batches
    (long prefills, non-uniform/padded batches, PCP, adaptive verification, or
    unknown config) to ``fallback_fn``.
    """
    if not can_use_ascend_uniform_qsa_metadata(
        common_attn_metadata,
        token_to_req_buffer,
        logical_positions_buffer,
        visible_blocks_buffer,
        slot_mapping_buffer,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        k_work_metadata_buffer=k_work_metadata_buffer,
        adaptive_verification_enabled=adaptive_verification_enabled,
    ):
        if fallback_fn is None:
            raise RuntimeError("fallback_fn is required for non-uniform QSA metadata batches")
        return fallback_fn(
            common_attn_metadata,
            token_to_req_buffer,
            logical_positions_buffer,
            visible_blocks_buffer,
            slot_mapping_buffer,
            storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )

    num_reqs = int(common_attn_metadata.num_reqs)
    num_tokens = int(common_attn_metadata.num_actual_tokens)
    slot_buffer_len = int(slot_mapping_buffer.numel())
    query_len = int(common_attn_metadata.max_query_len)
    is_circular = circular_buffer_size > 0
    has_work = k_work_metadata_buffer is not None and k_work_metadata_buffer.shape[0] > 0
    max_num_work = int(k_work_metadata_buffer.shape[0]) if has_work else 0

    block_table = common_attn_metadata.block_table_tensor
    base_slot = slot_mapping_buffer if is_circular else common_attn_metadata.slot_mapping
    work_ptr = k_work_metadata_buffer if has_work else token_to_req_buffer

    grid_blocks = max(
        triton.cdiv(slot_buffer_len, _BLOCK_SIZE),
        triton.cdiv(max_num_work, _BLOCK_SIZE) if has_work else 0,
        1,
    )
    _build_qsa_metadata_uniform_kernel[(grid_blocks,)](
        common_attn_metadata.seq_lens,
        block_table,
        base_slot,
        token_to_req_buffer,
        logical_positions_buffer,
        visible_blocks_buffer,
        slot_mapping_buffer,
        work_ptr,
        block_table.stride(0),
        block_table.stride(1),
        block_table.shape[1],
        num_reqs,
        num_tokens,
        slot_buffer_len,
        query_len,
        storage_block_size,
        circular_buffer_size,
        max_num_work,
        COMPRESS_RATIO=compress_ratio,
        IS_CIRCULAR=is_circular,
        HAS_WORK=has_work,
        BLOCK=_BLOCK_SIZE,
        num_warps=1,
    )
    return (
        token_to_req_buffer[:num_tokens],
        logical_positions_buffer[:num_tokens],
        visible_blocks_buffer[:num_tokens],
        slot_mapping_buffer[:num_tokens],
    )
