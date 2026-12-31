# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-resident fused multi-core planning for Ascend 950 HiSparse decode."""

from __future__ import annotations

import torch
from vllm.v1.attention.backend import max_decode_query_len

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.hisparse import sync_cached_tokens

# Reserve an aligned record for the compact attention bitmap in each plan row.
HOST_PLAN_BITMAP_WORDS = 8
_MAX_TOPK = 2048
_MAX_HOT_SLOTS = 32768
_MAX_ROWS_PER_REQ = 8
_MAX_TOKEN = 1 << 20
_INT32_MAX = (1 << 31) - 1


def _is_contig_vector(t, device: torch.device, dtypes=(torch.int32,), *, min_len: int = 0) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype in dtypes
        and t.ndim == 1
        and t.is_contiguous()
        and t.numel() >= min_len
    )


def supports_fast_residency(runtime, config, topk: int) -> bool:
    """Match the limits of the unified Ascend 950 fused residency-planning path.

    Assumes native A5 Lightning Indexer output (at most two ascending segments
    with trailing -1 sentinels). Effective launch limits are also bounded by
    the legacy fallback UB budget checked in ``validate_resolver_scratch``.
    """
    stride = runtime.hot_buffer_stride
    return (
        get_current_hardware_profile().supports(HardwareCapability.HISPARSE_FAST_RESIDENCY)
        and config.model_config.max_model_len <= _MAX_TOKEN
        and max_decode_query_len(config) <= _MAX_ROWS_PER_REQ
        and 0 < topk <= _MAX_TOPK
        and topk <= runtime.max_union_rows <= stride <= _MAX_HOT_SLOTS
    )


def build_fast_residency_inputs(cache, metadata):
    """Return decode-subbatch inputs for the A5 multi-core residency path."""
    query_start_loc = metadata.query_start_loc
    if query_start_loc is None:
        return None
    forward = getattr(cache, "forward", None)
    has_microbatch_offset = forward is not None and (forward.request_offset != 0 or forward.token_offset != 0)
    # Under PCP or non-zero microbatch offsets, slot_mapping may be cross-rank gathered
    # or step-global; resolve current tokens directly through the updated resident table.
    use_write_slots = not getattr(metadata, "pcp_partitioned", False) and not has_microbatch_offset
    seq_lens = metadata.seq_lens if use_write_slots else None
    slot_mapping = cache.slot_mapping if use_write_slots else None
    if metadata.num_prefills:
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        if num_decodes <= 0 or num_decode_tokens <= 0 or query_start_loc.numel() < num_decodes + 1:
            return None
        query_start_loc = query_start_loc[: num_decodes + 1]
        if seq_lens is None or slot_mapping is None:
            seq_lens = slot_mapping = None
        elif seq_lens.numel() >= num_decodes and slot_mapping.numel() >= num_decode_tokens:
            seq_lens = seq_lens[:num_decodes]
            slot_mapping = slot_mapping[:num_decode_tokens]
        else:
            return None
    elif seq_lens is None or slot_mapping is None:
        seq_lens = slot_mapping = None
    return (query_start_loc, seq_lens, slot_mapping)


class FastResidencyResolver:
    """Track per-slot logical tokens and dispatch the A5 unified multi-core resolver."""

    def __init__(
        self,
        requests: int,
        capacity: int,
        device: torch.device,
        *,
        cached_tokens: torch.Tensor | None = None,
    ) -> None:
        if cached_tokens is not None:
            self.bind_cached_tokens(cached_tokens)
        else:
            self.cached_tokens = torch.full((requests, capacity), -1, dtype=torch.int32, device=device)

    def bind_cached_tokens(self, cached_tokens: torch.Tensor) -> None:
        """Bind an externally owned ``cached_tokens`` table shared across KV-sharing groups."""
        if cached_tokens.ndim != 2 or cached_tokens.dtype != torch.int32 or not cached_tokens.is_contiguous():
            raise ValueError("HiSparse cached_tokens must be a contiguous 2-D int32 tensor")
        self.cached_tokens = cached_tokens

    def _resolve_params(
        self,
        args,
        query_start_loc,
        seq_lens,
        slot_mapping,
        attention_stride=None,
        attention_capacity: int = 0,
    ) -> tuple[int, int, int] | None:
        """Validate unified fast-path constraints and return ``(requests, block_size, eff_attn_stride)``.

        Invariants already enforced by ``HiSparseNPUOps.hisparse_resolve_residency``
        and ``ResolverWorkspace`` (or rejected identically by legacy tiling) are not repeated here.
        """
        dev = self.cached_tokens.device
        num_states, cap = self.cached_tokens.shape
        logical = args["global_indices"]
        dgi = args["device_global_indices"]
        hot_cache = args["hot_cache"]
        block_size = hot_cache.size(1)
        resident_table = args["resident_block_table"]
        source_table = args["source_block_table"]
        plan = args["overlap_plan"]
        rows, topk = logical.shape
        if (
            # Unified A5 fast path does not support miss_mask and requires request metadata.
            args["miss_mask"] is not None
            or args["hot_indices"] is None
            or args["request_ids"] is None
            or args["request_state_indices"] is None
            or source_table is None
            or dgi.device != dev
            or dgi.shape != (num_states, cap)
            or not _is_contig_vector(query_start_loc, dev, min_len=2)
            # Fast-path UB, homogeneous block-size, and overlap bitmap width constraints.
            or topk > _MAX_TOPK
            or args["max_union_rows"] < topk
            or args["source_block_size"] != block_size
            or (resident_table is not None and args["resident_block_size"] != block_size)
            or (plan is not None and plan.size(1) != topk + HOST_PLAN_BITMAP_WORDS)
            or (seq_lens is None) != (slot_mapping is None)
        ):
            return None

        reqs = query_start_loc.numel() - 1
        if (
            reqs <= 0
            or reqs > rows
            or reqs > num_states
            or args["request_state_indices"].numel() < reqs
            or source_table.size(0) < reqs
            or source_table.size(1) <= 0
            or (resident_table is not None and (resident_table.size(0) < num_states or resident_table.size(1) <= 0))
        ):
            return None

        eff_attn_stride = (
            args["attention_block_stride"] if attention_stride is None else attention_stride
        ) or block_size
        max_packed_attn = (hot_cache.size(0) - 1) * eff_attn_stride + (block_size - 1)
        if max_packed_attn > _INT32_MAX or (attention_capacity > 0 and max_packed_attn >= attention_capacity):
            return None

        if slot_mapping is not None and not (
            _is_contig_vector(seq_lens, dev, min_len=reqs)
            and _is_contig_vector(slot_mapping, dev, (torch.int32, torch.int64), min_len=rows)
        ):
            return None
        return (reqs, block_size, eff_attn_stride)

    def try_resolve(
        self,
        resolve,
        args,
        resolved,
        attention_stride,
        attention_capacity: int,
        errors,
        query_start_loc,
        seq_lens,
        slot_mapping,
    ) -> bool:
        params = self._resolve_params(
            args, query_start_loc, seq_lens, slot_mapping, attention_stride, attention_capacity
        )
        if params is None:
            return False
        requests, block_size, eff_attn_stride = params
        cached = self.cached_tokens
        logical = args["global_indices"]
        rows = logical.size(0)
        resident_table = args["resident_block_table"]
        resident_block_size = block_size if resident_table is not None else 0
        hot_rows = args["hot_cache"].size(0) * block_size
        resolve(
            logical,
            args["hot_block_table"],
            args["request_ids"],
            args["request_state_indices"],
            args["source_block_table"],
            resident_table,
            args["num_valid_rows"],
            args["device_global_indices"],
            args["lru_slots"],
            args["hot_indices"],
            resolved,
            errors[:rows],
            args["attention_indices"],
            args["valid_counts"],
            args["swap_host_physical_rows"],
            args["swap_device_physical_rows"],
            args["swap_counts"],
            None,
            args["stats"],
            args["host_cache"].shape[0],
            block_size,
            block_size,
            resident_block_size,
            args["resident_null_block"],
            eff_attn_stride,
            args["max_union_rows"],
            attention_capacity,
            cached,
            query_start_loc,
            seq_lens,
            slot_mapping,
            requests,
            hot_rows,
        )
        return True

    def sync_after_fallback(self, args) -> None:
        """Deterministically synchronize ``cached_tokens`` in place after a fallback step."""
        dgi = args.get("device_global_indices")
        cached = self.cached_tokens
        if not isinstance(dgi, torch.Tensor) or dgi.device != cached.device or dgi.shape != cached.shape:
            return
        states = args.get("request_state_indices")
        source = args.get("source_block_table")
        block_size = args.get("source_block_size")
        if states is None or source is None or block_size is None or block_size <= 0 or block_size > _INT32_MAX:
            cached.fill_(-1)
            return
        if states.numel() <= 0 or source.size(0) <= 0 or source.size(1) <= 0:
            return
        sync_cached_tokens(dgi, cached, states, source, block_size)
