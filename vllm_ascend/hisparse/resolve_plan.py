# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-resident fused planning for Ascend 950 HiSparse decode."""

import torch

_TOPK = 2048
_PAGE_SIZE = 128
_MAX_HOT_SLOTS = 16384
_MAX_TOKEN = 1 << 20
_FALLBACK_TOKENS_PER_BLOCK = 16384
_SHARED_EXCHANGE_BUFFERS: dict[torch.device, torch.Tensor] = {}


def _get_shared_exchange(device: torch.device, requests: int, vector_cores: int) -> torch.Tensor:
    """Share one stateless peer-summary and fallback-token buffer across index groups on a device.

    All HiSparse index-group leaders resolve sequentially on the main compute
    stream. Sizing up front for `_MAX_HOT_SLOTS` keeps the buffer address stable
    across groups and ACLGraph captures while avoiding per-group HBM duplication.
    """
    max_blocks = max(requests * 2, min(requests * 4, vector_cores))
    max_words_per_block = 16 + 2 * (_MAX_HOT_SLOTS // 32)
    needed = max_blocks * max_words_per_block + vector_cores * _FALLBACK_TOKENS_PER_BLOCK
    buf = _SHARED_EXCHANGE_BUFFERS.get(device)
    if buf is None or buf.numel() < needed:
        with torch.inference_mode(False):
            buf = torch.empty(needed, dtype=torch.int32, device=device)
        _SHARED_EXCHANGE_BUFFERS[device] = buf
    return buf


def supports_resolve_plan(runtime, config, topk: int) -> bool:
    """Match the limits of the paged Ascend 950 fused residency planner."""
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_hot_stride

    stride = get_hot_stride(runtime)
    return (
        is_950()
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and not getattr(config.parallel_config, "enable_dbo", False)
        and config.cache_config.block_size == _PAGE_SIZE
        and config.model_config.max_model_len <= _MAX_TOKEN
        and topk == _TOPK
        and _TOPK <= runtime.max_union_rows <= stride <= _MAX_HOT_SLOTS
        and stride >= 4096
        and stride % _TOPK == 0
    )


class ResolvePlan:
    """Track the logical token in each Hot slot across layers of an index group."""

    def __init__(self, requests: int, capacity: int, device: torch.device):
        self.cached_tokens = torch.full((requests, capacity), -1, dtype=torch.int32, device=device)
        self.vector_cores = int(torch.npu.get_device_properties(device).vector_core_num)
        self.peer_summaries = _get_shared_exchange(device, requests, self.vector_cores)
        self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)

    def cores_per_request(self, requests: int) -> int:
        """Use four vector cores per request when the batch fits in one wave."""
        return 4 if requests * 4 <= self.vector_cores else 2

    def can_resolve(self, args, query_start_loc, seq_lens, slot_mapping) -> bool:
        """Return False so callers fall back cleanly whenever runtime inputs violate kernel constraints."""
        if self.resolve_op is None:
            self.resolve_op = getattr(torch.ops._C_ascend, "hisparse_resolve_plan", None)
            if self.resolve_op is None:
                return False
        logical = args["global_indices"]
        if (
            query_start_loc is None
            or query_start_loc.ndim != 1
            or args["valid_counts"] is not None
            or logical.size(1) != _TOPK
            or args["source_block_size"] != _PAGE_SIZE
            or args["resident_block_size"] != _PAGE_SIZE
            or args["hot_cache"].size(1) != _PAGE_SIZE
            or not (_TOPK <= args["max_union_rows"] <= self.cached_tokens.size(1))
        ):
            return False
        source = args["source_block_table"]
        resident = args["resident_block_table"]
        states = args["request_state_indices"]
        req_ids = args["request_ids"]
        valid_rows = args["num_valid_rows"]
        hot_table = args["hot_block_table"]
        if any(t is None for t in (source, resident, states, req_ids, valid_rows, hot_table)):
            return False
        requests = min(query_start_loc.numel() - 1, self.cached_tokens.size(0), logical.size(0))
        if (
            requests <= 0
            or logical.size(0) < requests
            or source.size(0) < requests
            or source.size(1) < 1
            or resident.size(0) < self.cached_tokens.size(0)
            or resident.size(1) < 1
            or hot_table.size(0) < requests
            or hot_table.size(1) < self.cached_tokens.size(1) // _PAGE_SIZE
            or states.numel() < requests
            or req_ids.numel() < logical.size(0)
            or valid_rows.numel() != 1
        ):
            return False
        if (seq_lens is None) != (slot_mapping is None):
            return False
        return slot_mapping is None or (seq_lens.numel() >= requests and slot_mapping.numel() >= logical.size(0))

    def try_resolve(self, args, attention_stride, errors, query_start_loc, seq_lens, slot_mapping) -> bool:
        if not self.can_resolve(args, query_start_loc, seq_lens, slot_mapping):
            return False
        logical = args["global_indices"]
        rows = logical.size(0)
        requests = min(query_start_loc.numel() - 1, self.cached_tokens.size(0), rows)
        team = self.cores_per_request(requests)
        needed = (
            requests * team * (16 + 2 * (self.cached_tokens.size(1) // 32))
            + self.vector_cores * _FALLBACK_TOKENS_PER_BLOCK
        )
        if self.peer_summaries.numel() < needed:
            if torch.npu.is_current_stream_capturing():
                return False
            self.peer_summaries = _get_shared_exchange(logical.device, requests, self.vector_cores)
        eff_attn_stride = (
            args["attention_block_stride"] if attention_stride is None else attention_stride
        ) or _PAGE_SIZE
        self.resolve_op(
            logical,
            query_start_loc,
            args["request_state_indices"],
            args["source_block_table"],
            args["resident_block_table"],
            args["hot_block_table"],
            args["num_valid_rows"],
            seq_lens,
            slot_mapping,
            args["request_ids"],
            args["device_global_indices"],
            self.cached_tokens,
            args["lru_slots"],
            args["hot_indices"],
            args["attention_indices"],
            args["swap_host_physical_rows"],
            args["swap_device_physical_rows"],
            args["swap_counts"],
            args["stats"],
            args["host_cache"].size(0),
            args["hot_cache"].size(0) * _PAGE_SIZE,
            eff_attn_stride,
            requests,
            self.peer_summaries,
            team,
            args.get("overlap_plan"),
            errors[:rows] if errors is not None else None,
            args["max_union_rows"],
            args["resident_null_block"],
        )
        return True

    def sync_after_fallback(self, args) -> None:
        """Keep `cached_tokens` synchronized if a step falls back to `hisparse_resolve_residency`."""
        dgi = args.get("device_global_indices")
        states = args.get("request_state_indices")
        source = args.get("source_block_table")
        if (
            dgi is None
            or states is None
            or source is None
            or args.get("source_block_size") != _PAGE_SIZE
            or source.ndim != 2
            or source.size(1) == 0
            or dgi.shape != self.cached_tokens.shape
        ):
            return
        requests = min(states.numel(), source.size(0), self.cached_tokens.size(0))
        if requests <= 0:
            return
        num_states = self.cached_tokens.size(0)
        req_states = states[:requests].to(torch.long)
        valid_state = (req_states >= 0) & (req_states < num_states)
        safe_states = req_states.clamp(0, num_states - 1)

        tags = dgi.index_select(0, safe_states)
        tag_blocks = tags // _PAGE_SIZE
        src_blocks = source[:requests]
        sorted_blocks, perm = torch.sort(src_blocks, dim=1)
        idx = torch.searchsorted(sorted_blocks, tag_blocks.clamp_min(1)).clamp(0, source.size(1) - 1)
        matched_blocks = sorted_blocks.gather(1, idx)
        logical_pages = perm.gather(1, idx).to(torch.int32)
        live = valid_state.unsqueeze(1) & (tags >= _PAGE_SIZE) & (matched_blocks == tag_blocks)
        reconstructed = torch.where(live, logical_pages * _PAGE_SIZE + (tags % _PAGE_SIZE), torch.full_like(tags, -1))

        # Order invalid rows before valid rows so padded -1 state aliases never clobber state 0.
        current = self.cached_tokens.index_select(0, safe_states)
        merged = torch.where(valid_state.unsqueeze(1), reconstructed, current)
        order = torch.argsort(valid_state.to(torch.int32), stable=True)
        self.cached_tokens.index_copy_(0, safe_states.index_select(0, order), merged.index_select(0, order))
