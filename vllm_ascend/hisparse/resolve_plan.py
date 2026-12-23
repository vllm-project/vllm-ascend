# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-resident fused planning for Ascend 950 HiSparse decode."""

import torch

_TOPK = 2048
_MAX_TOKEN = 1 << 20


def supports_resolve_plan(runtime, config, topk: int) -> bool:
    """Match the limits of the paged Ascend 950 resolver without resizing Core's cache."""
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_hot_stride

    stride = get_hot_stride(runtime)
    return (
        is_950()
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and config.cache_config.block_size == 128
        and config.model_config.dtype == torch.bfloat16
        and config.model_config.max_model_len <= _MAX_TOKEN
        and topk == _TOPK
        and _TOPK <= runtime.max_union_rows <= stride <= 16384
        and runtime.max_union_rows % _TOPK == 0
        and stride >= 4096
        and stride % _TOPK == 0
    )


class ResolvePlan:
    """Track the logical token in each Hot slot across layers of an index group."""

    def __init__(self, requests: int, capacity: int, device: torch.device):
        self.cached_tokens = torch.full((requests, capacity), -1, dtype=torch.int32, device=device)
        self.vector_cores = int(torch.npu.get_device_properties(device).vector_core_num)
        # The summary stays live for the lifetime of the group's ACL graphs.
        # It has no step-to-step state. A copy stream serializes the writers.
        max_blocks = max(requests * 2, min(requests * 4, self.vector_cores))
        words_per_block = 16 + 2 * (capacity // 32)
        self.peer_summaries = torch.empty(max_blocks * words_per_block, dtype=torch.int32, device=device)
        self.resolve_op = torch.ops._C_ascend.hisparse_resolve_plan

    def cores_per_request(self, requests: int) -> int:
        """Use four vector cores per request when the batch fits in one wave."""
        return 4 if requests * 4 <= self.vector_cores else 2

    def resolve(self, args, attention_stride, query_start_loc, seq_lens, slot_mapping) -> None:
        # Cache ops and the C++ binding validate tensor layouts. Only check
        # the additional constraints of fused pure decode here.
        requests = min(query_start_loc.numel() - 1, self.cached_tokens.size(0), args["global_indices"].size(0))
        if requests <= 0 or args["valid_counts"] is not None:
            raise ValueError("HiSparse resolve plan requires a nonempty decode batch without per-row valid counts")
        if args["source_block_size"] != 128 or args["resident_block_size"] != 128 or args["hot_cache"].size(1) != 128:
            raise ValueError("HiSparse resolve plan requires 128-token pages")
        self.resolve_op(
            args["global_indices"],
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
            args["hot_cache"].size(0) * 128,
            attention_stride or args["attention_block_stride"],
            requests,
            self.peer_summaries,
            self.cores_per_request(requests),
            args.get("overlap_plan"),
        )
