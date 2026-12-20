#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""[Role] Build cached synthetic MoE routes for performance analysis and padding redistribution.
[Invariants] A route contains distinct expert IDs per token under linear placement.
[Timeouts & Locks] Uses the active forward context without waits or locks.
[Side-Effect Policy] Allocates route tensors on cache misses; padding redistribution
rewrites only the padding rows of the router output it is handed, in place.
"""

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX

# Padding row counts vary per step, so an unbounded table cache would grow
# for the life of the process. 64 entries cover the distinct shapes a serving
# workload cycles through while keeping the retained tables small. Tables a
# captured graph references are exempt from eviction (see _build_or_get_topk),
# so the bound is soft by however many distinct shapes get captured.
_FORCE_EPLB_TOPK_CACHE_MAX_ENTRIES = 64


def _is_stream_capturing() -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        return bool(npu.is_current_stream_capturing())
    except (AttributeError, RuntimeError):
        # Fail safe: if capture state cannot be determined, treat the table
        # as captured and pin it rather than risk evicting storage a graph
        # still points at.
        return True


def _build_or_get_topk(
    moe_comm_method,
    *,
    num_tokens: int,
    top_k: int,
    num_logical_experts: int,
    dtype: torch.dtype,
    device: torch.device,
    peak_to_mean: float,
    replicated_tokens: bool,
) -> torch.Tensor:
    cache = getattr(moe_comm_method, "_force_eplb_topk_cache", None)
    if cache is None:
        cache = {}
        moe_comm_method._force_eplb_topk_cache = cache
    pinned_keys = getattr(moe_comm_method, "_force_eplb_topk_pinned_keys", None)
    if pinned_keys is None:
        pinned_keys = set()
        moe_comm_method._force_eplb_topk_pinned_keys = pinned_keys
    ep_size = moe_comm_method.moe_config.ep_size
    ep_rank = moe_comm_method.moe_config.ep_rank
    # AllGather ranks filter a shared token list by local experts. They must
    # agree on every synthetic route when measuring a target skew.
    if peak_to_mean > 1.0 and replicated_tokens:
        ep_rank = 0
    key = (
        int(num_tokens),
        int(top_k),
        int(num_logical_experts),
        ep_size,
        ep_rank,
        dtype,
        device,
        peak_to_mean,
    )
    # A captured graph holds only the raw pointer of any table it read, with
    # no Python reference keeping the storage alive. Evicting such a table
    # would return its storage to the caching allocator for reuse, and graph
    # replay would then read whatever overwrote it. Pin every key touched
    # while capturing -- hit or miss, since a graph may capture a table an
    # earlier eager forward built -- and never evict pinned tables. Pinned
    # growth is bounded by the distinct shapes actually captured.
    if _is_stream_capturing():
        pinned_keys.add(key)
    table = cache.get(key)
    if table is None:
        table = _build_round_robin_topk(
            num_tokens=num_tokens,
            top_k=top_k,
            num_logical_experts=num_logical_experts,
            ep_size=ep_size,
            ep_rank=ep_rank,
            device=device,
            dtype=dtype,
            peak_to_mean=peak_to_mean,
        )
        # FIFO eviction of unpinned tables only: dicts keep insertion order
        # and a hit does not refresh an entry, so the first unpinned key is
        # the oldest evictable table. If everything is pinned, the cache
        # grows past the cap rather than freeing graph-referenced storage.
        while len(cache) >= _FORCE_EPLB_TOPK_CACHE_MAX_ENTRIES:
            victim = next((k for k in cache if k not in pinned_keys), None)
            if victim is None:
                break
            cache.pop(victim)
        cache[key] = table
    return table


def get_force_eplb_topk(
    topk_ids: torch.Tensor,
    num_logical_experts: int,
    *,
    peak_to_mean: float = 1.0,
    replicated_tokens: bool = False,
) -> torch.Tensor | None:
    """Return deterministic synthetic expert IDs for the requested rank load."""
    moe_comm_method = _EXTRA_CTX.moe_comm_method
    if moe_comm_method is None:
        return None
    top_k = int(topk_ids.shape[1])
    return _build_or_get_topk(
        moe_comm_method,
        num_tokens=int(topk_ids.shape[0]),
        top_k=int(top_k),
        num_logical_experts=int(num_logical_experts),
        dtype=topk_ids.dtype,
        device=topk_ids.device,
        peak_to_mean=peak_to_mean,
        replicated_tokens=replicated_tokens,
    )


def redistribute_padding_topk(
    topk_ids: torch.Tensor,
    num_source_tokens: int,
    num_logical_experts: int,
    *,
    num_shared_experts: int = 0,
) -> torch.Tensor:
    """Spread trailing padding rows across experts, leaving source rows intact.

    DP alignment pads a sequence-parallel shard with zero hidden states and
    router logits. When the MegaMoE operator cannot consume an active mask
    (Ascend 950 / A5 takes ``x_active_mask=None``), those identical padding
    rows route to the same few experts and concentrate dispatch work that
    finalize then discards. Replacing only the padding rows' routed expert
    IDs with a round-robin table keeps the uniform shape the operator needs
    without touching real token routes or routing weights. Shared-expert
    columns appended by mix placement are preserved as-is.

    The padding rows are rewritten in place and ``topk_ids`` itself is
    returned, so callers must hand over a tensor they own (the router
    output qualifies: it is freshly allocated per forward, never a view
    into a persistent buffer).
    """
    if num_source_tokens < 0:
        raise ValueError(f"num_source_tokens must be non-negative, got {num_source_tokens}")
    if num_shared_experts < 0 or num_shared_experts >= topk_ids.shape[1]:
        # Fail open like the other guards below: this is a performance fix on
        # a path that already runs today, so keep the router's padding routes
        # instead of failing the forward on an unexpected layout.
        return topk_ids
    if num_source_tokens >= topk_ids.shape[0]:
        return topk_ids

    # This is a performance fix on a path that already runs today; if the
    # expert layout cannot form a round-robin table, keep the router's
    # padding routes instead of failing the forward.
    moe_comm_method = _EXTRA_CTX.moe_comm_method
    if moe_comm_method is not None:
        ep_size = moe_comm_method.moe_config.ep_size
        if ep_size <= 0 or num_logical_experts % ep_size != 0:
            return topk_ids

    routed_width = topk_ids.shape[1] - num_shared_experts
    balanced = get_force_eplb_topk(
        topk_ids[num_source_tokens:, :routed_width],
        num_logical_experts,
    )
    if balanced is None:
        return topk_ids
    # In place: only the padding rows' routed columns are overwritten, so
    # source rows and shared-expert columns keep their router values and
    # the hot path avoids rebuilding the whole tensor with torch.cat.
    topk_ids[num_source_tokens:, :routed_width].copy_(balanced)
    return topk_ids


def _build_round_robin_topk(
    *,
    num_tokens: int,
    top_k: int,
    num_logical_experts: int,
    ep_size: int,
    ep_rank: int,
    device: torch.device,
    dtype: torch.dtype,
    peak_to_mean: float = 1.0,
) -> torch.Tensor:
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if ep_size <= 0:
        raise ValueError(f"ep_size must be positive, got {ep_size}")
    if num_logical_experts % ep_size != 0:
        raise ValueError(
            "num_logical_experts must be divisible by ep_size: "
            f"num_logical_experts={num_logical_experts}, ep_size={ep_size}"
        )

    experts_per_rank = num_logical_experts // ep_size
    expanded_tokens = num_tokens * top_k
    if peak_to_mean > 1.0:
        # A token can use each local expert at most once.
        max_peak_to_mean = ep_size * min(top_k, experts_per_rank) / top_k
        if peak_to_mean > max_peak_to_mean:
            raise ValueError(
                f"force_eplb_peak_to_mean={peak_to_mean:g} exceeds the maximum {max_peak_to_mean:g} "
                f"for EP size {ep_size}, top-k {top_k}, and {experts_per_rank} experts per rank"
            )
        hot_count = round(expanded_tokens * (peak_to_mean / ep_size))
        slots = torch.arange(expanded_tokens, device=device, dtype=torch.int64)
        # Spread the hot rank's quota across the batch, including its prefixes.
        # Both streams are cyclic so no token repeats an expert within its top-k.
        hot_before = torch.div(slots * hot_count, expanded_tokens, rounding_mode="floor")
        hot_after = torch.div((slots + 1) * hot_count, expanded_tokens, rounding_mode="floor")
        hot_expert = (hot_before + ep_rank * (hot_count + 1)) % experts_per_rank
        cold_cursor = slots - hot_before + ep_rank
        cold_rank = cold_cursor % (ep_size - 1) + 1
        cold_local = (torch.div(cold_cursor, ep_size - 1, rounding_mode="floor") + ep_rank) % experts_per_rank
        expert_ids = torch.where(hot_after > hot_before, hot_expert, cold_rank * experts_per_rank + cold_local)
        return expert_ids.to(dtype=dtype).view(num_tokens, top_k)

    expanded_offset = expanded_tokens * ep_rank + ep_rank

    idx = torch.arange(expanded_tokens, device=device, dtype=torch.int64)
    cursor = idx + expanded_offset
    col = torch.remainder(cursor, ep_size)
    row = torch.remainder(
        torch.div(cursor, ep_size, rounding_mode="floor"),
        experts_per_rank,
    )
    expert_ids = row + col * experts_per_rank
    return expert_ids.to(dtype=dtype).view(num_tokens, top_k)
