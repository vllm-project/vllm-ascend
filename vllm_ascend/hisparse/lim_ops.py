# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused LightningIndexer manage (LIM) adapter for the HiSparse decode path.

``npu_fused_lightning_indexer_manage`` fuses the indexer Top-K, the
per-request hot-slot map and the miss/eviction bookkeeping of the Copy-SFA
offload path into one operator. HiSparse keeps its Host pool, Hot slab, block
tables and resolver, so this module only maps LIM's logical hot slots and
source token IDs onto those tables and owns the persistent device buffers the
metadata builder and the attention path share.

LIM scores the block-aligned offloaded prefix only (steady rows) and hands
back per-route Top-K source IDs, their logical hot slots, per-route miss
counts and request-level first-fill lists. HiSparse consumes them as follows:

- long rows (prefix >= Top-K): LIM owns the hot-slot map; its misses and the
  not-yet-retired tail ring are gathered Host -> Hot on the copy stream and
  attended through the physical Top-K + tail rows;
- short rows (prefix < Top-K): LIM only scores (state -3). Their identity
  destinations are discarded and the regular HiSparse resolver handles them,
  so dense short sequences never touch the slot map.

The bounds below mirror ``fused_lightning_indexer_manage_constants.h``; the
Copy-SFA contract test keeps the Python values in parity with the kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# LIM bounds mirror both BF16 and quantized kernel constants headers;
# source-checkout tests enforce parity, independently of the draft checkpoint.
LIM_TOPK = 2048
LIM_MAX_QUERY_ROWS = 14
LIM_MAX_HOT_TOKENS = 32640
LIM_CACHE_BLOCK_SIZE = 128
LIM_MISS_CAPACITY = 32768
LIM_MAX_SOURCE_CAPACITY = 1 << 21
LIM_INVALID_SLOT = -(1 << 31)

LIM_STATE_NON_OFFLOAD = -3
LIM_STATE_FIRST_DECODE = -2
LIM_STATE_STEADY = -1

# Hot rows reserved for the not-yet-retired tail of a long request. LIM only
# scores the block-aligned prefix; the ring keeps the newest tokens (a partial
# block plus the decode width, always < 256 rows) resident next to the Top-K.
LIM_TAIL_TOKENS = 256


LIM_OPERATOR_NAME = "npu_fused_lightning_indexer_manage"
LIM_QUANT_OPERATOR_NAME = "npu_fused_quant_lightning_indexer_manage"


def lim_operator(quantized: bool = False):
    """Return the LIM operator for the indexer cache format.

    BF16/FP16 index caches use ``npu_fused_lightning_indexer_manage``. INT8
    (C8) index caches with FP16 dequant scales use the quantized C8 variant
    ``npu_fused_quant_lightning_indexer_manage``; both share the same layout,
    request states and outputs, so HiSparse only has to pick the operator and
    hand over the real scales instead of the BF16 placeholders.
    """
    name = LIM_QUANT_OPERATOR_NAME if quantized else LIM_OPERATOR_NAME
    op = getattr(torch.ops._C_ascend, name, None)
    if op is None:
        raise RuntimeError(f"HiSparse fused LIM requires {name}. Rebuild vllm-ascend for this target.")
    return op


@dataclass(frozen=True)
class LIMLayout:
    """Static hot-pool geometry shared by the metadata builder and attention."""

    cache_limit: int
    """Logical hot slots LIM may own per request (128-aligned, < region_stride)."""
    source_capacity: int
    """Slot-map columns: one per block-aligned source position."""
    state_rows: int
    """Persistent request state rows; row ``state_rows`` is the scratch row."""
    region_stride: int
    """HiSparse logical hot slots per request."""
    query_width: int
    """Maximum decode query rows per request (MTP width)."""

    @property
    def scratch_row(self) -> int:
        return self.state_rows

    @property
    def pool_rows(self) -> int:
        return self.state_rows + 1

    @property
    def attention_width(self) -> int:
        return LIM_TOPK + LIM_TAIL_TOKENS


def resolve_lim_layout(
    *,
    region_stride: int,
    max_model_len: int,
    state_rows: int,
    query_width: int,
    topk: int,
) -> LIMLayout:
    """Validate the HiSparse/model geometry against the LIM kernel contract."""
    if topk != LIM_TOPK:
        raise ValueError(f"HiSparse fused LIM requires index_topk={LIM_TOPK}, got {topk}")
    if not 1 <= query_width <= LIM_MAX_QUERY_ROWS:
        raise ValueError(f"HiSparse fused LIM requires 1-{LIM_MAX_QUERY_ROWS} decode query rows, got {query_width}")
    cache_limit = ((region_stride - LIM_TAIL_TOKENS) // LIM_CACHE_BLOCK_SIZE) * LIM_CACHE_BLOCK_SIZE
    minimum = max(LIM_TOPK, query_width * LIM_TOPK)
    if cache_limit < minimum:
        raise ValueError(
            f"HiSparse device_buffer_size={region_stride} must leave {minimum} LIM cache slots plus a "
            f"{LIM_TAIL_TOKENS}-token tail (at least {minimum + LIM_TAIL_TOKENS} rows)."
        )
    if cache_limit > LIM_MAX_HOT_TOKENS:
        raise ValueError(
            f"HiSparse device_buffer_size={region_stride} exceeds the LIM hot budget {LIM_MAX_HOT_TOKENS}."
        )
    source_capacity = -(-max_model_len // LIM_CACHE_BLOCK_SIZE) * LIM_CACHE_BLOCK_SIZE
    if source_capacity > LIM_MAX_SOURCE_CAPACITY:
        raise ValueError(f"HiSparse fused LIM supports max_model_len<={LIM_MAX_SOURCE_CAPACITY}, got {max_model_len}.")
    if state_rows <= 0:
        raise ValueError("HiSparse fused LIM requires persistent request state rows.")
    return LIMLayout(cache_limit, source_capacity, state_rows, region_stride, query_width)


def fused_lim_disable_reason(
    *,
    topk: int,
    query_width: int,
    n_head: int | None,
    quantized_indexer: bool,
    pcp_enabled: bool,
    c4_indexer: bool = False,
    fp8_indexer: bool = False,
) -> str | None:
    """Return why LIM cannot run for this layer, or ``None`` when it can.

    INT8 (C8) index caches run through the quantized LIM variant. C4 and FP8
    caches have no LIM variant, so they keep the regular HiSparse resolver.
    """
    if topk != LIM_TOPK:
        return f"index_topk={topk} (LIM requires {LIM_TOPK})"
    if not 1 <= query_width <= LIM_MAX_QUERY_ROWS:
        return f"decode query width {query_width} (LIM allows 1-{LIM_MAX_QUERY_ROWS})"
    if n_head not in (32, 64):
        return f"indexer heads {n_head} (LIM requires 32 or 64)"
    if c4_indexer:
        return "the C4 (MXFP4) indexer (no LIM variant; use the regular HiSparse resolver)"
    if quantized_indexer and fp8_indexer:
        return "the FP8 indexer cache (the quantized LIM requires INT8; use the regular HiSparse resolver)"
    if pcp_enabled:
        return "prefill context parallel"
    return None


def lim_request_geometry(
    seq_lens: torch.Tensor, widths: torch.Tensor, cache_limit: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-aligned offloaded prefix, LIM cache budget and the long-row mask.

    Short rows keep ``cache == 0``: LIM scores them densely (state -3) and the
    HiSparse resolver owns their residency.
    """
    prefix = ((seq_lens - widths).clamp_min(0) // LIM_CACHE_BLOCK_SIZE) * LIM_CACHE_BLOCK_SIZE
    long_rows = prefix >= LIM_TOPK
    cache = torch.where(long_rows, prefix.clamp_max(cache_limit), torch.zeros_like(prefix))
    return prefix, cache, long_rows


def lim_request_states(
    long_rows: torch.Tensor,
    cache: torch.Tensor,
    prefix: torch.Tensor,
    pools: torch.Tensor,
    last_cache: torch.Tensor,
    last_prefix: torch.Tensor,
) -> torch.Tensor:
    """LIM request states for this step and advance the per-request history.

    A row is steady when its cache budget is unchanged and the prefix only
    grew; anything else is a first decode that re-fills the identity prefix.
    """
    rows = pools.long()
    ready = (last_cache[rows] == cache) & (last_prefix[rows] <= prefix)
    state = torch.where(
        long_rows,
        torch.where(ready, LIM_STATE_STEADY, LIM_STATE_FIRST_DECODE),
        LIM_STATE_NON_OFFLOAD,
    )
    last_cache.scatter_(0, rows, cache)
    last_prefix.scatter_(0, rows, prefix)
    return state


def lim_pool_entries(request_state_indices: torch.Tensor, scratch_row: int) -> torch.Tensor:
    """Map batch rows to persistent slot-map rows; padding shares the scratch row."""
    return torch.where(request_state_indices >= 0, request_state_indices, scratch_row)


@dataclass
class LIMStepMetadata:
    """Device tensors describing one decode step for LIM and its consumers."""

    count: int
    tokens: int
    query_ends: torch.Tensor
    seq_lens: torch.Tensor
    prefix: torch.Tensor
    cache: torch.Tensor
    state: torch.Tensor
    pools: torch.Tensor
    long_rows: torch.Tensor
    token_requests: torch.Tensor
    token_long: torch.Tensor
    token_visible: torch.Tensor
    token_prefix: torch.Tensor
    resolver_states: torch.Tensor


class LIMWorkspace:
    """Persistent LIM inputs/outputs and their HiSparse physical-row mirrors."""

    def __init__(self, layout: LIMLayout, *, max_rows: int, max_requests: int, device: torch.device) -> None:
        if max_rows <= 0 or max_requests <= 0:
            raise ValueError("HiSparse fused LIM requires positive row and request capacities")
        self.layout = layout
        self.device = device
        int32 = dict(dtype=torch.int32, device=device)
        self.slot_map = torch.full((layout.pool_rows, layout.source_capacity), LIM_INVALID_SLOT, **int32)
        self.topk_src = torch.zeros((max_rows, 1, LIM_TOPK), **int32)
        self.topk_dst = torch.zeros_like(self.topk_src)
        self.topk_misses = torch.zeros(max_rows, **int32)
        self.miss_src = torch.zeros((max_requests, LIM_MISS_CAPACITY), **int32)
        self.miss_dst = torch.zeros_like(self.miss_src)
        self.miss_counts = torch.zeros(max_requests, **int32)
        self.last_prefix = torch.zeros(layout.pool_rows, **int32)
        self.last_cache = torch.full_like(self.last_prefix, -1)
        # Physical-row mirrors consumed by the Host -> Hot gather and attention.
        self.src_physical = torch.zeros((max_rows, LIM_TOPK), **int32)
        self.dst_physical = torch.zeros_like(self.src_physical)
        self.tail_physical = torch.zeros((max_rows, LIM_TAIL_TOKENS), **int32)
        self.physical = torch.zeros((max_rows, layout.attention_width), **int32)
        self.fill_src = torch.zeros((max_requests, layout.cache_limit), **int32)
        self.fill_dst = torch.zeros_like(self.fill_src)
        self.tail_src = torch.zeros((max_requests, LIM_TAIL_TOKENS), **int32)
        self.tail_dst = torch.zeros_like(self.tail_src)
        self.tail_counts = torch.zeros(max_requests, **int32)
        self.request_rows = torch.arange(max_requests, **int32)
        self.query_scale: torch.Tensor | None = None
        self.key_scale: torch.Tensor | None = None

    def reset_rows(self, state_rows: torch.Tensor) -> None:
        """Forget finished requests so their next use is a first decode."""
        rows = state_rows.to(device=self.device, dtype=torch.long)
        rows = rows[(rows >= 0) & (rows < self.layout.state_rows)]
        if rows.numel():
            self.last_cache.index_fill_(0, rows, -1)

    def reset(self) -> None:
        self.last_cache.fill_(-1)
        self.last_prefix.zero_()


def run_lim(
    workspace: LIMWorkspace,
    *,
    weights: torch.Tensor,
    query: torch.Tensor,
    index_cache: torch.Tensor,
    index_block_table: torch.Tensor,
    step: LIMStepMetadata,
    quantized: bool = False,
    query_scale: torch.Tensor | None = None,
    key_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch LIM for this step and return the per-route Top-K source IDs.

    BF16/FP16 caches ignore the two scale inputs, so persistent float32
    placeholders are allocated once. The INT8 (C8) variant folds the real
    per-(token, head) query scale and per-token key scale into its scores;
    callers pass them from the indexer exactly as the Copy-SFA path does.
    """
    tokens, count = step.tokens, step.count
    if quantized:
        if query_scale is None or key_scale is None:
            raise ValueError("quantized LIM requires the indexer query and key dequant scales")
        query_scale_arg = query_scale[:tokens].contiguous()
        key_scale_arg = key_scale.contiguous()
    else:
        if workspace.query_scale is None:
            workspace.query_scale = torch.empty(
                (workspace.topk_src.shape[0], query.shape[1]), dtype=torch.float32, device=query.device
            )
            workspace.key_scale = torch.empty(index_cache.shape[:3], dtype=torch.float32, device=query.device)
        assert workspace.key_scale is not None
        query_scale_arg = workspace.query_scale[:tokens]
        key_scale_arg = workspace.key_scale
    lim_operator(quantized=quantized)(
        weights[:tokens].contiguous(),
        query_scale_arg,
        query[:tokens].contiguous(),
        key_scale_arg,
        index_cache,
        index_block_table[:count].contiguous(),
        step.query_ends,
        step.seq_lens,
        step.prefix,
        step.cache,
        step.state,
        step.pools,
        workspace.slot_map,
        workspace.topk_src[:tokens],
        workspace.topk_dst[:tokens],
        workspace.topk_misses[:tokens],
        workspace.miss_src[:count],
        workspace.miss_dst[:count],
        workspace.miss_counts[:count],
    )
    return workspace.topk_src[:tokens]


def reset_lim_workspaces(runtimes, state_rows: torch.Tensor | None) -> None:
    """Reset LIM request history for Core's recycled state rows (``None`` = all)."""
    seen: set[int] = set()
    for runtime in runtimes:
        group = getattr(runtime, "index_group", None)
        workspace = getattr(group, "_ascend_lim_workspace", None)
        if workspace is None or id(workspace) in seen:
            continue
        seen.add(id(workspace))
        if state_rows is None:
            workspace.reset()
        else:
            workspace.reset_rows(state_rows)
