# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for AscendHiSparseFusedOps plan_for_batch.

The v2 fused LIM takes ``is_first_fill`` instead of the old ``request_state``:
1 when the kernel's per-request history cannot be extended, 0 when it can, and
no "no bookkeeping" state (-3) at all. A request shows its state through its
block tables: an offloaded page is a null ``resident_block_table`` entry and
means the request holds a hot region, whose pages give the hot budget. These
tests pin the content-based readiness checks (first use, hot region
fingerprint, sequence monotonicity), the table alignment (stale hot rows, HMA
page stride, unbound and padded rows, one width for the three tables), the
pool rows and the valid-row count, on CPU, without the fused kernels.

The kernel-call tests replace ``torch.ops._C_ascend`` with a recording
stand-in and pin what the glue hands the compiled LIM / Copy-SFA kernels:
the host pool as a device-address view and LIM's miss plan as the copy lists.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.indexer import INDEXER_SCALE_CACHE_SLOT
from vllm_ascend.hisparse import fused_ops
from vllm_ascend.hisparse.fused_ops import LIM_UNION_ROWS, AscendHiSparseFusedOps

BLOCK = 128
RESIDENT_NULL_BLOCK = 0


def _make_ops(max_num_reqs=8, max_rows=64):
    return AscendHiSparseFusedOps(
        device=torch.device("cpu"),
        max_num_reqs=max_num_reqs,
        max_rows=max_rows,
    )


class _HashableNamespace:
    """Attribute bag usable as a dict key, like the real runtime objects."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


class _Handle(SimpleNamespace):
    """A cache handle that answers to either Core name for the Host page table."""

    @property
    def host_block_table(self):
        return self.source_block_table


def _make_handles(max_num_reqs=8, resident_pages=8, hot_width=6, page_stride=1):
    """A single-handle fake index group: the cache is its own leader.

    ``block_table`` rows start fully resident with non-null page ids; a test
    offloads a page by nulling its entry. ``hot_block_table`` rows are
    pre-filled with plausible stale page ids to mimic what the block-table
    gather leaves behind for requests without a hot region.
    ``page_stride`` is the number of dense HMA pages per block.
    """
    runtime = _HashableNamespace(
        _swap_step=0,
        max_swap_rows=64,
        request_state_indices=torch.full((max_num_reqs,), -1, dtype=torch.int32),
        is_group_leader=True,
        hot_block_table=torch.arange(100, 100 + max_num_reqs * hot_width, dtype=torch.int32).view(
            max_num_reqs, hot_width
        ),
        hot=SimpleNamespace(
            block_size=BLOCK,
            attention_block_stride=page_stride * BLOCK,
            attention_cache=torch.zeros(2, BLOCK, 8, dtype=torch.bfloat16),
        ),
    )
    cache = _Handle(
        dummy_batch=False,
        draft_layer=False,
        block_table=torch.arange(1, max_num_reqs * resident_pages + 1, dtype=torch.int32).view(
            max_num_reqs, resident_pages
        ),
        source_block_table=torch.zeros(max_num_reqs, 16, dtype=torch.int32),
        runtime=runtime,
    )
    return cache, cache


def _offload_page(cache, request_row, page):
    """Core unpins one resident page of a request: its entry becomes null."""
    cache.block_table[request_row, page] = RESIDENT_NULL_BLOCK


def _offload_pages(cache, request_row, count):
    """Core unpins the request's oldest ``count`` pages.

    It unpins every clean page at once when the request gets a hot region,
    so the count is what tells a valid request (16 pages, 2,048 tokens) from
    a short one that LIM cannot take.
    """
    cache.block_table[request_row, :count] = RESIDENT_NULL_BLOCK


def _make_metadata(query_lens, seq_lens, block_size=BLOCK, num_padded_tokens=0):
    """Decode-only metadata, padded the way the model runner does.

    A zero query length marks a padded request: query_start_loc stays
    non-decreasing (its start equals the valid token count) and its sequence
    length is 0. ``num_decode_tokens`` counts the valid tokens, while
    ``req_id_per_token`` spans ``num_padded_tokens`` more rows that map to the
    last request.
    """
    num_decodes = len(query_lens)
    query_start_loc = torch.zeros(num_decodes + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(torch.tensor(query_lens, dtype=torch.int32), 0)
    num_tokens = int(query_start_loc[-1])
    req_id_per_token = torch.repeat_interleave(
        torch.arange(num_decodes, dtype=torch.int32),
        torch.tensor(query_lens, dtype=torch.int32),
    )
    if num_padded_tokens:
        req_id_per_token = torch.cat(
            (
                req_id_per_token,
                torch.full((num_padded_tokens,), num_decodes - 1, dtype=torch.int32),
            )
        )
    return SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decode_tokens=num_tokens,
        num_decodes=num_decodes,
        num_prefills=0,
        num_reqs=num_decodes,
        block_size=block_size,
        req_id_per_token=req_id_per_token,
        query_start_loc=query_start_loc,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        pcp_partitioned=False,
        pcp_has_global_prefill=False,
    )


def test_first_call_fills_from_scratch_and_masks_stale_hot_row():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan is not None
    assert plan.is_first_fill[0] == 1
    assert plan.num_valid_rows.tolist() == [1]
    assert plan.pool_entries.tolist() == [0]
    # Every page is resident: no hot region, so the stale gather row is masked
    # to the null marker (the resident table's) over the whole padded width,
    # i.e. no hot budget.
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)
    # Masking must be out-of-place: the shared input table keeps its ids.
    assert int(cache.runtime.hot_block_table[0, 0]) == 100


def test_steady_state_is_incremental():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [257]))
    assert plan.is_first_fill[0] == 0


def test_sequence_rewind_fills_from_scratch():
    # A recycled state row (new, shorter request) or a preempted request
    # rewinds the sequence: the kernel history belongs to the old request.
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [2000]))
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [100]))
    assert plan.is_first_fill[0] == 1


def test_first_offload_exposes_hot_region_then_settles():
    ops = _make_ops()
    # 40 resident pages, so the request can offload the 16 pages LIM needs.
    cache, leader = _make_handles(resident_pages=40)
    cache.runtime.request_state_indices[0] = 0
    seq = 20 * BLOCK
    ops.plan_for_batch(cache, leader, _make_metadata([1], [seq]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 1])).is_first_fill[0] == 0
    # Core unpins 16 pages: the request now holds a hot region, gathered whole.
    _offload_pages(cache, 0, 16)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 2]))
    assert plan.is_first_fill[0] == 1
    hot_width = cache.runtime.hot_block_table.shape[1]
    assert torch.equal(plan.hot_table[0, :hot_width], cache.runtime.hot_block_table[0])
    assert plan.hot_table.shape[1] == plan.resident_table.shape[1] == plan.source_table.shape[1]
    assert torch.all(plan.hot_table[0, hot_width:] == RESIDENT_NULL_BLOCK)
    assert plan.resident_table[0, :16].tolist() == [RESIDENT_NULL_BLOCK] * 16
    # The next steps see the same region: incremental again.
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 3])).is_first_fill[0] == 0


def test_partial_offload_appends_before_switching_to_ranked_eviction():
    ops = _make_ops()
    cache, leader = _make_handles(resident_pages=300, hot_width=300)
    cache.runtime.request_state_indices[0] = 0
    seq = 300 * BLOCK
    hot_width = cache.runtime.hot_block_table.shape[1]

    _offload_pages(cache, 0, 20)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [seq]))
    exposed = plan.hot_table[0, :hot_width]
    assert exposed[:255].tolist() == cache.runtime.hot_block_table[0, :255].tolist()
    assert torch.all(exposed[255:] == RESIDENT_NULL_BLOCK)
    assert plan.is_first_fill[0] == 1
    _offload_pages(cache, 0, 21)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [seq]))
    assert plan.is_first_fill[0] == 0 and plan.copy_is_first_fill[0] == 1

    # 255 offloaded pages is the largest budget LIM takes.
    _offload_pages(cache, 0, 255)
    exposed = ops.plan_for_batch(cache, leader, _make_metadata([1], [seq])).hot_table[0, :hot_width]
    assert torch.all(exposed[:255] != RESIDENT_NULL_BLOCK)
    assert torch.all(exposed[255:] == RESIDENT_NULL_BLOCK)

    assert ops.is_first_fill[0] == 1

    # 256 offloaded pages: the budget stays at 255 pages.
    _offload_pages(cache, 0, 256)
    exposed = ops.plan_for_batch(cache, leader, _make_metadata([1], [seq])).hot_table[0, :hot_width]
    assert torch.all(exposed[:255] != RESIDENT_NULL_BLOCK)
    assert torch.all(exposed[255:] == RESIDENT_NULL_BLOCK)
    assert ops.is_first_fill[0] == 0 and ops.copy_is_first_fill[0] == 0


def test_hot_region_reallocation_fills_again():
    ops = _make_ops()
    cache, leader = _make_handles(resident_pages=40)
    cache.runtime.request_state_indices[0] = 0
    _offload_pages(cache, 0, 16)
    seq = 20 * BLOCK
    ops.plan_for_batch(cache, leader, _make_metadata([1], [seq]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 1])).is_first_fill[0] == 0
    # Core hands the request a different hot region (or frees and re-admits
    # it): the kernel's page set is stale. The first two pages keep their sum
    # (100 + 101 == 106 + 95), so only a column-by-column comparison sees the
    # new region.
    cache.runtime.hot_block_table[0, :2] = torch.tensor([106, 95], dtype=torch.int32)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 2]))
    assert plan.is_first_fill[0] == 1
    assert plan.hot_table[0, :2].tolist() == [106, 95]


def test_fully_resident_request_publishes_without_budget():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    # No -3 any more: the first LIM call fills from scratch and publishes.
    assert plan.is_first_fill[0] == 1
    assert int(ops._last_offload_pages[0]) == 0
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)
    assert torch.equal(plan.resident_table[0, : cache.block_table.shape[1]], cache.block_table[0])
    assert torch.all(plan.resident_table[0, cache.block_table.shape[1] :] == RESIDENT_NULL_BLOCK)
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [257])).is_first_fill[0] == 0


def test_unbound_row_carries_no_residency():
    ops = _make_ops()
    cache, leader = _make_handles()
    # request_state_indices[0] == -1: before the connector's first bind. The
    # clamped gather would read state row 0's pages; they must be nulled and
    # the pool entry must not be state row 0.
    cache.source_block_table[0, :2] = 3
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan.is_first_fill[0] == 0
    assert plan.num_valid_rows.tolist() == [0]
    assert plan.query_ends.tolist() == [0]
    assert torch.all(plan.resident_table[0] == RESIDENT_NULL_BLOCK)
    assert torch.all(plan.source_table[0] == RESIDENT_NULL_BLOCK)
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)
    assert plan.pool_entries.tolist() == [ops.max_num_reqs]
    assert int(ops._last_offload_pages[0]) == -1


def test_padded_rows_follow_num_valid_rows():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([0, -1], dtype=torch.int32)
    # Graph padding: the second request is unbound. Under FULL graphs it still
    # owns a query row (model_runner._pad_query_start_loc_for_fia), so the
    # query boundaries alone would count it as a request of this forward.
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [256, 0]))
    assert plan.num_valid_rows.tolist() == [1]
    assert plan.query_ends.tolist() == [1, 1]
    assert plan.is_first_fill.tolist() == [1, 0]
    assert plan.pool_entries.tolist() == [0, ops.max_num_reqs]
    assert torch.all(plan.resident_table[1] == RESIDENT_NULL_BLOCK)
    assert torch.all(plan.hot_table[1] == RESIDENT_NULL_BLOCK)


def test_rows_are_independent():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([0, 1], dtype=torch.int32)
    assert ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [256, 256])).is_first_fill.tolist() == [1, 1]
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [257, 257]))
    assert plan.is_first_fill.tolist() == [0, 0]
    assert plan.num_valid_rows.tolist() == [2]
    assert plan.pool_entries.tolist() == [0, 1]
    # Only the second request offloads a page and shows a hot region.
    _offload_page(cache, 1, 1)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [258, 258]))
    assert plan.is_first_fill.tolist() == [0, 1]
    assert int(plan.hot_table[1, 0]) == 100 + 6
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)


def test_plan_is_built_once_per_forward_and_shared_by_followers(monkeypatch):
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    follower = _HashableNamespace(
        dummy_batch=False,
        draft_layer=False,
        runtime=_HashableNamespace(is_group_leader=False),
    )
    context = object()
    monkeypatch.setattr(fused_ops, "get_forward_context", lambda: context)
    # One forward: the leader builds the plan, the follower reuses it, so both
    # see the same first-fill flags.
    plan = ops.plan_for_forward(cache, leader, _make_metadata([1], [256]))
    assert plan.is_first_fill.tolist() == [1]
    assert ops.plan_for_forward(follower, leader, _make_metadata([1], [256])) is plan
    # The next forward is a new context: the plan is rebuilt (incremental now).
    context = object()
    assert ops.plan_for_forward(cache, leader, _make_metadata([1], [257])).is_first_fill.tolist() == [0]
    # A forward whose leader did not run must not reuse the previous plan.
    context = object()
    with pytest.raises(RuntimeError, match="leader plan"):
        ops.plan_for_forward(follower, leader, _make_metadata([1], [258]))


def test_rebind_restarts_the_history_with_identical_page_ids():
    # The preallocated state outlives a cache rebind. The new HBM allocation
    # starts empty, so a history carried over from the old one would pass the
    # readiness checks and report a steady state over that empty cache.
    ops = _make_ops()
    cache, leader = _make_handles(resident_pages=40)
    cache.runtime.request_state_indices[0] = 0
    seq = 20 * BLOCK
    _offload_pages(cache, 0, 16)
    ops.plan_for_batch(cache, leader, _make_metadata([1], [seq]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 1])).is_first_fill[0] == 0
    ops.on_rebind()
    # Same hot page ids, sequence that did not rewind: still a first fill.
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 2]))
    assert plan.is_first_fill[0] == 1
    assert torch.equal(plan.hot_table[0, :6], cache.runtime.hot_block_table[0])
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [seq + 3])).is_first_fill[0] == 0


def test_capture_forwards_derive_rows_from_the_live_state_buffer(monkeypatch):
    ops = _make_ops()
    cache, leader = _make_handles()
    contexts = iter((object(), object(), object(), object()))
    monkeypatch.setattr(fused_ops, "get_forward_context", lambda: next(contexts))
    metadata = _make_metadata([1], [256])
    metadata.hisparse_for_capture = True
    # The capture batch is unbound through the live buffer, not a baked mask:
    # request_state_indices is allocated all -1 and the connector first writes
    # it on a real step, so the recorded kernels see zero valid rows without
    # doing work or touching LIM's history.
    plan = ops.plan_for_forward(cache, leader, metadata)
    assert plan is not None
    assert plan.num_valid_rows.tolist() == [0]
    assert ops.pool_entries[:1].tolist() == [ops.max_num_reqs]
    assert ops._last_offload_pages[:-1].tolist() == [-1] * ops.max_num_reqs
    # A bound row stays valid under the capture flag: an op baked at capture
    # time (zeros_like) replays forever and would null every real decode.
    cache.runtime.request_state_indices[0] = 0
    bound = ops.plan_for_forward(cache, leader, metadata)
    assert bound.num_valid_rows.tolist() == [1]
    # First fill for the newly bound row; the next call is incremental.
    assert bound.is_first_fill.tolist() == [1]
    assert ops.plan_for_forward(cache, leader, metadata).is_first_fill.tolist() == [0]


def test_hma_page_stride_scales_device_tables():
    # Two dense pages per block: resident and hot ids address the dense alias,
    # the host source table keeps raw block ids.
    ops = _make_ops()
    cache, leader = _make_handles(page_stride=2)
    cache.runtime.request_state_indices[0] = 0
    cache.block_table[0] = torch.tensor([0, 5, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    cache.source_block_table[0, :2] = torch.tensor([3, 4], dtype=torch.int32)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan.resident_table[0, :4].tolist() == [RESIDENT_NULL_BLOCK, 10, 0, 0]
    assert plan.source_table[0, :2].tolist() == [3, 4]
    assert int(plan.hot_table[0, 0]) == (100 + 0) * 2


@pytest.mark.parametrize(
    "stride_rows,dtype", [(544, torch.float8_e4m3fn), (560, torch.int8), (576, torch.float8_e4m3fn)]
)
def test_copy_sfa_uses_physical_layer_stride_once(stride_rows, dtype):
    ops = _make_ops()
    cache, leader = _make_handles()
    _use_c8_caches(cache)
    ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16)
    ops._native = _KernelStub()
    cache.runtime.request_state_indices[0] = 0
    cache.runtime.hot_block_table[0, 0] = 1
    cache.block_table[0, :2] = torch.tensor([0, 2])
    slab = torch.zeros(4, stride_rows, 656, dtype=torch.int8)
    cache.runtime.hot.attention_block_stride = stride_rows
    cache.runtime.hot.attention_cache = slab[:, BLOCK : 2 * BLOCK].view(dtype)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([4], [256]))
    ops.copy_sfa(plan, cache, torch.zeros(4, 8, 512, dtype=torch.bfloat16), torch.zeros(4, 8, 64), 0.125)
    call = ops._native.copy_sfa
    view = call["hbm_kv_bytes"]
    assert view[call["hot_block_table"][0, 0], 0].data_ptr() == slab[1, BLOCK].data_ptr()
    assert view[call["resident_block_table"][0, 1], -1].data_ptr() == slab[2, 2 * BLOCK - 1].data_ptr()


class _KernelStub:
    """Stands in for ``torch.ops._C_ascend`` and records what the glue passes."""

    def __init__(self):
        # The keyword call of the operator that ran, empty until one did.
        self.lim: dict[str, Any] = {}
        self.copy_sfa: dict[str, Any] = {}
        self.host_views: list[tuple[torch.Tensor, int, torch.device]] = []
        self.host_tensor = torch.empty(0, dtype=torch.int8)

    def hisparse_fused_quant_lightning_indexer_manage(self, **kwargs):
        self.lim = kwargs

    def hisparse_c8_host_view(self, host, address, device):
        self.host_views.append((host, address, device))
        return self.host_tensor

    def hisparse_fused_scatter_copy_quant_sparse_flash_attention(self, **kwargs):
        self.copy_sfa = kwargs
        self.consumed_counts = kwargs["copy_counts"].clone()


def _make_c8_indexer(heads=32, key_dtype=torch.int8, scale_dtype=None, scale_page_padding=0, scale_pages=None):
    """A C8 Lightning Indexer over two 128-token blocks.

    ``key_dtype`` picks the pair the kernel takes: INT8 keys with FP16 scales
    (A3), or FP8 E4M3FN keys with FP32 scales (A5). ``scale_dtype`` overrides
    the scale half of that pair. The scale cache is the 4-D view
    ``_quantized_indexer_views`` hands out, ``[blocks, 128, 1, 1]``, optionally
    with ``scale_page_padding`` unused elements between two pages.
    ``scale_pages`` gives the scale cache a different number of pages than
    the keys.
    """
    if scale_dtype is None:
        scale_dtype = torch.float16 if key_dtype == torch.int8 else torch.float32
    pages = 2
    if scale_page_padding:
        scale = torch.zeros(pages, BLOCK + scale_page_padding, 1, 1, dtype=scale_dtype)[:, :BLOCK]
    else:
        scale = torch.zeros(scale_pages or pages, BLOCK, 1, 1, dtype=scale_dtype)
    return SimpleNamespace(
        n_head=heads,
        enable_sparse_li_c8=True,
        k_cache=SimpleNamespace(
            kv_cache=[
                torch.zeros(pages * BLOCK, 1, 128, dtype=key_dtype),
                scale,
            ]
        ),
    )


def _call_lim(ops, cache, leader, weights=None, **indexer_args):
    """Run LIM once for one request that owns two query rows."""
    heads = indexer_args.pop("heads", 32)
    key_dtype = indexer_args.get("key_dtype", torch.int8)
    query_dtype = indexer_args.pop("query_dtype", key_dtype)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([2], [256]))
    indexer = _make_c8_indexer(heads=heads, **indexer_args)
    ops._lim_decode(
        plan,
        cache,
        torch.zeros(2, heads, 128, dtype=query_dtype),
        weights if weights is not None else torch.zeros(2, heads, dtype=torch.bfloat16),
        indexer,
        # Wider than every KV-side table: the pool must follow this width.
        SimpleNamespace(block_table=torch.zeros(ops.max_num_reqs, 20, dtype=torch.int32)),
        # The indexer may hand over the query scale in another dtype.
        torch.zeros(2, heads),
    )
    return plan, indexer


def _use_c8_caches(cache):
    """C8 hot/host caches and a host mapping that reports real addresses."""
    cache.runtime.hot.attention_cache = torch.zeros(4, BLOCK, 656, dtype=torch.int8)
    cache.runtime.host_cache = torch.zeros(2 * BLOCK, 656, dtype=torch.int8)
    cache.runtime.cache_ops = SimpleNamespace(host_mapping=_HashableNamespace(address_of=lambda view: view.data_ptr()))


def test_long_decode_request_is_rejected():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([0, 1], dtype=torch.int32)
    # [15, 1] passes an average-length check, but the first request exceeds
    # LIM's 14 query rows; the plan must be rejected.
    metadata = _make_metadata([15, 1], [256, 256])
    metadata.max_decode_query_len = 15
    with pytest.raises(RuntimeError, match="longest=15"):
        ops.plan_for_batch(cache, leader, metadata)
    metadata = _make_metadata([14, 1], [256, 256])
    metadata.max_decode_query_len = 14
    assert ops.plan_for_batch(cache, leader, metadata) is not None


def test_partitioned_prefill_rejects_fused_decode():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    metadata = _make_metadata([1], [256])
    metadata.pcp_partitioned = True
    with pytest.raises(RuntimeError, match="PCP layout"):
        ops.plan_for_batch(cache, leader, metadata)


def test_payload_is_allocated_once_and_keeps_the_activation_dtype():
    ops = _make_ops()
    # The KV dtype primes the buffer so the memory is profiled.
    ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.int8)
    assert ops.copy_out.dtype == torch.int8
    switched = ops._ensure_payload(torch.bfloat16)
    # Every layer's lookup primes again with the KV dtype: it must not undo the
    # activation dtype the first Copy-SFA call switched to.
    ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.int8)
    assert ops.copy_out is switched


def test_reserved_pool_is_replaced_only_before_the_first_lim_call():
    ops = _make_ops()
    ops.reserve_pool(4)
    reserved = ops.cache_slots
    assert reserved.shape == (ops.max_num_reqs + 1, 4 * BLOCK)
    # The index table is wider than reserved: the first LIM call replaces the
    # pool. Afterwards its address is baked into captured graphs.
    ops._native = _KernelStub()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    _call_lim(ops, cache, leader)
    assert ops.cache_slots is not reserved
    assert ops.cache_slots.shape == (ops.max_num_reqs + 1, 20 * BLOCK)
    with pytest.raises(RuntimeError, match="width changed"):
        ops._pool(4)


def test_lim_call_passes_the_kernel_contract():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    stub = ops._native = _KernelStub()
    _call_lim(ops, cache, leader)
    call = stub.lim
    assert call["resident_hot_block_null_value"] == RESIDENT_NULL_BLOCK
    assert call["kv_block_size"] == BLOCK
    # 32 index heads, INT8 keys: FP16 scales on both sides.
    assert call["query"].shape == (2, 32, 128)
    assert call["query"].dtype == torch.int8
    assert call["index_weights"].shape == (2, 32)
    assert call["query_dequant_scale"].dtype == torch.float16
    assert call["index_key_dequant_scale"].dtype == torch.float16
    assert call["index_key_dequant_scale"].shape == (2, BLOCK, 1)
    # LIM writes the union lists two-dimensional, out of the [B, 1, 32768] buffer.
    assert call["miss_src_ids"].shape == (1, LIM_UNION_ROWS)
    assert call["miss_dst_slots"].shape == (1, LIM_UNION_ROWS)
    assert call["miss_src_ids"].data_ptr() == ops.miss_src.data_ptr()
    # One row per state row plus the scratch row; one entry per source token of
    # the index table's extent, all holding the kernel's empty entry (INT32_MIN).
    assert call["cache_slots_pool"] is ops.cache_slots
    assert ops.cache_slots.shape == (ops.max_num_reqs + 1, 20 * BLOCK)
    assert int(ops.cache_slots[0, 0]) == -(2**31)


def test_lim_scale_dtype_follows_the_index_key_dtype():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    stub = ops._native = _KernelStub()
    # The FP8 E4M3FN indexer (A5) stores FP32 scales; the query scale is cast
    # to match instead of being forced to FP16.
    _call_lim(ops, cache, leader, key_dtype=torch.float8_e4m3fn)
    call = stub.lim
    assert call["query"].dtype == torch.float8_e4m3fn
    assert call["index_key_dequant_scale"].dtype == torch.float32
    assert call["query_dequant_scale"].dtype == torch.float32
    # A dtype that does not go with the keys is rejected before the launch.
    with pytest.raises(ValueError, match="float16 index key scales for torch.int8 index keys"):
        _call_lim(ops, cache, leader, scale_dtype=torch.float32)
    with pytest.raises(ValueError, match="torch.float8_e4m3fn query for torch.float8_e4m3fn"):
        _call_lim(ops, cache, leader, key_dtype=torch.float8_e4m3fn, query_dtype=torch.int8)


def test_lim_passes_the_index_key_scale_view_without_copying():
    # The scale cache is dense inside a page and padded between pages. The
    # kernel reads that page stride itself, so the view goes in as it is; a
    # contiguous() here would copy the whole pool on every call.
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    stub = ops._native = _KernelStub()
    _, indexer = _call_lim(ops, cache, leader, scale_page_padding=64)
    scale = indexer.k_cache.kv_cache[INDEXER_SCALE_CACHE_SLOT].squeeze(2)
    passed = stub.lim["index_key_dequant_scale"]
    assert not scale.is_contiguous()
    assert passed.data_ptr() == scale.data_ptr()
    assert passed.stride() == scale.stride()


def test_lim_rejects_inputs_the_kernel_cannot_take():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops._native = _KernelStub()
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    # Wider than every KV-side table: the pool must follow this width.
    metadata = SimpleNamespace(block_table=torch.zeros(ops.max_num_reqs, 20, dtype=torch.int32))
    query = torch.zeros(1, 32, 128, dtype=torch.int8)
    weights = torch.zeros(1, 32, dtype=torch.bfloat16)
    # assert statements disappear under python -O; the wrapper raises instead.
    with pytest.raises(ValueError, match="query dequant scale"):
        ops._lim_decode(plan, cache, query, weights, _make_c8_indexer(), metadata, None)
    with pytest.raises(ValueError, match="32 or 64 index heads"):
        ops._lim_decode(
            plan,
            cache,
            torch.zeros(1, 4, 128, dtype=torch.int8),
            torch.zeros(1, 4, dtype=torch.bfloat16),
            _make_c8_indexer(heads=4),
            metadata,
            torch.zeros(1, 4),
        )
    # The scale cache goes in as a view, so only this check keeps it aligned
    # with the key cache.
    with pytest.raises(ValueError, match="index key scales of shape"):
        ops._lim_decode(plan, cache, query, weights, _make_c8_indexer(scale_pages=1), metadata, torch.zeros(1, 32))


def _ready_for_copy_sfa():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    stub = ops._native = _KernelStub()
    _use_c8_caches(cache)
    ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    query = torch.zeros(1, 8, 512, dtype=torch.bfloat16)
    query_rope = torch.zeros(1, 8, 64, dtype=torch.bfloat16)
    return ops, cache, stub, plan, query, query_rope


def test_copy_sfa_call_passes_the_kernel_contract():
    ops, cache, stub, plan, query, query_rope = _ready_for_copy_sfa()
    # LIM reports three misses for the request.
    ops.miss_counts[0] = 3
    out = ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    # The host pool goes to the kernel as a device-address view of its mapping.
    host, address, device = stub.host_views[0]
    assert host.shape == (2, BLOCK, 1, 656)
    assert address == cache.runtime.host_cache.data_ptr()
    assert device == out.device
    call = stub.copy_sfa
    # Packed 656-byte C8 rows on both tiers.
    assert call["hbm_kv_bytes"].shape == (4, BLOCK, 1, 656)
    assert call["dram_kv_bytes"] is stub.host_tensor
    assert call["query"].shape == (1, 8, 576)
    assert call["attention_out"] is out
    assert out.shape == (1, 8, 512)
    # The kernel consumes LIM's real plan, with a non-zero count.
    assert call["topk_src_ids"].data_ptr() == ops.topk_src.data_ptr()
    assert call["topk_dst_slots"].data_ptr() == ops.topk_dst.data_ptr()
    assert call["topk_miss_counts"].data_ptr() == ops.topk_miss_counts.data_ptr()
    assert call["copy_src_ids"].shape == (1, 1, LIM_UNION_ROWS)
    assert call["copy_src_ids"].data_ptr() == ops.miss_src.data_ptr()
    assert call["copy_dst_slots"].data_ptr() == ops.miss_dst.data_ptr()
    assert call["copy_counts"].data_ptr() == ops.miss_counts.data_ptr()
    assert call["copy_counts"].tolist() == [3]
    assert call["scale_value"] == 0.125
    # The kernel takes the Resident null marker separately from LIM's.
    assert call["resident_block_null_value"] == RESIDENT_NULL_BLOCK


def test_copy_sfa_requires_the_query_rope():
    ops, cache, stub, plan, query, query_rope = _ready_for_copy_sfa()
    # assert statements disappear under python -O; the wrapper raises instead.
    with pytest.raises(ValueError, match="RoPE part of the query"):
        ops.copy_sfa(plan, cache, query, None, 0.125)
    assert stub.copy_sfa == {}


def test_host_view_is_cached_per_registration_address_and_size(monkeypatch):
    ops, cache, stub, plan, query, query_rope = _ready_for_copy_sfa()
    mapping = cache.runtime.cache_ops.host_mapping
    ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    address = cache.runtime.host_cache.data_ptr()
    assert [entry[1] for entry in stub.host_views] == [address]
    # The same pool serves every later call without another open, so the
    # kernels bind one tensor per address across capture and replay.
    ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    ops.prepare_host_view(cache)
    assert len(stub.host_views) == 1

    # A registration that moved to another address opens a new view: the
    # kernels must never read through a stale device address.
    cache.runtime.cache_ops.host_mapping = _HashableNamespace(address_of=lambda view: view.data_ptr() + 1)
    ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    assert [entry[1] for entry in stub.host_views] == [address, address + 1]

    # A pool of another size on a reused address is a different view: the old
    # one carries the old geometry.
    backing = torch.zeros(4 * BLOCK, 656, dtype=torch.int8)
    cache.runtime.cache_ops.host_mapping = mapping
    cache.runtime.host_cache = backing[: 2 * BLOCK]
    ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    cache.runtime.host_cache = backing
    ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    assert [entry[1] for entry in stub.host_views][-2:] == [backing.data_ptr(), backing.data_ptr()]

    # A captured forward raises instead of opening: the graph already holds
    # the previous address, and replaying it against a moved mapping would
    # read freed memory.
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: True)
    cache.runtime.cache_ops.host_mapping = _HashableNamespace(address_of=lambda view: view.data_ptr() + 2)
    with pytest.raises(RuntimeError, match="was not opened before graph capture"):
        ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: False)

    # An open that raises is an error, never a silent fallback.
    cache.runtime.cache_ops.host_mapping = _HashableNamespace(address_of=lambda view: view.data_ptr() + 3)
    opened = len(stub.host_views)
    record = stub.hisparse_c8_host_view
    monkeypatch.setattr(stub, "hisparse_c8_host_view", _failing_open)
    with pytest.raises(RuntimeError, match="simulated failure"):
        ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    assert len(stub.host_views) == opened

    # A new binding retires the old views together with the history.
    monkeypatch.setattr(stub, "hisparse_c8_host_view", record)
    cache.runtime.cache_ops.host_mapping = mapping
    cache.runtime.host_cache = backing[: 2 * BLOCK]
    ops.on_rebind()
    assert ops._host_views == {}
    assert int(ops._last_offload_pages[0]) == -1
    ops.copy_sfa(plan, cache, query, query_rope, 0.125)
    assert len(stub.host_views) == opened + 1


def _failing_open(host, address, device):
    raise RuntimeError("simulated failure opening the host mapping")


def test_kernel_package_is_imported_once(monkeypatch):
    namespace = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "_C_ascend", namespace, raising=False)
    ops = _make_ops()

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(fused_ops.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="compiled vllm-ascend kernels"):
        ops._load_native()

    def registers(name):
        for op_name in (
            "hisparse_fused_quant_lightning_indexer_manage",
            "hisparse_fused_scatter_copy_quant_sparse_flash_attention",
            "hisparse_c8_host_view",
        ):
            setattr(namespace, op_name, lambda **kwargs: None)

    monkeypatch.setattr(fused_ops.importlib, "import_module", registers)
    assert ops._load_native() is namespace


def test_block_table_width_is_fixed_after_binding():
    ops = _make_ops()
    cache, leader = _make_handles()
    ops.bind_block_tables(cache.block_table.shape[1], cache.source_block_table.shape[1], 6)
    cache.source_block_table = torch.zeros(8, 20, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="block table width changed"):
        ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))


@pytest.mark.parametrize(("flag", "reason"), [("draft_layer", "TopK binding"), ("dummy_batch", "dummy cache")])
def test_decode_never_uses_resolver_as_fallback(flag, reason):
    ops = _make_ops()
    cache, leader = _make_handles()
    setattr(cache, flag, True)
    with pytest.raises(RuntimeError, match=reason):
        ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))


def _draft_ops(last_rows):
    ops = _make_ops()
    cache, _ = _make_handles(hot_width=16)
    cache.index_group_caches = [cache]
    cache.draft_layer = True
    cache.runtime.request_state_indices[:2] = torch.tensor([3, 1])
    _use_c8_caches(cache)
    ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16)
    ops._native = _KernelStub()
    ops.bind_mtp(last_rows)
    return ops, cache


def _draft_copy(ops, cache, metadata, compact):
    plan = ops.plan_for_batch(cache, cache, metadata, reuse_topk=True)
    assert plan.reuse_topk
    ops.copy_sfa(
        plan,
        cache,
        torch.zeros(2, 8, 512, dtype=torch.bfloat16),
        torch.zeros(2, 8, 64),
        0.125,
        logical_topk=compact,
    )
    return ops._native.copy_sfa


def test_mtp3_reuses_accepted_rows_without_advancing_lim_history():
    last_rows = torch.tensor([1, 6], dtype=torch.int32)
    ops, cache = _draft_ops(last_rows)
    cache.block_table[[3, 1], 0] = RESIDENT_NULL_BLOCK
    meta = _make_metadata([4, 4], [256, 512])
    for accepted in ([1, 6], [3, 4]):
        # The same captured tensor addresses see different rejection counts.
        last_rows.copy_(torch.tensor(accepted))
        plan = ops.plan_for_batch(cache, cache, meta)
        assert not plan.reuse_topk
        ops.topk_src[:8, 0, 0] = torch.arange(8)
        ops.topk_dst[:8, 0, 0] = torch.arange(8) + 20
        ops.topk_miss_counts[:8].fill_(1)
        ops.miss_counts[:2].fill_(1)
        ops.prepare_mtp_reuse(cache, meta, ops.topk_src[:8, 0], plan)
        compact = ops.topk_src[last_rows.long(), 0]
        history = ops._last_seq.clone()
        for step in (1, 2):
            copy_args = _draft_copy(ops, cache, _make_metadata([1, 1], [256 + step, 512 + step]), compact)
            assert copy_args["topk_src_ids"][:, 0, 0].tolist() == accepted
            assert copy_args["topk_dst_slots"][:, 0, 0].tolist() == [i + 20 for i in accepted]
            assert ops._native.consumed_counts.tolist() == [0, 0]
            assert copy_args["topk_miss_counts"].tolist() == [0, 0]
            assert torch.equal(ops._last_seq, history)


@pytest.mark.parametrize("mixed", [False, True])
def test_mtp3_prefill_copies_only_cold_topk_once(mixed):
    last_rows = torch.tensor([1, 7])
    ops, cache = _draft_ops(last_rows)
    cache.block_table[1, 1] = RESIDENT_NULL_BLOCK
    cache.source_block_table[1, 1] = 17
    cache.runtime.hot.attention_block_stride = BLOCK * 2
    meta = _make_metadata([3, 5], [256, 384])
    meta.num_decodes = int(mixed)
    meta.num_decode_tokens = 3 if mixed else 0
    meta.num_prefills = 2 - meta.num_decodes
    logical = torch.full_like(ops.topk_src[:8, 0], -1)
    logical[1, 0] = 4
    logical[7, :4] = torch.tensor([5, 130, 266, 180])
    ops.topk_dst[1, 0, 0] = 42
    ops.miss_src[0, 0, 0] = 123
    ops._last_offload_pages.fill_(99)
    plan = ops.plan_for_batch(cache, cache, meta)
    ops.prepare_mtp_reuse(cache, meta, logical, plan)
    if mixed:
        assert ops.miss_src[0, 0, 0] == 123  # Step 0's LIM copy list is still live.
    for step in (1, 2):
        args = _draft_copy(ops, cache, _make_metadata([1, 1], [256 + step, 384 + step]), logical[last_rows])
        assert args["topk_dst_slots"][0, 0, 0] == (42 if mixed else -1)
        assert args["topk_dst_slots"][1, 0, :5].tolist() == [-1, 0, -1, 1, -1]
        assert args["source_block_table"][1, 1] == 17
        assert args["resident_block_table"][1, :2].tolist() == [18, 0]
        assert args["hot_block_table"][1, 0] == 232
        assert args["copy_src_ids"][1, 0, :2].tolist() == [130, 180]
        assert args["copy_dst_slots"][1, 0, :2].tolist() == [0, 1]
        assert ops._native.consumed_counts.tolist() == [0, 2 if step == 1 else 0]
        assert args["is_first_fill"][1] == 1
    assert ops._last_offload_pages[1] == -1


def test_mtp3_reuse_masks_stale_rows_when_draft_bucket_is_larger():
    # A smaller step-0 batch must not expose the previous request's slots
    # when a different graph bucket pads the subsequent draft steps.
    ops, cache = _draft_ops(torch.tensor([0, 1]))
    compact = torch.full_like(ops.topk_src[:2, 0], -1)
    compact[:, 0] = torch.tensor([9, 19])
    for count in (2, 1):
        meta = _make_metadata([1] * count, [256] * count)
        plan = ops.plan_for_batch(cache, cache, meta)
        ops.prepare_mtp_reuse(cache, meta, compact[:count], plan)
        padded = _make_metadata([1, 1], [257, 257])
        args = _draft_copy(ops, cache, padded, compact)
        assert args["topk_src_ids"][:, 0, 0].tolist() == [9, 19 if count == 2 else -1]
        assert compact[1, 0] == 19


@pytest.mark.parametrize("a5,step", [(True, 1), (True, 2), (False, 1)])
def test_lim_preserves_row_strided_weight_view_only_on_a5(a5, step):
    ops = _make_ops()
    cache, leader = _make_handles()
    stub = ops._native = _KernelStub()
    weights = torch.arange(384).reshape(2, 192).bfloat16()[:, 128 : 128 + 32 * step : step]
    with patch("vllm_ascend.hisparse.fused_ops.is_950", return_value=a5):
        _call_lim(ops, cache, leader, weights=weights)
    actual = stub.lim["index_weights"]
    torch.testing.assert_close(actual, weights)
    if a5 and step == 1:
        assert actual.data_ptr() == weights.data_ptr() and actual.stride() == weights.stride()
    else:
        assert actual.is_contiguous()


@pytest.mark.parametrize("a5,feature_step", [(True, 1), (True, 2), (False, 1)])
def test_copy_sfa_split_query_preserves_head_and_token_strides(a5, feature_step):
    ops = _make_ops()
    cache, leader = _make_handles()
    _use_c8_caches(cache)
    cache.runtime.request_state_indices[0] = 0
    ops.configure_payload(num_heads=64, kv_lora_rank=512, qk_rope_head_dim=64)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([2], [256]))
    native = ops._native = _KernelStub()
    record = native.hisparse_fused_scatter_copy_quant_sparse_flash_attention
    op = Mock(side_effect=record)
    op.split_query.side_effect = record
    native.hisparse_fused_scatter_copy_quant_sparse_flash_attention = op
    q = torch.randn(2, 64, 544, dtype=torch.bfloat16)[:, :, 16:528]
    rope = torch.randn(64, 2, 128, dtype=q.dtype).transpose(0, 1)[:, :, : 64 * feature_step : feature_step]
    with patch("vllm_ascend.hisparse.fused_ops.is_950", return_value=a5):
        ops.copy_sfa(plan, cache, q, rope, 0.125)
    call = native.copy_sfa
    if a5 and feature_step == 1:
        for key, tensor in (("query", q), ("query_rope", rope)):
            assert call[key].data_ptr() == tensor.data_ptr()
            assert call[key].stride() == tensor.stride()
    else:
        assert "query_rope" not in call
        torch.testing.assert_close(call["query"], torch.cat((q, rope), dim=-1))
