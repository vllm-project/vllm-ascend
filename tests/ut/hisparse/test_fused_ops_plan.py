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

The kernel-call tests replace ``torch.ops.nanovllm_dsa`` with a recording
stand-in and pin what the glue hands the delivered LIM / Copy-SFA kernels:
LIM's miss plan, and Copy-SFA's zero-copy arguments after the host refill.
"""

from types import SimpleNamespace

import pytest
import torch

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


class _HashableNamespace(SimpleNamespace):
    """A namespace usable as a dict key, like the real runtime objects."""

    __hash__ = object.__hash__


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
            (req_id_per_token, torch.full((num_padded_tokens,), num_decodes - 1, dtype=torch.int32))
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
        uses_pcp_sharded_layout=False,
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
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [257])).is_first_fill[0] == 0
    # Core unpins page 0: the request now holds a hot region, gathered whole.
    _offload_page(cache, 0, 0)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [258]))
    assert plan.is_first_fill[0] == 1
    hot_width = cache.runtime.hot_block_table.shape[1]
    assert torch.equal(plan.hot_table[0, :hot_width], cache.runtime.hot_block_table[0])
    assert plan.hot_table.shape[1] == plan.resident_table.shape[1] == plan.source_table.shape[1]
    assert torch.all(plan.hot_table[0, hot_width:] == RESIDENT_NULL_BLOCK)
    assert plan.resident_table[0, 0] == RESIDENT_NULL_BLOCK
    # The next steps see the same region: incremental again.
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [259])).is_first_fill[0] == 0


def test_hot_region_reallocation_fills_again():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    _offload_page(cache, 0, 0)
    ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [257])).is_first_fill[0] == 0
    # Core hands the request a different hot region (or frees and re-admits
    # it): the kernel's page set is stale. The first two pages keep their sum
    # (100 + 101 == 106 + 95), so only a column-by-column comparison sees the
    # new region.
    cache.runtime.hot_block_table[0, :2] = torch.tensor([106, 95], dtype=torch.int32)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [258]))
    assert plan.is_first_fill[0] == 1
    assert plan.hot_table[0, :2].tolist() == [106, 95]


def test_fully_resident_request_publishes_without_budget():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    # No -3 any more: the first LIM call fills from scratch and publishes.
    assert plan.is_first_fill[0] == 1
    assert int(ops._seen_state[0]) == 0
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
    assert int(ops._seen_state[0]) == -1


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
        dummy_batch=False, draft_layer=False, runtime=_HashableNamespace(is_group_leader=False)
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
    assert ops.plan_for_forward(follower, leader, _make_metadata([1], [258])) is None


def test_native_decode_drops_both_hot_bookkeepings(monkeypatch):
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    resets = []
    cache.runtime.reset_hot_state = lambda: resets.append(None)
    context = object()
    monkeypatch.setattr(fused_ops, "get_forward_context", lambda: context)
    ops.plan_for_forward(cache, leader, _make_metadata([1], [256]))
    assert ops.plan_for_forward(cache, leader, _make_metadata([1], [257])).is_first_fill.tolist() == [0]
    # Two layers of the forward fall back to swap_in: Core's resolver rewrote
    # their hot rows, so LIM's history is dropped and the next plan refills
    # from scratch although the region and the sequence did not change. Core's
    # own bookkeeping is dropped once per forward.
    ops.on_native_decode(cache.runtime)
    ops.on_native_decode(cache.runtime)
    assert resets == [None]
    assert ops.plan_for_forward(cache, leader, _make_metadata([1], [258])).is_first_fill.tolist() == [1]
    # The next forward starts from plan_for_forward again, as every layer's
    # forward does, and drops Core's bookkeeping anew when a layer falls back.
    context = object()
    ops.plan_for_forward(cache, leader, _make_metadata([1], [259]))
    ops.on_native_decode(cache.runtime)
    assert resets == [None, None]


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


class _KernelStub:
    """Stands in for ``torch.ops.nanovllm_dsa`` and records what the glue passes."""

    def __init__(self):
        self.lim = None
        self.copy_sfa = None

    def fused_quant_lightning_indexer_manage(self, **kwargs):
        self.lim = kwargs

    def hisparse_fused_copy_sfa_c8(self, **kwargs):
        self.copy_sfa = kwargs


class _FakeStream:
    """A stream that logs the synchronization queued on it."""

    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_stream(self, other):
        self.log.append(f"{self.name}.wait_stream({other.name})")

    def wait_event(self, event):
        self.log.append(f"{self.name}.wait_event({event.name})")

    def __enter__(self):
        self.log.append(f"{self.name}.enter")

    def __exit__(self, *exc):
        self.log.append(f"{self.name}.exit")


class _FakeEvent:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def record(self, stream):
        self.log.append(f"{self.name}.record({stream.name})")


def _make_c8_indexer(heads, scale_dtype=torch.float16):
    """An INT8 C8 Lightning Indexer over two 128-token index blocks."""
    return SimpleNamespace(
        n_head=heads,
        enable_sparse_li_c8=True,
        k_cache=SimpleNamespace(
            kv_cache=[
                torch.zeros(2 * BLOCK, 1, 128, dtype=torch.int8),
                torch.zeros(2 * BLOCK, 1, dtype=scale_dtype),
            ]
        ),
    )


def _use_c8_caches(cache, monkeypatch):
    """C8 hot/host caches, a recording refill and logged streams.

    The host mapping answers with an error: nothing on this path may ask for
    the host pool's device address any more.
    """
    log, gathers = [], []
    cache.runtime.hot.attention_cache = torch.zeros(4, BLOCK, 656, dtype=torch.int8)
    cache.runtime.hot.cache = torch.zeros(4, BLOCK, 656, dtype=torch.int8)
    cache.runtime.host_cache = torch.zeros(2 * BLOCK, 656, dtype=torch.int8)

    def gather(host_cache, hot_cache, source, destination, counts):
        log.append("gather")
        gathers.append((host_cache, hot_cache, source, destination, counts))

    def no_host_address(view):
        raise AssertionError("the fused path must not map the host pool for a kernel")

    cache.runtime.cache_ops = SimpleNamespace(
        host_mapping=SimpleNamespace(address_of=no_host_address),
        hisparse_gather_compact=gather,
    )
    compute, copy = _FakeStream(log, "compute"), _FakeStream(log, "copy")
    cache.runtime.index_group = SimpleNamespace(copy_stream=copy)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute)
    return log, gathers


def _call_lim(ops, cache, leader, scale_dtype=torch.float16):
    plan = ops.plan_for_batch(cache, leader, _make_metadata([2], [256]))
    ops._lim_decode(
        plan,
        cache,
        torch.zeros(2, 4, 128, dtype=torch.int8),
        torch.zeros(2, 4, dtype=torch.bfloat16),
        _make_c8_indexer(4, scale_dtype),
        # Wider than every KV-side table: the pool must follow this width.
        SimpleNamespace(block_table=torch.zeros(ops.max_num_reqs, 20, dtype=torch.int32)),
        # The indexer may hand over an FP32 query scale.
        torch.zeros(2, 4, dtype=torch.float32),
    )
    return plan


def test_long_decode_request_falls_back():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([0, 1], dtype=torch.int32)
    # [15, 1] passes an average-length check, but the first request exceeds
    # LIM's 14 query rows; the plan then falls back to swap_in.
    metadata = _make_metadata([15, 1], [256, 256])
    metadata.max_decode_query_len = 15
    assert ops.plan_for_batch(cache, leader, metadata) is None
    metadata = _make_metadata([14, 1], [256, 256])
    metadata.max_decode_query_len = 14
    assert ops.plan_for_batch(cache, leader, metadata) is not None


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


def test_lim_rejects_non_fp16_key_scales():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops._native = _KernelStub()
    with pytest.raises(ValueError, match="FP16 index key scales"):
        _call_lim(ops, cache, leader, scale_dtype=torch.float32)


def test_copy_sfa_call_passes_the_kernel_contract(monkeypatch):
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    stub = ops._native = _KernelStub()
    log, gathers = _use_c8_caches(cache, monkeypatch)
    ops._stage_events[cache.runtime] = _FakeEvent(log, "refill")
    ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    out = ops.copy_sfa(
        plan,
        cache,
        torch.zeros(1, 8, 512, dtype=torch.bfloat16),
        torch.zeros(1, 8, 64, dtype=torch.bfloat16),
        0.125,
    )
    # The refill is the resolver's own gather over this layer's host and hot
    # caches and the planned rows. It is queued on the copy stream once the
    # compute stream's earlier work (LIM) is done, and awaited by the attention.
    host_cache, hot_cache, source, destination, counts = gathers[0]
    assert host_cache is cache.runtime.host_cache
    assert hot_cache is cache.runtime.hot.cache
    assert source.data_ptr() == ops.stage_src.data_ptr()
    assert destination.data_ptr() == ops.stage_dst.data_ptr()
    assert counts.data_ptr() == ops.stage_counts.data_ptr()
    assert log == [
        "copy.wait_stream(compute)",
        "copy.enter",
        "gather",
        "refill.record(copy)",
        "copy.exit",
        "compute.wait_event(refill)",
    ]
    call = stub.copy_sfa
    # Packed 656-byte C8 rows in the hot cache, and a one-page device stand-in
    # where the host pool used to be: the kernel never reads Host memory.
    assert call["hbm_kv_bytes"].shape == (4, BLOCK, 1, 656)
    assert call["dram_kv_bytes"] is ops.dram_stub
    assert ops.dram_stub.shape == (1, BLOCK, 1, 656)
    assert call["query"].shape == (1, 8, 576)
    assert call["attention_out"] is out
    assert out.shape == (1, 8, 512)
    # The kernel copies nothing: zero miss and copy counts over null lists.
    assert call["topk_miss_counts"].data_ptr() == ops.no_miss.data_ptr()
    assert call["copy_src_ids"].shape == (1, 1, LIM_UNION_ROWS)
    assert call["copy_src_ids"].data_ptr() == call["copy_dst_slots"].data_ptr() == ops.no_copy.data_ptr()
    assert call["copy_counts"].data_ptr() == ops.no_copy_counts.data_ptr()
    assert not call["topk_miss_counts"].any()
    assert not call["copy_counts"].any()
    assert call["scale_value"] == 0.125
    # The kernel takes the Resident null marker separately from LIM's.
    assert call["resident_block_null_value"] == RESIDENT_NULL_BLOCK


def test_refill_plan_maps_lim_miss_list_to_rows():
    ops = _make_ops()
    cache, leader = _make_handles(page_stride=2)
    cache.runtime.request_state_indices[0] = 0
    _offload_page(cache, 0, 0)
    cache.source_block_table[0, :4] = torch.tensor([0, 3, 4, 0], dtype=torch.int32)
    ops._native = _KernelStub()
    # LIM's request-level plan: two listed (source token, hot slot) pairs, a
    # listed token whose source page is null, and a stale tail past the count.
    ops.miss_src[0, 0, :4] = torch.tensor([130, 300, 5, 999_999], dtype=torch.int32)
    ops.miss_dst[0, 0, :4] = torch.tensor([260, 3, 400, 7], dtype=torch.int32)
    ops.miss_counts[0] = 3
    _call_lim(ops, cache, leader)
    # Token 130 is host page 3, row 2, and goes to hot page 102, offset 4: the
    # plan's hot table carries the HMA page stride, the gather wants pages.
    assert ops.stage_src[0, :3].tolist() == [3 * BLOCK + 2, 4 * BLOCK + 44, -1]
    assert ops.stage_dst[0, :3].tolist() == [102 * BLOCK + 4, 100 * BLOCK + 3, -1]
    assert ops.stage_counts[0] == 3
    # A padded request keeps LIM's previous plan; it is unbound, so it is not
    # refilled even though it owns a query row.
    ops.miss_counts[1] = 7
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [256, 0]))
    ops._plan_staging(plan, cache)
    assert ops.stage_counts[1] == 0


def test_kernel_package_is_imported_once(monkeypatch):
    namespace = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "nanovllm_dsa", namespace, raising=False)
    ops = _make_ops()

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(fused_ops.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="kernel package"):
        ops._load_native()

    def registers(name):
        for op_name in ("fused_quant_lightning_indexer_manage", "hisparse_fused_copy_sfa_c8"):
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


def test_draft_forward_falls_back_to_swap_in():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.draft_layer = True
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [256])) is None


def test_dummy_batch_falls_back():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.dummy_batch = True
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [256])) is None
