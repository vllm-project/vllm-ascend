# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the Copy-SFA keyword and mapped-Host view contracts."""

from types import SimpleNamespace

import pytest
import torch

import vllm_ascend.hisparse.fused_ops as fused_ops
from vllm_ascend.hisparse.fused_ops import (
    C8_ROW_BYTES,
    LIM_CACHE_BLOCK_SIZE,
    LIM_TOPK,
    LIM_UNION_ROWS,
    AscendHiSparseFusedOps,
    FusedPlan,
)

_COPY_SFA_KEYS = {
    "query",
    "query_rope",
    "hbm_kv_bytes",
    "dram_kv_bytes",
    "source_block_table",
    "resident_block_table",
    "hot_block_table",
    "actual_seq_lengths_query",
    "actual_seq_lengths_key",
    "is_first_fill",
    "topk_src_ids",
    "topk_dst_slots",
    "topk_miss_counts",
    "copy_src_ids",
    "copy_dst_slots",
    "copy_counts",
    "scale_value",
    "resident_block_null_value",
}

# Two decode tokens for two requests, in the shapes the adapter requires.
_NUM_TOKENS = 2
_NUM_REQUESTS = 2
_QUERY_WIDTHS = {
    "query": (_NUM_TOKENS, 1, 512),
    "query_rope": (_NUM_TOKENS, 1, 64),
    "topk_src_ids": (_NUM_TOKENS, 1, LIM_TOPK),
    "topk_dst_slots": (_NUM_TOKENS, 1, LIM_TOPK),
    "topk_miss_counts": (_NUM_TOKENS,),
    "copy_src_ids": (_NUM_REQUESTS, 1, LIM_UNION_ROWS),
    "copy_dst_slots": (_NUM_REQUESTS, 1, LIM_UNION_ROWS),
    "copy_counts": (_NUM_REQUESTS,),
}


class _Registration:
    """A hashable stand-in for the host pool registration (MappedHostTensor)."""

    def __init__(self, address):
        self.address = address

    def address_of(self, dram):
        return self.address


class _Recorder:
    """Stands in for an operator entry point; records the keyword call."""

    def __init__(self):
        self.calls = []
        self.result = torch.zeros(_NUM_TOKENS, 1, 512)

    def __call__(self, **kwargs):
        for name, shape in _QUERY_WIDTHS.items():
            assert tuple(kwargs[name].shape) == shape, name
        # Packed 656-byte C8 rows on both tiers, with the same page size.
        for name in ("hbm_kv_bytes", "dram_kv_bytes"):
            assert kwargs[name].shape[1:] == (LIM_CACHE_BLOCK_SIZE, 1, C8_ROW_BYTES), name
        self.calls.append(kwargs)
        return self.result


def _make_ops():
    ops = AscendHiSparseFusedOps.__new__(AscendHiSparseFusedOps)
    copy_sfa = _Recorder()
    host_views = []

    def host_view(dram, address):
        host_views.append(address)
        return torch.zeros(dram.shape[0], LIM_CACHE_BLOCK_SIZE, 1, C8_ROW_BYTES, dtype=torch.int8)

    ops._native = SimpleNamespace(
        hisparse_fused_scatter_copy_quant_sparse_flash_attention=copy_sfa,
        hisparse_mapped_host_view=host_view,
    )
    ops.resident_null_block = 0
    ops.topk_src = torch.zeros(_NUM_TOKENS, 1, LIM_TOPK, dtype=torch.int32)
    ops.topk_dst = torch.zeros(_NUM_TOKENS, 1, LIM_TOPK, dtype=torch.int32)
    ops.topk_miss_counts = torch.zeros(_NUM_TOKENS, dtype=torch.int32)
    ops.miss_src = torch.zeros(_NUM_REQUESTS, 1, LIM_UNION_ROWS, dtype=torch.int32)
    ops.miss_dst = torch.zeros(_NUM_REQUESTS, 1, LIM_UNION_ROWS, dtype=torch.int32)
    ops.miss_counts = torch.zeros(_NUM_REQUESTS, dtype=torch.int32)
    ops._host_views = {}
    ops.device = torch.device("cpu")
    return ops, copy_sfa, host_views


def _make_inputs(address: int = 0):
    int32 = torch.int32
    plan = FusedPlan(
        num_decode_tokens=_NUM_TOKENS,
        num_prefill_tokens=0,
        num_decodes=_NUM_REQUESTS,
        block_size=LIM_CACHE_BLOCK_SIZE,
        shared_rows=slice(0, _NUM_TOKENS),
        num_valid_rows=torch.tensor([_NUM_REQUESTS], dtype=int32),
        copy_is_first_fill=torch.zeros(_NUM_REQUESTS, dtype=int32),
        query_ends=torch.arange(1, _NUM_REQUESTS + 1, dtype=int32),
        seq_lens=torch.full((_NUM_REQUESTS,), LIM_CACHE_BLOCK_SIZE, dtype=int32),
        source_table=torch.zeros(_NUM_REQUESTS, 4, dtype=int32),
        resident_table=torch.zeros(_NUM_REQUESTS, 4, dtype=int32),
        hot_table=torch.zeros(_NUM_REQUESTS, 4, dtype=int32),
    )
    # Two 128-token pages of packed C8 rows on the device and in the host pool.
    hot = SimpleNamespace(
        block_size=LIM_CACHE_BLOCK_SIZE,
        attention_cache=torch.zeros(2, LIM_CACHE_BLOCK_SIZE, C8_ROW_BYTES, dtype=torch.int8),
    )
    runtime = SimpleNamespace(
        hot=hot,
        host_cache=torch.zeros(2 * LIM_CACHE_BLOCK_SIZE, C8_ROW_BYTES, dtype=torch.int8),
        cache_ops=SimpleNamespace(host_mapping=_Registration(address)),
    )
    cache = SimpleNamespace(runtime=runtime)
    # Pass the latent and RoPE query views separately on both devices.
    return plan, cache, torch.zeros(_NUM_TOKENS, 1, 512), torch.zeros(_NUM_TOKENS, 1, 64)


def test_copy_sfa_keyword_contract(monkeypatch):
    """The compiled operator receives exactly the documented keyword set."""
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: False)
    ops, recorder, host_views = _make_ops()
    plan, cache, query, query_rope = _make_inputs()
    out = ops.copy_sfa(plan, cache, query, query_rope, 0.125)

    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert set(call) == _COPY_SFA_KEYS
    # The host pool enters as the device-address view of its pinned mapping.
    assert host_views == [0]
    assert call["dram_kv_bytes"].shape == call["hbm_kv_bytes"].shape
    # Values pinned where the glue derives them, not just forwards them.
    assert call["scale_value"] == 0.125
    assert call["resident_block_null_value"] == 0
    assert call["is_first_fill"].tolist() == [0, 0]
    assert out is recorder.result
    assert torch.equal(call["source_block_table"], plan.source_table)
    assert torch.equal(call["resident_block_table"], plan.resident_table)
    assert torch.equal(call["hot_block_table"], plan.hot_table)
    assert torch.equal(call["copy_src_ids"], ops.miss_src[: plan.num_decodes])
    assert torch.equal(call["copy_counts"], ops.miss_counts[: plan.num_decodes])


def test_host_view_serves_each_layer_address(monkeypatch):
    """Layers reach the pool through distinct registrations: every address is
    opened once by its layer's eager forward and then served, including to
    the captured graph (a single-slot cache thrashed across layers and made
    capture fail on the first layer)."""
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: False)
    ops, _, host_views = _make_ops()
    plan_a, cache_a, query, query_rope = _make_inputs(address=0x1000)
    plan_b, cache_b, _, _ = _make_inputs(address=0x2000)

    ops.prepare_host_view(cache_a)
    ops.prepare_host_view(cache_b)
    ops.copy_sfa(plan_a, cache_a, query, query_rope, 0.125)
    ops.copy_sfa(plan_b, cache_b, query, query_rope, 0.125)
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: True)
    ops.copy_sfa(plan_a, cache_a, query, query_rope, 0.125)

    assert host_views == [0x1000, 0x2000]


def test_host_view_unwarmed_address_raises_under_capture(monkeypatch):
    """A device address first seen under capture raises instead of opening:
    the graph would otherwise bake an address no eager forward validated."""
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: True)
    ops, _, _ = _make_ops()
    _, cache, _, _ = _make_inputs(address=0x1000)

    with pytest.raises(RuntimeError, match="graph capture"):
        ops.prepare_host_view(cache)


def test_load_native_names_the_missing_operator(monkeypatch):
    """A namespace without one operator fails with its name, not a KeyError."""
    ops, _, _ = _make_ops()
    ops._native = None
    namespace = SimpleNamespace(
        hisparse_pre_qlih=lambda *args: None,
        hisparse_fused_quant_lightning_indexer_hit=lambda **kwargs: None,
        hisparse_post_qlih=lambda *args: None,
        hisparse_mapped_host_view=lambda host, address: torch.zeros(1),
    )
    monkeypatch.setattr(fused_ops, "_native_namespace", lambda: namespace)
    with pytest.raises(RuntimeError, match="hisparse_fused_scatter_copy_quant_sparse_flash_attention"):
        ops._load_native()


@pytest.mark.parametrize("prefill_owner", [2, -1])
def test_draft_refill_only_invalidates_the_bound_prefill_owner(prefill_owner):
    # A mixed step has one Decode request and a Prefill suffix that may be
    # graph padding. State 0 belongs to an unscheduled request in both cases.
    ops = AscendHiSparseFusedOps(device=torch.device("cpu"), max_num_reqs=3, max_rows=8)
    ops.bind_mtp(torch.tensor([1, 7, 0]))
    ops.topk_dst[1, 0, 0] = 42
    ops.miss_src[0, 0, 0] = 123
    tags = torch.full((3, LIM_TOPK), 9, dtype=torch.int32)
    history = torch.full((3, LIM_TOPK + 3), 5, dtype=torch.int32)
    ops.qlih_fe = SimpleNamespace(tags=tags, projection_state=history, worker=SimpleNamespace(join=lambda: None))
    plan, cache, _, _ = _make_inputs()
    cache.runtime.request_state_indices = torch.tensor([1, prefill_owner, -1])
    cache.runtime.hot.attention_block_stride = LIM_CACHE_BLOCK_SIZE
    cache.runtime.hot_block_table = torch.ones((3, LIM_TOPK // LIM_CACHE_BLOCK_SIZE), dtype=torch.int32)
    cache.block_table = torch.tensor([[2, 2, 2], [3, 3, 3], [5, 0, 7]], dtype=torch.int32)
    cache.source_block_table = cache.host_block_table = torch.ones_like(cache.block_table)
    meta = SimpleNamespace(
        num_reqs=2,
        num_decodes=1,
        num_prefills=1,
        query_start_loc=torch.tensor([0, 2, 8]),
        seq_lens=torch.tensor([256, 384]),
        block_size=LIM_CACHE_BLOCK_SIZE,
    )
    logical = torch.full((8, LIM_TOPK), -1, dtype=torch.int32)
    logical[7, :4] = torch.tensor([5, 130, 266, 180])
    ops.prepare_mtp_reuse(cache, meta, logical, plan)

    assert ops.mtp.slots[0, 0, 0] == 42
    assert ops.miss_src[0, 0, 0] == 123
    assert ops.mtp.inactive.tolist() == [False, prefill_owner < 0, True]
    assert ops.mtp.pending.tolist() == [0, 2 if prefill_owner == 2 else 0, 0]
    for i in range(3):
        assert (tags[i] == (-1 if i == prefill_owner else 9)).all()
        assert (history[i] == (-1 if i == prefill_owner else 5)).all()
    if prefill_owner == 2:
        assert ops.mtp.slots[1, 0, :4].tolist() == [-1, 0, -1, 1]
        assert ops.miss_src[1, 0, :2].tolist() == [130, 180]
