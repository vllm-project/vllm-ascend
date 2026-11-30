# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the HiSparse fused LightningIndexer manage (LIM) adapter."""

import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.hisparse import lim_ops
from vllm_ascend.hisparse.lim_ops import (
    LIM_CACHE_BLOCK_SIZE,
    LIM_INVALID_SLOT,
    LIM_STATE_FIRST_DECODE,
    LIM_STATE_NON_OFFLOAD,
    LIM_STATE_STEADY,
    LIM_TAIL_TOKENS,
    LIM_TOPK,
    LIMWorkspace,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LIM_HEADER = REPO_ROOT / "csrc" / "attention" / "fused_lightning_indexer_manage" / "op_kernel"
LIM_CONSTANTS = LIM_HEADER / "fused_lightning_indexer_manage_constants.h"
LIM_UNION = LIM_HEADER / "fused_lightning_indexer_manage_union.h"
# The INT8 (C8) variant shares the layout/states/outputs; its bounds must match too.
LIM_QUANT_CONSTANTS = (
    REPO_ROOT
    / "csrc"
    / "attention"
    / "fused_quant_lightning_indexer_manage"
    / "op_kernel"
    / "fused_quant_lightning_indexer_manage_constants.h"
)


@pytest.fixture
def layout():
    # HiSparse default for MTP1: (1 + 1) * 2048 hot rows per request.
    return lim_ops.resolve_lim_layout(
        region_stride=2 * LIM_TOPK,
        max_model_len=131_072,
        state_rows=8,
        query_width=1,
        topk=LIM_TOPK,
    )


@dataclass
class _Group:
    _ascend_lim_workspace: object


def test_layout_reserves_tail_after_cache_limit(layout):
    assert layout.cache_limit == 2 * LIM_TOPK - LIM_TAIL_TOKENS
    assert layout.cache_limit % LIM_CACHE_BLOCK_SIZE == 0
    assert layout.scratch_row == 8
    assert layout.pool_rows == 9
    assert layout.attention_width == LIM_TOPK + LIM_TAIL_TOKENS
    assert layout.source_capacity == 131_072


def test_layout_rejects_geometry_the_kernel_cannot_run():
    with pytest.raises(ValueError, match="index_topk"):
        lim_ops.resolve_lim_layout(region_stride=8192, max_model_len=4096, state_rows=4, query_width=1, topk=1024)
    with pytest.raises(ValueError, match="query rows"):
        lim_ops.resolve_lim_layout(region_stride=8192, max_model_len=4096, state_rows=4, query_width=15, topk=LIM_TOPK)
    # MTP3 needs 3 * 2048 cache slots plus the tail ring.
    with pytest.raises(ValueError, match="tail"):
        lim_ops.resolve_lim_layout(
            region_stride=3 * LIM_TOPK, max_model_len=4096, state_rows=4, query_width=3, topk=LIM_TOPK
        )
    with pytest.raises(ValueError, match="max_model_len"):
        lim_ops.resolve_lim_layout(
            region_stride=8192,
            max_model_len=(1 << 21) + 1,
            state_rows=4,
            query_width=1,
            topk=LIM_TOPK,
        )
    with pytest.raises(ValueError, match="state rows"):
        lim_ops.resolve_lim_layout(region_stride=8192, max_model_len=4096, state_rows=0, query_width=1, topk=LIM_TOPK)


def test_disable_reason_covers_kernel_contract():
    common = dict(query_width=1, n_head=64, quantized_indexer=False, pcp_enabled=False)
    assert lim_ops.fused_lim_disable_reason(topk=LIM_TOPK, **common) is None
    assert "index_topk" in lim_ops.fused_lim_disable_reason(topk=1024, **common)
    assert "query width" in lim_ops.fused_lim_disable_reason(topk=LIM_TOPK, **{**common, "query_width": 16})
    assert "heads" in lim_ops.fused_lim_disable_reason(topk=LIM_TOPK, **{**common, "n_head": 16})
    # INT8 (C8) caches run the quantized LIM variant; C4 and FP8 have none.
    assert lim_ops.fused_lim_disable_reason(topk=LIM_TOPK, **{**common, "quantized_indexer": True}) is None
    assert "C4" in lim_ops.fused_lim_disable_reason(topk=LIM_TOPK, **{**common, "c4_indexer": True})
    assert "FP8" in lim_ops.fused_lim_disable_reason(
        topk=LIM_TOPK, **{**common, "quantized_indexer": True, "fp8_indexer": True}
    )
    assert (
        lim_ops.fused_lim_disable_reason(topk=LIM_TOPK, **{**common, "quantized_indexer": False, "fp8_indexer": True})
        is None
    )
    assert "context parallel" in lim_ops.fused_lim_disable_reason(topk=LIM_TOPK, **{**common, "pcp_enabled": True})


def test_short_rows_stay_dense_and_long_rows_advance_through_first_decode(layout):
    cache_limit = layout.cache_limit
    # Request 0: 1000 tokens, request 1: 4096 tokens, request 2: 70 000 tokens.
    seq_lens = torch.tensor([1000, 4096, 70000], dtype=torch.int32)
    widths = torch.tensor([1, 1, 1], dtype=torch.int32)
    prefix, cache, long_rows = lim_ops.lim_request_geometry(seq_lens, widths, cache_limit)
    assert prefix.tolist() == [896, 3968, 69888]
    assert long_rows.tolist() == [False, True, True]
    # Short rows never touch the slot map; the long rows either cache their
    # whole prefix or stop at the hot budget.
    assert cache.tolist() == [0, cache_limit, cache_limit]

    last_cache = torch.full((layout.pool_rows,), -1, dtype=torch.int32)
    last_prefix = torch.zeros(layout.pool_rows, dtype=torch.int32)
    pools = lim_ops.lim_pool_entries(torch.tensor([0, 1, -1], dtype=torch.int32), layout.scratch_row)
    assert pools.tolist() == [0, 1, layout.scratch_row]

    state = lim_ops.lim_request_states(long_rows, cache, prefix, pools, last_cache, last_prefix)
    assert state.tolist() == [LIM_STATE_NON_OFFLOAD, LIM_STATE_FIRST_DECODE, LIM_STATE_FIRST_DECODE]
    # Same budget, grown prefix: steady.
    seq_lens = torch.tensor([1001, 4097, 70001], dtype=torch.int32)
    prefix, cache, long_rows = lim_ops.lim_request_geometry(seq_lens, widths, cache_limit)
    state = lim_ops.lim_request_states(long_rows, cache, prefix, pools, last_cache, last_prefix)
    assert state.tolist() == [LIM_STATE_NON_OFFLOAD, LIM_STATE_STEADY, LIM_STATE_STEADY]
    # A budget change (the short row grew past Top-K, the 3968 row retired a
    # block) is a first decode again; the capped row stays steady.
    seq_lens = torch.tensor([3000, 3256, 70002], dtype=torch.int32)
    prefix, cache, long_rows = lim_ops.lim_request_geometry(seq_lens, widths, cache_limit)
    state = lim_ops.lim_request_states(long_rows, cache, prefix, pools, last_cache, last_prefix)
    assert state.tolist() == [LIM_STATE_FIRST_DECODE, LIM_STATE_FIRST_DECODE, LIM_STATE_STEADY]


def test_row_bound_is_the_padded_decode_width_not_the_prefill_capacity():
    # 12 requests x 4 MTP query rows, graph capture sizes never exceed the
    # request count: the bound is 48 rows, not max_num_batched_tokens (8192).
    assert lim_ops.lim_row_bound(max_num_seqs=12, capture_size=512, query_width=4) == 2048
    assert lim_ops.lim_row_bound(max_num_seqs=12, capture_size=8, query_width=4) == 48
    assert lim_ops.lim_row_bound(max_num_seqs=1, capture_size=0, query_width=1) == 1
    with pytest.raises(ValueError):
        lim_ops.lim_row_bound(max_num_seqs=12, capture_size=8, query_width=0)


def test_resolver_short_rows_only_skips_when_every_row_is_provably_long():
    # upper bound = computed tokens + scheduled upper bound; long <=> computed >= 2048.
    all_long = torch.tensor([4096 + 4, 2048 + 4, 300 + 4096], dtype=torch.int32)
    assert lim_ops.lim_resolver_short_rows(all_long, 3, 4) is False
    # One row whose lower bound falls below Top-K keeps the resolver on.
    almost = torch.tensor([4096 + 4, 2047 + 4], dtype=torch.int32)
    assert lim_ops.lim_resolver_short_rows(almost, 2, 4) is True
    # Padding beyond the request count is ignored (zeros at the tail).
    padded = torch.tensor([4096 + 4, 4096 + 4, 0, 0], dtype=torch.int32)
    assert lim_ops.lim_resolver_short_rows(padded, 2, 4) is False
    # Anything unknown or off-device falls back to the safe path.
    assert lim_ops.lim_resolver_short_rows(None, 2, 4) is True
    assert lim_ops.lim_resolver_short_rows(torch.tensor([4096 + 4]), 2, 4) is True
    if torch.cuda.is_available():
        assert lim_ops.lim_resolver_short_rows(torch.tensor([4096 + 4], device="cuda"), 1, 4) is True
    # An empty batch has nothing for the resolver to do.
    assert lim_ops.lim_resolver_short_rows(torch.zeros(0, dtype=torch.int32), 0, 4) is False


def test_workspace_reset_forgets_finished_requests(layout):
    workspace = LIMWorkspace(layout, max_rows=16, max_requests=4, device=torch.device("cpu"))
    assert workspace.slot_map.shape == (layout.pool_rows, layout.source_capacity)
    assert bool((workspace.slot_map == LIM_INVALID_SLOT).all())
    assert workspace.fill_src.shape == (4, layout.cache_limit)
    assert workspace.miss_src.shape == (4, 32768)
    assert workspace.physical.shape == (16, LIM_TOPK + LIM_TAIL_TOKENS)
    workspace.last_cache[:3] = torch.tensor([5, 6, 7], dtype=torch.int32)
    workspace.reset_rows(torch.tensor([1, 7, -1, 8], dtype=torch.int64))
    assert workspace.last_cache[:3].tolist() == [5, -1, 7]
    assert workspace.last_cache[layout.scratch_row].item() == -1
    workspace.reset()
    assert bool((workspace.last_cache == -1).all())


def test_run_lim_passes_the_kernel_contract_in_order(layout, monkeypatch):
    workspace = LIMWorkspace(layout, max_rows=8, max_requests=2, device=torch.device("cpu"))
    calls = []
    requested = []

    def fake_op(*args):
        calls.append(args)

    def fake_operator(quantized=False):
        requested.append(quantized)
        return fake_op

    monkeypatch.setattr(lim_ops, "lim_operator", fake_operator)
    tokens, count = 3, 2
    weights = torch.zeros(8, 64, dtype=torch.float16)
    query = torch.zeros(8, 64, 128, dtype=torch.float16)
    index_cache = torch.zeros(16, 128, 1, 128, dtype=torch.float16)
    table = torch.zeros(4, 16, dtype=torch.int32)
    step = lim_ops.LIMStepMetadata(
        count=count,
        tokens=tokens,
        query_ends=torch.tensor([1, 3], dtype=torch.int32),
        seq_lens=torch.tensor([4096, 8192], dtype=torch.int32),
        prefix=torch.tensor([4096, 8064], dtype=torch.int32),
        cache=torch.tensor([4096, 8064], dtype=torch.int32),
        state=torch.tensor([-1, -2], dtype=torch.int32),
        pools=torch.tensor([0, 1], dtype=torch.int32),
        long_rows=torch.ones(2, dtype=torch.int32),
        token_requests=torch.tensor([0, 1, 1], dtype=torch.int32),
        token_long=torch.ones(3, dtype=torch.int32),
        token_visible=torch.tensor([4096, 8192, 8192], dtype=torch.int32),
        token_prefix=torch.tensor([4096, 8064, 8064], dtype=torch.int32),
        resolver_states=torch.tensor([-1, -1], dtype=torch.int32),
    )
    topk = lim_ops.run_lim(
        workspace,
        weights=weights,
        query=query,
        index_cache=index_cache,
        index_block_table=table,
        step=step,
    )
    (args,) = calls
    assert requested == [False]
    assert len(args) == 19
    assert args[0].shape == (3, 64) and args[2].shape == (3, 64, 128)
    assert args[1].shape == (3, 64) and args[1].dtype == torch.float32
    assert args[3].shape == (16, 128, 1) and args[3].dtype == torch.float32
    assert args[4] is index_cache and args[5].shape == (2, 16)
    assert args[6] is step.query_ends and args[11] is step.pools
    assert args[12] is workspace.slot_map
    assert args[13].shape == (3, 1, LIM_TOPK) and args[16].shape == (2, 32768)
    assert topk.shape == (3, 1, LIM_TOPK)
    assert topk.data_ptr() == workspace.topk_src.data_ptr()


def test_run_lim_dispatches_the_quantized_operator_with_real_scales(layout, monkeypatch):
    workspace = LIMWorkspace(layout, max_rows=8, max_requests=2, device=torch.device("cpu"))
    calls = []
    requested = []

    def fake_op(*args):
        calls.append(args)

    monkeypatch.setattr(lim_ops, "lim_operator", lambda quantized=False: (requested.append(quantized), fake_op)[1])
    tokens, count = 3, 2
    weights = torch.zeros(8, 64, dtype=torch.bfloat16)
    query = torch.zeros(8, 64, 128, dtype=torch.int8)
    index_cache = torch.zeros(16, 128, 1, 128, dtype=torch.int8)
    table = torch.zeros(4, 16, dtype=torch.int32)
    # The indexer hands over (T*N, 1) FP16 scales; the caller views them as (rows, heads).
    query_scale = torch.ones(8 * 64, 1, dtype=torch.float16).view(8, 64)
    key_scale = torch.ones(16, 128, 1, dtype=torch.float16)
    step = lim_ops.LIMStepMetadata(
        count=count,
        tokens=tokens,
        query_ends=torch.tensor([1, 3], dtype=torch.int32),
        seq_lens=torch.tensor([4096, 8192], dtype=torch.int32),
        prefix=torch.tensor([4096, 8064], dtype=torch.int32),
        cache=torch.tensor([4096, 8064], dtype=torch.int32),
        state=torch.tensor([-1, -2], dtype=torch.int32),
        pools=torch.tensor([0, 1], dtype=torch.int32),
        long_rows=torch.ones(2, dtype=torch.int32),
        token_requests=torch.tensor([0, 1, 1], dtype=torch.int32),
        token_long=torch.ones(3, dtype=torch.int32),
        token_visible=torch.tensor([4096, 8192, 8192], dtype=torch.int32),
        token_prefix=torch.tensor([4096, 8064, 8064], dtype=torch.int32),
        resolver_states=torch.tensor([-1, -1], dtype=torch.int32),
    )

    def run(**overrides):
        kwargs = dict(
            weights=weights,
            query=query,
            index_cache=index_cache,
            index_block_table=table,
            step=step,
            quantized=True,
            query_scale=query_scale,
            key_scale=key_scale,
        )
        kwargs.update(overrides)
        return lim_ops.run_lim(workspace, **kwargs)

    # Missing scales are a programming error, never a silent placeholder.
    with pytest.raises(ValueError, match="dequant scales"):
        run(query_scale=None)
    with pytest.raises(ValueError, match="dequant scales"):
        run(key_scale=None)

    topk = run()
    (args,) = calls
    assert requested == [True]
    assert len(args) == 19
    # Quantized dtypes flow straight into the kernel contract positions.
    assert args[0].dtype == torch.bfloat16 and args[0].shape == (3, 64)
    assert args[1].dtype == torch.float16 and args[1].shape == (3, 64)
    assert args[2].dtype == torch.int8 and args[2].shape == (3, 64, 128)
    assert args[3].dtype == torch.float16 and args[3].shape == (16, 128, 1)
    assert args[4].dtype == torch.int8 and args[4] is index_cache
    # No BF16 placeholder buffers are allocated on the quantized path.
    assert workspace.query_scale is None and workspace.key_scale is None
    assert topk.shape == (3, 1, LIM_TOPK)


def test_reset_lim_workspaces_deduplicates_shared_groups(layout):
    workspace = LIMWorkspace(layout, max_rows=8, max_requests=2, device=torch.device("cpu"))
    group = _Group(_ascend_lim_workspace=workspace)
    runtimes = [SimpleNamespace(index_group=group), SimpleNamespace(index_group=group)]
    workspace.last_cache[:2] = torch.tensor([1, 2], dtype=torch.int32)
    lim_ops.reset_lim_workspaces(runtimes, torch.tensor([0], dtype=torch.int64))
    assert workspace.last_cache[:2].tolist() == [-1, 2]
    lim_ops.reset_lim_workspaces(runtimes, None)
    assert workspace.last_cache[:2].tolist() == [-1, -1]
    # Runtimes without a LIM group are ignored.
    lim_ops.reset_lim_workspaces([SimpleNamespace(index_group=object())], None)


def test_cache_ops_reject_mismatched_lim_inputs(layout):
    # cache_ops pulls in vllm.triton_utils; the pure LIM helpers above do not.
    pytest.importorskip("vllm.triton_utils")
    from vllm_ascend.hisparse import cache_ops

    workspace = LIMWorkspace(layout, max_rows=4, max_requests=2, device=torch.device("cpu"))
    tables = dict(
        hot_block_table=torch.zeros(4, 64, dtype=torch.int32),
        source_block_table=torch.zeros(4, 64, dtype=torch.int32),
        block_size=128,
    )
    with pytest.raises(ValueError, match="topk_dst"):
        cache_ops.map_lim_topk_rows(
            workspace,
            topk_dst=torch.zeros(3, 1024, dtype=torch.int32),
            topk_src=torch.zeros(3, LIM_TOPK, dtype=torch.int32),
            request_rows=torch.zeros(3, dtype=torch.int32),
            long_rows=torch.zeros(2, dtype=torch.int32),
            visible=torch.ones(3, dtype=torch.int32),
            prefix=torch.zeros(3, dtype=torch.int32),
            **tables,
            rows=3,
        )
    with pytest.raises(ValueError, match="long_rows"):
        cache_ops.build_lim_tail_plan(
            workspace,
            long_rows=torch.zeros(2, dtype=torch.bool),
            prefix=torch.zeros(2, dtype=torch.int32),
            seq_lens=torch.zeros(2, dtype=torch.int32),
            **tables,
            count=2,
        )
    with pytest.raises(ValueError, match="narrower"):
        cache_ops.map_lim_fill_rows(
            workspace,
            miss_src=torch.zeros(2, 128, dtype=torch.int32),
            miss_dst=torch.zeros(2, 128, dtype=torch.int32),
            **tables,
            count=2,
        )


@pytest.mark.parametrize("header", [LIM_CONSTANTS, LIM_QUANT_CONSTANTS], ids=["bf16", "int8"])
@pytest.mark.parametrize(
    "cpp_name,python_value",
    [
        ("TOPK", LIM_TOPK),
        ("MAX_ROUTES", lim_ops.LIM_MAX_QUERY_ROWS),
        ("MAX_CACHE_TOKENS", lim_ops.LIM_MAX_HOT_TOKENS),
        ("CACHE_BLOCK_SIZE", LIM_CACHE_BLOCK_SIZE),
        ("MISS_CAPACITY", lim_ops.LIM_MISS_CAPACITY),
        ("MAX_SOURCE_CAPACITY", lim_ops.LIM_MAX_SOURCE_CAPACITY),
    ],
)
def test_lim_bounds_match_kernel_header(cpp_name, python_value, header):
    text = header.read_text(encoding="utf-8")
    pattern = rf"\bconstexpr\s+uint32_t\s+{cpp_name}\s*=\s*(\d+)U?\s*;"
    shifted = rf"\bconstexpr\s+uint32_t\s+{cpp_name}\s*=\s*1U?\s*<<\s*(\d+)U?\s*;"
    values = re.findall(pattern, text)
    if not values:
        # Bit-shift forms such as MAX_SOURCE_CAPACITY = 1U << 21U.
        values = re.findall(shifted, text)
        assert values, f"{cpp_name} missing from {header}"
        assert 1 << int(values[0]) == python_value
        return
    assert int(values[0]) == python_value


def test_tail_ring_matches_the_kernel_route_position_width():
    # The tail ring must stay below the 11-bit route position encoding so the
    # HiSparse attention width (Top-K + tail) never collides with a TopK row.
    assert LIM_TAIL_TOKENS < (1 << 11)
    assert "ROUTE_POSITION_BITS = 11U" in LIM_UNION.read_text(encoding="utf-8")
