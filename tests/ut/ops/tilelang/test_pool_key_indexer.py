# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, call, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.tilelang.pool_key_indexer import pool_key_indexer
from vllm_ascend.ops.tilelang.pool_key_indexer.pool_cache_layout import (
    pool_selection_plan,
    score_group_rows,
    supports_pool_update,
)


@pytest.fixture
def pool(monkeypatch):
    pool_key_indexer.pool_key_kernel.cache_clear()
    factories = {}
    for stage, name in (
        ("score", "make_pool_scores"),
        ("select", "make_pool_select"),
        ("merge", "make_pool_merge"),
        ("store", "make_pool_store"),
        ("tail", "make_tail_and_factors"),
        ("factors", "make_pool_factors"),
    ):
        builder = Mock()
        monkeypatch.setattr(pool_key_indexer, name, builder)
        jit = Mock(_kernel_cache={})
        jit.compile.side_effect = lambda params, build=builder: build(*params)
        jit.func.parse_args.side_effect = lambda params: (params, {})
        jit.side_effect = lambda params, impl=jit: impl._kernel_cache[params]
        factories[stage] = jit
    monkeypatch.setattr(pool_key_indexer.PoolKeyKernel, "_factories", factories)
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        npu.is_current_stream_capturing.return_value = False
        yield pool_key_indexer
    pool_key_indexer.pool_key_kernel.cache_clear()


@pytest.mark.parametrize(
    "capacity,expected",
    [
        (3968, (1, False)),
        (4096, (1, True)),
        (45056, (4, False)),
    ],
)
def test_selection_plan_boundaries(capacity, expected):
    assert pool_selection_plan(4, 2048, 8, capacity) == expected


def test_selection_plan_worker_limits():
    plans = [pool_selection_plan(4, 2048, rows, 65536) for rows in (8, 9, 16, 17)]
    assert plans == [(8, False), (4, False), (4, False), (1, True)]


def test_score_groups():
    assert score_group_rows(16, 16) == 8
    assert score_group_rows(17, 17) == 6
    assert score_group_rows(17, 3) == 6
    assert score_group_rows(360, 60) == 6


def _fp8_cache(pages=1, page=32):
    return torch.empty(pages, page, 1, 128, dtype=torch.float8_e4m3fn), torch.empty(pages, page)


def test_pool_update_uses_physical_page_stride_for_padded_tails():
    key, scales = _fp8_cache(2)
    tail = torch.empty(2, 12, 256)[:, :8]
    ape = torch.empty(4, 128)
    hidden = torch.empty(6, 128, dtype=torch.bfloat16)
    assert supports_pool_update(key, scales, tail, ape, 32, 128, 4)
    assert supports_pool_update(key, scales, tail, ape, 32, 128, 4, hidden=hidden, page_rows=12)
    assert not supports_pool_update(key, scales, tail, ape, 32, 128, 4, hidden=hidden, page_rows=8)


@pytest.mark.parametrize("fused_tail,pairwise", [(False, False), (True, True), (True, False)])
def test_pool_resolves_tail_before_cache_write(pool, fused_tail, pairwise):
    rows = torch.zeros((1, 4), dtype=torch.int64)
    key, scales = _fp8_cache(page=128)
    tail = torch.empty(1, 8, 256)
    kernel = pool.pool_key_kernel(key.device)
    kernel.compile(pool._update_keys(key, scales, tail, False, 4 if fused_tail else 0, pairwise)[0])
    result = pool.prepare_pool_update(
        hidden=torch.ones(1, 256, dtype=torch.bfloat16),
        packed_weight=None,
        norm_weight=torch.ones(128),
        norm_bias=torch.zeros(128),
        eps=1e-5,
        ape=torch.zeros(4, 128),
        key=key,
        scales=scales,
        tail=tail,
        query_start_loc=torch.arange(2, dtype=torch.int32),
        start_pos=torch.zeros(1, dtype=torch.int32),
        slot_mapping=rows[0, :1],
        history_indices=rows,
        write_indices=rows,
        retained_indices=None,
        query=None if fused_tail else torch.empty(1, 32, 128),
        weights=None,
        keys_projected=True,
        pairwise_prob_sum=pairwise,
    )
    assert result is (None if fused_tail else NotImplemented)
    assert pool.make_pool_store.call_args.args[-1] is pairwise
    assert pool.make_pool_store.return_value.call_count == int(fused_tail)
    pool.make_tail_and_factors.assert_not_called()


def _warm(pool, key, scales, output, columns, batches, *, producer=False):
    registry = make_registry()
    layout = pool.PoolWarmupLayout(key, scales, None, 4, 2048, output, columns, batches, set(), producer)
    with registry.activate():
        pool.pool_key_kernel(key.device).register_warmup(lambda _: layout, None)
    registry.warmup()


@pytest.mark.parametrize(
    "rows,requests,width,chunk,group,splits",
    [
        (6, 1, 2176, 6, 6, [8]),
        (360, 60, 2176, 192, 6, [1]),
        (390, 65, 2176, 192, 6, [1, 8]),
        (396, 66, 2051, 192, 6, [1, 4]),
        (256, 64, 2176, 192, 8, [1]),
    ],
)
def test_pool_warmup_matches_chunk_and_output_layout(pool, rows, requests, width, chunk, group, splits):
    key = torch.empty(1, 33, 1, 128, dtype=torch.float8_e4m3fn)[:, :32]
    scales = torch.empty(1, 34)[:, :32]
    out = torch.empty(rows, width, dtype=torch.int32)
    hint = torch.empty(requests + 2, dtype=torch.int64)
    _warm(pool, key, scales, out, 8228, {(rows, requests, True)})
    torch.npu.is_current_stream_capturing.return_value = True
    plan = pool.prepare_pool_selection(key, scales, 4, 2048, out, rows, (requests, 8228), None, hint, True)
    assert plan.chunk == chunk
    assert plan.pitch == (2056 if width == 2051 else width)
    assert pool.make_pool_select.call_args_list == [call(4, 2048, 32, n, n == 1, plan.pitch) for n in splits]
    pool.make_pool_scores.assert_called_once()
    assert pool.make_pool_scores.call_args.args[4:6] == (4224, 34)
    assert pool.make_pool_merge.call_count == sum(n > 1 for n in splits)
    assert plan.group == group
    plan.score.assert_not_called()
    pool.make_pool_select.return_value.assert_not_called()


@pytest.mark.parametrize(
    "rows,requests,prefix",
    [(60, 60, False), (360, 60, True)],
)
def test_score_prefix_uses_request_and_bundle_counts(pool, rows, requests, prefix):
    key, scales = _fp8_cache()
    assert pool._score_plan(rows, requests, 32768, key, scales, 4, 2048, requests + 2)[-1] is prefix
    assert not pool._score_plan(rows, requests, 32768, key, scales, 4, 2048, 1)[-1]


def _capture(pool, row_counts, requests, columns, *, producer=False):
    key, scales = _fp8_cache()
    hint = torch.empty(requests + 2, dtype=torch.int64)
    batches = {(rows, requests, True) for rows in row_counts}
    _warm(pool, key, scales, None, columns, batches, producer=producer)
    torch.npu.is_current_stream_capturing.return_value = True

    def replay(rows, count=requests, bound=None):
        return pool.prepare_pool_selection(
            key, scales, 4, 2048, None, rows, (count, columns), bound, hint[: count + 2], True, pcp_producer=producer
        )

    return replay


@pytest.mark.parametrize("columns", [4, 1024])
def test_score_reuses_buffers_without_changing_request_groups(pool, columns):
    replay = _capture(pool, (24,), 4, columns)
    assert replay(24).group == 6
    assert replay(32).group == 8
    pool.make_pool_scores.assert_called_once()
    assert pool.make_pool_scores.call_args.args[8:10] == (columns > 4, columns > 4)


def test_pcp_producer_graph_reuses_tail_schedule_for_padded_batches(pool):
    replay = _capture(pool, (512,), 24, 1024, producer=True)
    for rows, count in ((8, 1), (24, 24), (144, 24), (512, 24)):
        plan = replay(rows, count)
        assert plan.chunk == rows and not plan.use_prefix
        assert plan.group == score_group_rows(rows, count)
    pool.make_pool_scores.assert_called_once()
    pool.make_pool_select.assert_called_once()


def test_bounded_history_reuses_graph_keys_with_compact_workspace(pool):
    replay = _capture(pool, (24, 144), 24, 1024)
    for rows, bound, prefix in ((168, 1, False), (144, 512, False), (144, 513, True)):
        plan = replay(rows, bound=bound)
        assert plan.use_prefix is prefix
        assert plan.columns == (bound + 31) // 32
        assert plan.capacity == (bound + 127) // 128 * 128
    assert pool.make_pool_scores.call_count == 2
    pool.make_pool_select.assert_called_once_with(4, 2048, 32, 1, True, 2056)


def test_fixed_split_reuses_score_pipeline_when_table_fits(pool):
    key, scales = _fp8_cache()
    _, _, short, _ = pool._score_plan(256, 1, 128, key, scales, 4, 2048, 3)
    _, _, long, _ = pool._score_plan(256, 1, 32768, key, scales, 4, 2048, 0)
    assert short == long


def test_pool_graph_reuses_bound_update_on_one_device(pool):
    key, scales = _fp8_cache(2)
    kernel = pool.pool_key_kernel(key.device)
    registry = make_registry()
    layout = Mock()
    with registry.activate():
        kernel.register_warmup(layout, None)
        kernel.register_warmup(lambda _: None, None)
    layout.assert_not_called()
    tail = torch.empty(2, 8, 256)
    layout.return_value = pool.PoolWarmupLayout(key, scales, tail, 4, 2048, None, 128, {(12, 2, True)}, {0, 1, 5}, True)
    pool.make_pool_store.assert_not_called()
    registry.warmup()
    layout.assert_called_once_with(None)
    pool.make_pool_factors.assert_not_called()
    assert pool.projected_update_ready(key, scales, tail, True, torch.empty(1, 5))
    assert not pool.projected_update_ready(key, scales, tail, True, torch.empty(1, 3))
    store, rollback = pool._update_keys(key, scales, tail, True)
    torch.npu.is_current_stream_capturing.return_value = True
    for plan, build in ((store, pool.make_pool_store), (rollback, pool.make_tail_and_factors)):
        assert kernel.executor(plan) is build.return_value
        build.return_value.assert_not_called()
    assert pool.make_pool_store.call_count == 4
    pool.make_tail_and_factors.assert_called_once()


@pytest.mark.parametrize("capturing", [False, True])
def test_pool_capture_rejects_missing_final_selector_before_launch(pool, capturing):
    key, scales = _fp8_cache()
    _warm(pool, key, scales, None, 8228, {(384, 64, True)})
    torch.npu.is_current_stream_capturing.return_value = capturing
    hint = torch.empty(67, dtype=torch.int64)
    plan = pool.prepare_pool_selection(key, scales, 4, 2048, None, 384, (64, 8228), None, hint[:66], False)
    assert plan.select is plan.last_select
    assert pool.prepare_pool_selection(key, scales, 4, 2048, None, 390, (65, 8228), None, hint, False) is None
    for build in (pool.make_pool_select, pool.make_pool_scores, pool.make_pool_factors):
        build.assert_called_once()
    plan.score.assert_not_called()
    pool.make_pool_select.return_value.assert_not_called()


def test_pool_keys_reuse_dynamic_counts_and_distinguish_layouts(pool):
    key, scales = _fp8_cache(2)
    padded = torch.empty(2, 33)[:, :32]
    output = torch.empty(24, 2176, dtype=torch.int32)
    _warm(pool, key, scales, None, 1024, {(18, 3, True), (24, 4, True)})
    pool.make_pool_scores.assert_called_once()
    pool.make_pool_select.assert_called_once()
    _warm(pool, key, padded, output, 1024, {(24, 4, True)})
    assert pool.make_pool_scores.call_count == 2
    assert pool.make_pool_select.call_count == 2
    pool.make_pool_factors.assert_called_once()
    torch.npu.current_device.return_value = 1
    with pytest.raises(RuntimeError, match="separate TileLang"):
        pool.pool_key_kernel(key.device).executor(pool.PoolKeyCompileKey("factors"))
