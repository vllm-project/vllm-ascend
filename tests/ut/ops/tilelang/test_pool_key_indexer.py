# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import vllm_ascend.ops.tilelang.pool_key_indexer as package
from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.tilelang.pool_key_indexer import pool_key_indexer
from vllm_ascend.ops.tilelang.pool_key_indexer.pool_cache_layout import (
    VECTOR_CORES,
    pool_selection_plan,
    score_group_rows,
)


@pytest.fixture
def pool(monkeypatch):
    pool_key_indexer.pool_key_kernel.cache_clear()
    factories = {}
    for stage, name in (
        ("score", "make_pool_scores"),
        ("select", "make_pool_select"),
        ("merge", "make_pool_merge"),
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
    assert pool_selection_plan(8, capacity) == expected


def test_selection_plan_worker_limits():
    plans = [pool_selection_plan(rows, 65536) for rows in (8, 9, 16, 17)]
    assert plans == [(8, False), (4, False), (4, False), (1, True)]


def test_score_groups():
    assert score_group_rows(16, 16) == 8
    assert score_group_rows(17, 17) == 6
    assert score_group_rows(17, 3) == 6
    assert score_group_rows(360, 60) == 6


def _fp8_cache(pages=1, page=32):
    return torch.empty(pages, page, 1, 128, dtype=torch.float8_e4m3fn), torch.empty(pages, page)


def _inputs(requests, width, columns=1024):
    rows = requests * width
    key, scales = _fp8_cache()
    return (
        torch.empty(rows, 32, 128, dtype=torch.bfloat16),
        torch.empty(rows, 32),
        key,
        scales[:, :, None, None],
        torch.zeros(requests, columns, dtype=torch.int32),
        32,
        torch.arange(1, requests + 1, dtype=torch.int64) * width,
        torch.arange(rows, dtype=torch.int64),
        torch.full((rows, 2176), -77, dtype=torch.int32),
    )


def _build(args, monkeypatch, *, pcp=1, dcp=1, warmup=True, producer=False):
    cache = SimpleNamespace(dtype=args[2].dtype, kv_cache=())
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp),
        model_config=SimpleNamespace(max_model_len=args[4].shape[1] * args[5] * 4),
        kernel_config=SimpleNamespace(enable_jit_warmup=warmup),
        kv_transfer_config=SimpleNamespace(is_kv_producer=producer, is_kv_consumer=not producer),
    )
    monkeypatch.setattr(package, "is_ascend_tilelang_available", lambda: True)
    monkeypatch.setattr(package.envs, "VLLM_BATCH_INVARIANT", False)
    registry = make_registry()
    with registry.activate():
        select = package.build_pool_selector(config, cache, 32, 128, 4, 2048, args[-1])
    cache.kv_cache = (args[2], args[3])
    registry.warmup()
    return select


@pytest.mark.parametrize(
    "pcp,dcp,warmup,producer", [(2, 1, True, False), (1, 2, True, False), (1, 1, False, False), (1, 1, True, True)]
)
def test_native_only_does_not_compile(pool, monkeypatch, pcp, dcp, warmup, producer):
    assert _build(_inputs(1, 1), monkeypatch, pcp=pcp, dcp=dcp, warmup=warmup, producer=producer) is None
    for jit in pool.PoolKeyKernel._factories.values():
        jit.compile.assert_not_called()


@pytest.mark.parametrize("capacity", [3968, 32768, 45056, 65536])
def test_warmup_covers_all_selection_plans(pool, capacity):
    cache = SimpleNamespace(kv_cache=_fp8_cache())
    keys = pool.pool_key_kernel(torch.device("cpu")).get_warmup_keys(cache, 2176, capacity * 4)
    plans = {pool_selection_plan(rows, capacity) for rows in range(1, VECTOR_CORES + 2)}
    assert {key.params[1:3] for key in keys if key.stage == "select"} == plans
    assert {key.params[1] for key in keys if key.stage == "merge"} == {splits for splits, _ in plans if splits > 1}


def test_decode_reuses_kernels_across_target_draft_and_padding(pool, monkeypatch):
    args = _inputs(60, 6)
    select = _build(args, monkeypatch)
    factories = pool.PoolKeyKernel._factories
    for stage in ("factors", "score", "select"):
        factories[stage].compile.assert_called_once()
    factories["merge"].compile.assert_not_called()
    monkeypatch.setattr(
        pool.torch_npu, "npu_dynamic_quant", lambda q, dst_type: (q.to(dst_type), torch.ones(q.shape[:2]))
    )
    torch.npu.is_current_stream_capturing.return_value = True
    for batch in (args, _inputs(1, 1), _inputs(17, 6), _inputs(60, 1)):
        assert select(*batch)
    for stage in ("factors", "score", "select"):
        factories[stage].compile.assert_called_once()
        assert next(iter(factories[stage]._kernel_cache.values())).call_count == 4


@pytest.mark.parametrize("stage", ["factors", "score", "select", "merge"])
def test_missing_kernel_declines_before_quantization_or_output(pool, monkeypatch, stage):
    args = _inputs(4, 1, columns=8192)
    select = _build(args, monkeypatch)
    pool.PoolKeyKernel._factories[stage]._kernel_cache.clear()
    torch.npu.is_current_stream_capturing.return_value = True
    with patch.object(pool.torch_npu, "npu_dynamic_quant") as quantize:
        assert not select(*args)
        quantize.assert_not_called()
    assert (args[-1] == -77).all()


def test_wide_cache_reuses_bounded_workspace_and_converts_subpages(pool, monkeypatch):
    args = list(_inputs(4, 6, columns=2048))
    args[4] = torch.arange(2048, dtype=torch.int32).expand(4, -1)
    args[5] = 16
    select = _build(args, monkeypatch)
    monkeypatch.setattr(pool, "_SCORE_WORKSPACE_BYTES", 12 * 32768 * 4)
    monkeypatch.setattr(
        pool.torch_npu, "npu_dynamic_quant", lambda q, dst_type: (q.to(dst_type), torch.ones(q.shape[:2]))
    )
    assert select(*args)
    score = next(iter(pool.PoolKeyKernel._factories["score"]._kernel_cache.values()))
    first, second = score.call_args_list
    assert first.args[-2] == 0 and second.args[-2] == 12
    assert first.args[-3].data_ptr() == second.args[-3].data_ptr()
    torch.testing.assert_close(first.args[4][0], torch.arange(1024, dtype=torch.int32))


def test_unsupported_scale_layout_leaves_indices_untouched(pool, monkeypatch):
    args = list(_inputs(1, 6))
    args[3] = torch.zeros(1, 32, 2)
    select = _build(args, monkeypatch)
    assert not select(*args)
    assert (args[-1] == -77).all()
    for jit in pool.PoolKeyKernel._factories.values():
        jit.compile.assert_not_called()
