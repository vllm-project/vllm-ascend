# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.tilelang.qsfa import packed_fp8_attention as qsfa

SCALE = 0.0625


@pytest.fixture
def layer(monkeypatch):
    monkeypatch.setattr(qsfa, "is_ascend_tilelang_available", lambda: True)
    monkeypatch.setattr(qsfa, "_bind_qsfa", lambda scale, *, decode: "decode" if decode else "prefill")
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, enforce_eager=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=4,
            data_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
        compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.PIECEWISE),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
    )
    return dict(
        config=config,
        scale=SCALE,
        cache_dtype=torch.float8_e4m3fn,
        num_heads=64,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        topk_tokens=2048,
        pool_size=4,
    )


@pytest.mark.parametrize(
    "role,pcp,dp,graph,expected",
    [
        ("P", 8, 1, CUDAGraphMode.PIECEWISE, "prefill"),
        ("P", 1, 1, CUDAGraphMode.PIECEWISE, None),
        ("D", 1, 8, CUDAGraphMode.FULL_DECODE_ONLY, "decode"),
        ("", 1, 1, CUDAGraphMode.FULL_DECODE_ONLY, "decode"),
    ],
)
def test_qsfa_eligibility_by_role(layer, role, pcp, dp, graph, expected):
    config = layer["config"]
    config.parallel_config.prefill_context_parallel_size = pcp
    config.parallel_config.data_parallel_size = dp
    config.compilation_config.cudagraph_mode = graph
    config.kv_transfer_config = (
        SimpleNamespace(is_kv_producer=role == "P", is_kv_consumer=role == "D") if role else None
    )
    assert qsfa.initialize_qsfa(**layer) == expected


def test_eager_prefill_without_jit_warmup_keeps_native_path(layer):
    config = layer["config"]
    config.model_config.enforce_eager = True
    config.compilation_config = SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE)
    config.kernel_config.enable_jit_warmup = False
    assert qsfa.initialize_qsfa(**layer) is None


def test_missing_ascend_extension_skips_initialization(layer, monkeypatch):
    monkeypatch.setattr(qsfa, "is_ascend_tilelang_available", lambda: False)
    assert qsfa.initialize_qsfa(**layer) is None


@pytest.mark.parametrize(
    "decode,decode_tokens,sharded,max_len,expected",
    [
        (False, 0, True, 1023, False),
        (False, 0, True, 1024, True),
        (False, 1, True, 4096, False),
        (False, 0, False, 4096, False),
        (True, 1, False, 4096, False),
    ],
)
def test_batch_selection(decode, decode_tokens, sharded, max_len, expected):
    metadata = SimpleNamespace(
        num_prefills=1,
        num_decode_tokens=decode_tokens,
        pcp_partitioned=sharded,
        num_actual_tokens=2,
        max_seq_len=max_len,
    )
    assert qsfa._use_tilelang_batch(metadata, decode=decode) is expected


@pytest.fixture
def npu(monkeypatch):
    device = Mock()
    device.current_device.return_value = 0
    device.is_current_stream_capturing.return_value = False
    monkeypatch.setattr(torch, "npu", device)
    return device


def test_decode_splits_only_into_idle_blocks(npu):
    npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=28)
    kernel = qsfa.PackedQsfa(torch.device("cpu"), decode=True)
    assert kernel._launch_shape(7) == (16, 28)
    assert kernel._launch_shape(8) == (32, 16)
    assert kernel._launch_shape(15) == (64, 15)
    assert kernel._launch_shape(29) == (64, 28)


def _make_inputs(rows, ends, *, decode, width=2051):
    query = torch.ones(rows, 64, 512, dtype=torch.bfloat16)
    kv = torch.zeros(4 * len(ends), 128, 1, 528, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(rows, 1, 2176, dtype=torch.int32)[..., :width]
    table = torch.arange(kv.size(0), dtype=torch.int32).view(len(ends), 4)
    query_ends = torch.tensor(ends, dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=ends[-1],
        num_prefills=0 if decode else len(ends),
        num_decode_tokens=ends[-1] if decode else 0,
        pcp_partitioned=not decode,
        max_seq_len=512,
        block_size=128,
        block_table=table,
    )
    return (query, kv, indices, table, query_ends, torch.full_like(query_ends, 512)), metadata


def _bind(decode):
    with patch.object(torch, "device", return_value=torch.device("cpu")):
        return qsfa._bind_qsfa(SCALE, decode=decode)


@pytest.mark.parametrize("decode", [False, True])
def test_qsfa_reuses_warmed_tiles_across_layers_and_dynamic_shapes(monkeypatch, request, npu, decode):
    request.addfinalizer(qsfa._qsfa_for_device.cache_clear)
    npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=32)
    jit = Mock(_kernel_cache={})
    jit.func.parse_args.side_effect = lambda *key: (key, {})
    jit.side_effect = lambda *key: jit._kernel_cache[key]
    backend = SimpleNamespace(make_qsfa_kernel=lambda: jit)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.qsfa.packed_fp8_attention_kernel", backend)

    registry = make_registry()
    with registry.activate():
        target = _bind(decode)
        if not decode:
            peer = _bind(decode=False)
    if decode:
        peer = _bind(decode=True)

    rows, ends = (2, [1, 2]) if decode else (8, [2, 5])
    small, metadata = _make_inputs(rows, ends, decode=decode)
    inputs = [tensor.view(torch.uint8) for tensor in small]
    before = [tensor.clone() for tensor in inputs]
    with (
        patch.object(npu, "is_current_stream_capturing", return_value=decode),
        patch.object(qsfa.PackedQsfa, "kernel", side_effect=AssertionError("cold dispatch loaded TileLang")),
    ):
        assert target(*small, SCALE, metadata) is None
    for tensor, original in zip(inputs, before):
        assert torch.equal(tensor, original)
    jit.compile.assert_not_called()
    registry.warmup()
    tiles = (16, 32, 64) if decode else (64,)
    assert set(jit._kernel_cache) == {(SCALE, tile) for tile in tiles}
    launch = jit.compile.return_value
    launch.assert_not_called()

    large, large_metadata = _make_inputs(36, [6, 12, 18, 24, 30, 36], decode=decode, width=2176)
    for run, batch, meta, grid in ((target, small, metadata, 8), (peer, large, large_metadata, 32)):
        assert run(*batch, SCALE, meta).shape == batch[0].shape
        assert launch.call_args.args[-1] == grid
        assert launch.call_args.args[2].stride(0) == batch[2].stride(0)
        assert launch.call_args.args[3] is batch[3]

    with patch.object(torch.compiler, "is_compiling", return_value=True):
        assert target(*small, SCALE, metadata) is None
    with patch.object(npu, "is_current_stream_capturing", return_value=True):
        assert (target(*small, SCALE, metadata) is not None) == decode
        assert target(*small, SCALE * 2, metadata) is None
    assert launch.call_count == 2 + int(decode)
    assert jit.compile.call_count == len(tiles)
