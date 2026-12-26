# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode

from vllm_ascend.ops.tilelang.qsfa import packed_fp8_attention as qsfa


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
        scale=0.0625,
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
        ("P", 4, 1, CUDAGraphMode.PIECEWISE, "prefill"),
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
        SimpleNamespace(is_kv_producer="P" in role, is_kv_consumer="D" in role) if role else None
    )
    assert qsfa.initialize_qsfa(**layer) == expected


@pytest.mark.parametrize("topk_tokens,pool_size", [(1024, 4), (2048, 8)])
def test_unsupported_keypool_layout_keeps_native_path(layer, topk_tokens, pool_size):
    layer.update(topk_tokens=topk_tokens, pool_size=pool_size)
    assert qsfa.initialize_qsfa(**layer) is None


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
    "decode,prefills,decodes,sharded,max_len,expected",
    [
        (False, 1, 0, True, 1023, False),
        (False, 1, 0, True, 1024, True),
        (False, 1, 1, True, 4096, False),
        (False, 1, 0, False, 4096, False),
        (True, 0, 2, False, 128, True),
        (True, 1, 1, False, 4096, False),
    ],
)
def test_batch_selection(decode, prefills, decodes, sharded, max_len, expected):
    metadata = SimpleNamespace(
        num_prefills=prefills,
        num_decode_tokens=decodes,
        pcp_partitioned=sharded,
        num_actual_tokens=2,
        max_seq_len=max_len,
    )
    assert qsfa._use_tilelang_batch(metadata, decode=decode) is expected


def test_decode_splits_only_into_idle_blocks(monkeypatch):
    cores = 32
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda device: SimpleNamespace(cube_core_num=cores))
    kernel = qsfa.PackedQsfa(torch.device("cpu"), decode=True)
    keys = kernel.get_warmup_keys(0.0625)
    for rows in (1, 6, 12, 24, 36):
        tile, blocks = kernel._launch_shape(rows)
        assert kernel.dispatch(scale=0.0625, head_tile=tile) in keys
        assert blocks == min(rows * (64 // tile), cores)
        assert tile == 64 or blocks == rows * (64 // tile)
        assert tile == 16 or rows * (128 // tile) > cores
