# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for fused indexer query quantization launch, warmup, and gating."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import indexer as indexer_module
from vllm_ascend.ops.triton import quantize_indexer_query as qiq


def test_both_kernels_promote_indices_to_int64_before_multiplication():
    for kernel in (qiq._quantize_indexer_query_kernel, qiq._fused_quantize_indexer_query_and_weights_kernel):
        source = inspect.getsource(getattr(kernel, "fn", kernel))
        assert "tl.program_id(0).to(tl.int64) * blocks_per_core" in source
        assert "tl.arange(0, HEAD_DIM).to(tl.int64)" in source
        assert "tl.arange(0, BLOCK_ROWS).to(tl.int64)" in source


def test_fused_kernel_compile_key_and_warmup_inputs_match_launch():
    kernel = qiq._FUSED_QUANTIZE_INDEXER_QUERY_AND_WEIGHTS_KERNEL
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(index_head_dim=128),
        )
    )
    keys = kernel.get_warmup_keys(vllm_config)
    assert keys == [
        qiq.FusedQuantizeIndexerQueryAndWeightsKernel.CompileKey(
            query_dtype=torch.bfloat16,
            weights_dtype=torch.bfloat16,
            head_dim=128,
        )
    ]

    warmup = kernel.warmup_inputs(keys[0])
    assert set(warmup.keys()) == {
        "query",
        "raw_weights",
        "quantized",
        "scale",
        "out_weights",
        "num_rows",
        "blocks_per_core",
        "weights_scale",
        "grid_size",
    }
    assert warmup["query"].dtype == torch.bfloat16
    assert warmup["raw_weights"].dtype == torch.bfloat16
    assert warmup["quantized"].dtype == torch.int8
    assert warmup["scale"].dtype == torch.float16
    assert warmup["out_weights"].dtype == torch.float16
    assert isinstance(warmup["weights_scale"], float)
    assert warmup["num_rows"] == 1
    assert warmup["blocks_per_core"] == 1
    assert warmup["grid_size"] == 1


def test_launchers_derive_grid_from_kernel_block_rows_and_handle_empty(monkeypatch):
    empty_q = torch.empty((0, 32, 128), dtype=torch.bfloat16)
    empty_w = torch.empty((0, 32), dtype=torch.bfloat16)
    q_out, s_out, w_out = qiq.launch_fused_indexer_quant_and_weights(empty_q, empty_w, 0.015625)
    assert q_out.shape == (0, 32, 128) and q_out.dtype == torch.int8
    assert s_out.shape == (0, 32) and s_out.dtype == torch.float16
    assert w_out.shape == (0, 32) and w_out.dtype == torch.float16

    monkeypatch.setattr(qiq, "get_vectorcore_num", lambda: 40)

    class _RecordingKernel:
        def __init__(self, block_rows: int) -> None:
            self.BLOCK_ROWS = block_rows
            self.calls: list[dict[str, object]] = []

        def __call__(self, **kwargs) -> None:
            self.calls.append(kwargs)

    query = torch.randn((3, 7, 128), dtype=torch.bfloat16)  # 21 rows
    raw_weights = torch.randn((3, 7), dtype=torch.bfloat16)
    weights_scale = 128.0**-0.5 * 32.0**-0.5

    for block_rows, expected_grid in ((16, 2), (8, 3)):
        fused_stub = _RecordingKernel(block_rows)
        monkeypatch.setattr(qiq, "_FUSED_QUANTIZE_INDEXER_QUERY_AND_WEIGHTS_KERNEL", fused_stub)
        qiq.launch_fused_indexer_quant_and_weights(query, raw_weights, weights_scale)
        assert len(fused_stub.calls) == 1
        assert fused_stub.calls[0]["num_rows"] == 21
        assert fused_stub.calls[0]["grid_size"] == expected_grid
        assert fused_stub.calls[0]["blocks_per_core"] == 1
        assert fused_stub.calls[0]["weights_scale"] == pytest.approx(weights_scale)

        unfused_stub = _RecordingKernel(block_rows)
        monkeypatch.setattr(qiq, "_QUANTIZE_INDEXER_QUERY_KERNEL", unfused_stub)
        qiq.quantize_indexer_query(query)
        assert len(unfused_stub.calls) == 1
        assert unfused_stub.calls[0]["num_rows"] == 21
        assert unfused_stub.calls[0]["grid_size"] == expected_grid
        assert unfused_stub.calls[0]["blocks_per_core"] == 1


@pytest.mark.parametrize(
    ("has_triton", "packed_ops", "width", "pcp_size", "expected"),
    [
        (True, None, 128, 1, True),
        (True, None, 128, 2, False),
        (True, object(), 128, 1, False),
        (True, None, 64, 1, False),
        (False, None, 128, 1, False),
    ],
)
def test_should_register_fused_quant_warmup_skips_pcp_and_ineligible_configs(
    monkeypatch, has_triton, packed_ops, width, pcp_size, expected
):
    monkeypatch.setattr(indexer_module, "HAS_TRITON", has_triton)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size),
    )
    assert indexer_module._should_register_fused_quant_warmup(packed_ops, width, vllm_config) is expected


def test_deepseek_v41_indexer_init_skips_fused_warmup_when_pcp_enabled(monkeypatch):
    monkeypatch.setattr(indexer_module, "HAS_TRITON", True)
    monkeypatch.setattr(indexer_module.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None)
    monkeypatch.setattr(indexer_module, "register_indexer_warmup", lambda *a, **kw: None)
    monkeypatch.setattr(indexer_module, "ReplicatedLinear", lambda *a, **kw: torch.nn.Identity())
    unfused_warmup = Mock()
    fused_warmup = Mock()
    monkeypatch.setattr(indexer_module._QUANTIZE_INDEXER_QUERY_KERNEL, "register_warmup", unfused_warmup)
    monkeypatch.setattr(
        indexer_module._FUSED_QUANTIZE_INDEXER_QUERY_AND_WEIGHTS_KERNEL, "register_warmup", fused_warmup
    )

    cfg = SimpleNamespace(
        index_n_heads=32,
        index_head_dim=128,
        qk_rope_head_dim=64,
        index_topk=512,
        q_lora_rank=1280,
        hidden_size=5120,
    )
    pcp_vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=16384),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2),
    )
    indexer_module.DeepseekV41Indexer(
        cfg,
        owns_k=False,
        vllm_config=pcp_vllm_cfg,
        prefix="model.layers.0.indexer",
        compress_ratio=2,
        main_q_projection=SimpleNamespace(),
    )
    unfused_warmup.assert_called_once_with(pcp_vllm_cfg)
    fused_warmup.assert_not_called()

    non_pcp_vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=16384),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )
    indexer_module.DeepseekV41Indexer(
        cfg,
        owns_k=False,
        vllm_config=non_pcp_vllm_cfg,
        prefix="model.layers.0.indexer",
        compress_ratio=2,
        main_q_projection=SimpleNamespace(),
    )
    fused_warmup.assert_called_once_with(non_pcp_vllm_cfg)


@pytest.mark.parametrize(
    ("packed_ops", "width", "device_type", "ndim", "tokens", "expected"),
    [
        (None, 128, "npu", 3, 4, True),
        (object(), 128, "npu", 3, 4, False),
        (None, 64, "npu", 3, 4, False),
        (None, 128, "cpu", 3, 4, False),
        (None, 128, "npu", 2, 4, False),
        (None, 128, "npu", 3, 0, False),
    ],
)
def test_indexer_supports_fused_quant_and_weights_gate(
    monkeypatch, packed_ops, width, device_type, ndim, tokens, expected
):
    monkeypatch.setattr(indexer_module, "HAS_TRITON", True)
    indexer = indexer_module.DeepseekV41Indexer.__new__(indexer_module.DeepseekV41Indexer)
    indexer.packed_cache_ops = packed_ops
    shape = (tokens, 32, width) if ndim == 3 else (tokens, width)
    query = SimpleNamespace(device=SimpleNamespace(type=device_type), ndim=ndim, shape=shape)
    hidden_states = SimpleNamespace(shape=(tokens, 512))
    assert indexer.supports_fused_quant_and_weights(query, hidden_states) is expected
