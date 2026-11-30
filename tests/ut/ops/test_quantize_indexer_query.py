# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for fused indexer query quantization and weight scaling."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import indexer as indexer_module
from vllm_ascend.ops.triton import quantize_indexer_query as qiq


def _reference_quantize_and_scale(
    query: torch.Tensor,
    raw_weights: torch.Tensor,
    weights_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference matching the Triton FP16-rounded scale quantization and weight cast."""
    q_fp32 = query.float()
    abs_max = q_fp32.abs().amax(dim=-1)
    scale = (abs_max / 127.0).to(torch.float16).to(torch.float32)
    scale = torch.clamp(scale, min=2.0**-24)
    normalized = q_fp32 / scale.unsqueeze(-1)
    quantized = torch.round(normalized).clamp(-127.0, 127.0).to(torch.int8)
    out_weights = (raw_weights.float() * float(weights_scale)).to(torch.float16)
    return quantized, scale.to(torch.float16), out_weights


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


def test_launch_fused_indexer_quant_and_weights_handles_empty_and_dispatches(monkeypatch):
    empty_q = torch.empty((0, 32, 128), dtype=torch.bfloat16)
    empty_w = torch.empty((0, 32), dtype=torch.bfloat16)
    q_out, s_out, w_out = qiq.launch_fused_indexer_quant_and_weights(empty_q, empty_w, 0.015625)
    assert q_out.shape == (0, 32, 128) and q_out.dtype == torch.int8
    assert s_out.shape == (0, 32) and s_out.dtype == torch.float16
    assert w_out.shape == (0, 32) and w_out.dtype == torch.float16

    recorded = {}

    def _fake_kernel_call(**kwargs):
        recorded.update(kwargs)
        ref_q, ref_s, ref_w = _reference_quantize_and_scale(
            kwargs["query"], kwargs["raw_weights"], kwargs["weights_scale"]
        )
        kwargs["quantized"].copy_(ref_q)
        kwargs["scale"].copy_(ref_s)
        kwargs["out_weights"].copy_(ref_w)

    monkeypatch.setattr(qiq, "get_vectorcore_num", lambda: 40)
    monkeypatch.setattr(qiq, "_FUSED_QUANTIZE_INDEXER_QUERY_AND_WEIGHTS_KERNEL", _fake_kernel_call)

    torch.manual_seed(7)
    # Non-multiple of BLOCK_ROWS=16 (3 * 7 = 21 rows) including an all-zero row.
    query = torch.randn((3, 7, 128), dtype=torch.bfloat16)
    query[1, 3].zero_()
    raw_weights = torch.randn((3, 7), dtype=torch.bfloat16)
    weights_scale = 128.0**-0.5 * 32.0**-0.5

    q_out, s_out, w_out = qiq.launch_fused_indexer_quant_and_weights(query, raw_weights, weights_scale)

    assert recorded["num_rows"] == 21
    assert recorded["grid_size"] == 2
    assert recorded["blocks_per_core"] == 1
    assert recorded["weights_scale"] == pytest.approx(weights_scale)
    ref_q, ref_s, ref_w = _reference_quantize_and_scale(query, raw_weights, weights_scale)
    assert torch.equal(q_out, ref_q)
    assert torch.equal(s_out, ref_s)
    assert torch.equal(w_out, ref_w)
    # All-zero row keeps MIN_SCALE so division stays well-defined.
    assert s_out[1, 3].item() == pytest.approx(2.0**-24)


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
