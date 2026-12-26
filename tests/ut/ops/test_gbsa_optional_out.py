# SPDX-License-Identifier: Apache-2.0
"""An installed native superset must not imply a newer Python GBSA ABI."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.gbsa import GBSAQuantMode
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)


@pytest.mark.parametrize("python_out", [False, True])
@pytest.mark.parametrize("native_out", [False, True])
def test_gbsa_optional_output_abi(python_out, native_out):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/gbsa.py"
    module = ast.parse(source.read_text())
    module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    calls = []

    def legacy(query, *args, **kwargs):
        assert "out" not in kwargs
        calls.append("legacy")
        return torch.full_like(query, 7), None

    def modern(query, *args, out=None, **kwargs):
        calls.append("out" if out is not None else "allocated")
        result = torch.full_like(query, 7) if out is None else out.fill_(7)
        return result, None

    class TorchProxy:
        ops = SimpleNamespace(
            _C_ascend=SimpleNamespace(**({"npu_generic_block_sparse_attention_out": True} if native_out else {}))
        )

        def __getattr__(self, name):
            return getattr(torch, name)

    namespace = {
        "torch": TorchProxy(),
        "GBSA_COMPRESS_RATIO": GBSA_COMPRESS_RATIO,
        "GBSA_PAGE_SIZE": GBSA_PAGE_SIZE,
        "GBSA_RESIDUAL_TOKENS": GBSA_RESIDUAL_TOKENS,
        "MXFP8_HEAD_DIM": MXFP8_HEAD_DIM,
        "GBSAQuantMode": GBSAQuantMode,
        "resolve_qsa_kv_layout": resolve_qsa_kv_layout,
        "generic_block_sparse_attention": modern if python_out else legacy,
        "generic_block_sparse_attention_metadata": lambda *args, **kwargs: torch.empty(0),
        "prepare_qsa_gbsa_inputs": lambda *args, used_q_out=None, saved_row_lengths=False: (
            None,
            None,
            None,
            None,
            None,
        ),
    }
    exec(compile(module, str(source), "exec"), namespace)
    query = torch.zeros((1, 2, 128), dtype=torch.bfloat16)
    cache = torch.zeros((1, 128, 1, 128), dtype=query.dtype)
    output = torch.empty_like(query)
    result = namespace["qsa_gbsa_attention"](
        query,
        cache,
        cache,
        torch.zeros((1, 4), dtype=torch.int32),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        torch.ones(1, dtype=torch.int32),
        output,
    )
    assert result is output
    assert torch.equal(output, torch.full_like(output, 7))
    assert calls == (["out"] if python_out and native_out else ["allocated"] if python_out else ["legacy"])


@pytest.mark.parametrize("python_out", [False, True])
@pytest.mark.parametrize("native_out", [False, True])
def test_union_gbsa_optional_output_abi(python_out, native_out, monkeypatch):
    from vllm_ascend.models.qwen4_exp import gbsa_union

    calls = []

    def legacy(query, *args, **kwargs):
        assert "out" not in kwargs
        calls.append("legacy")
        return torch.full_like(query, 7), None

    def modern(query, *args, out=None, **kwargs):
        calls.append("out" if out is not None else "allocated")
        return (out.fill_(7) if out is not None else torch.full_like(query, 7)), None

    class TorchProxy:
        ops = SimpleNamespace(
            _C_ascend=SimpleNamespace(**({"npu_generic_block_sparse_attention_out": True} if native_out else {}))
        )

        def __getattr__(self, name):
            return getattr(torch, name)

    monkeypatch.setattr(gbsa_union, "torch", TorchProxy())
    query = torch.zeros((1, 2, 128), dtype=torch.bfloat16)
    cache = torch.zeros((1, 128, 1, 128), dtype=query.dtype)
    output = torch.empty_like(query)
    ops = SimpleNamespace(
        generic_block_sparse_attention=modern if python_out else legacy,
        generic_block_sparse_attention_metadata=lambda *args, **kwargs: torch.empty(0),
    )
    result = gbsa_union._run_union_gbsa(
        ops,
        query,
        cache,
        cache,
        (torch.zeros((1, 1)),) * 3,
        torch.arange(2),
        torch.ones(1),
        torch.zeros((1, 1)),
        output,
        max_query_length=1,
    )
    assert result is output
    assert torch.equal(output, torch.full_like(output, 7))
    assert calls == (["out"] if python_out and native_out else ["allocated"] if python_out else ["legacy"])


@pytest.mark.parametrize("mode", [4, 6, 7])
@pytest.mark.parametrize("prefills", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_native_union_mixed_batch(monkeypatch, mode, prefills, dtype, out_dtype):
    from vllm_ascend.ops.triton.qwen4_exp import mxfp4

    mx = mode != 7
    from vllm_ascend.models.qwen4_exp import attention_dispatch as dispatch
    from vllm_ascend.models.qwen4_exp import gbsa_union
    from vllm_ascend.ops import gbsa as ops

    # A decode row followed by one or two prefills. Physical pages are nonsequential.
    rows = 1 + 2 * prefills
    query = torch.zeros(rows, 2, 256, dtype=dtype)
    payload = torch.float8_e4m3fn if mx else torch.int8
    if mode == 4:
        payload = torch.uint8
    cache = torch.zeros(4, 1, 128, 128 if mode == 4 else 256, dtype=payload)
    scale_type = torch.float8_e8m0fnu if mx else torch.float32
    k = torch.empty((4, 1, 128, 4, 2) if mx else (4, 1, 128), dtype=scale_type)
    v = torch.empty((4, 1, 2, 256, 2) if mx else (1, 256), dtype=scale_type)
    scales = gbsa_union.UnionScales(k, v, None if mx else torch.tensor([127.0]), is_c4=mode == 4)
    table = torch.tensor([[3], [0], [2]][: prefills + 1], dtype=torch.int32)
    lengths = torch.tensor([8] * (prefills + 1), dtype=torch.int32)
    starts = torch.tensor([0, 1, 3, 5][: prefills + 2])
    plan = dispatch.build_qsa_request_plan(starts, rows, torch.tensor([False] + [True] * prefills))
    plan = dispatch.prepare_qsa_union_batches(plan, lengths, table, candidate_slots=1)

    def quantize(q, **kwargs):
        assert q.dtype == dtype
        if mode == 4:
            if dtype == torch.bfloat16:
                assert kwargs["scale_alg"] == 2
            q = q[..., ::2]
        else:
            assert kwargs == ({"dst_type": payload} if mx else {})
        shape = (*q.shape[:2], 4, 2) if mx else q.shape[:2]
        scale = torch.zeros(shape, dtype=torch.uint8 if mx else torch.float32)
        if mode == 4 and dtype == torch.float16:
            scale = scale.view(torch.float8_e8m0fnu)
        return q.to(payload), scale

    monkeypatch.setattr(mxfp4, "quantize_qsa_mxfp4", quantize)
    monkeypatch.setattr(gbsa_union, "quantize_qsa_query", quantize)
    monkeypatch.setattr(
        gbsa_union, "torch_npu", SimpleNamespace(npu_dynamic_mx_quant=quantize, float4_e2m1fn_x2=object())
    )
    packed = tuple(torch.ones((1, prefills, 1), dtype=torch.int32) for _ in range(3))
    monkeypatch.setattr(gbsa_union, "_cann_union_inputs", lambda *_: packed)
    metadata = Mock(return_value=torch.empty(0))
    attention = Mock(return_value=(torch.full_like(query[1:], 13, dtype=out_dtype), None))
    decode = Mock(side_effect=lambda *args, **kw: args[8].fill_(7))
    monkeypatch.setattr(ops, "generic_block_sparse_attention_metadata", metadata)
    monkeypatch.setattr(ops, "generic_block_sparse_attention", attention)
    monkeypatch.setattr(dispatch, "qsa_gbsa_attention", decode)
    out = torch.empty_like(query, dtype=out_dtype)
    dispatch.dispatch_qsa_attention(
        query,
        cache,
        cache,
        torch.zeros(rows, 4),
        table,
        torch.arange(prefills + 1).repeat_interleave(starts.diff()),
        torch.arange(rows),
        lengths,
        out,
        plan,
        scales=scales,
    )
    metadata.assert_called_once()
    attention.assert_called_once()
    args, kw = attention.call_args
    assert args[0].dtype == payload and args[1] is cache and args[2] is cache
    assert args[3] is packed[0] and args[4] is packed[1] and kw["attn_mask"] is packed[2]
    assert args[5] == metadata.call_args.args[5] == [8, 4]
    for attrs in (kw, metadata.call_args.kwargs):
        assert (attrs["mask_mode"], attrs["residual_block_mode"], attrs["quant_mode"]) == (3, 0, mode)
    assert torch.equal(kw["block_table"], table[1:])
    assert kw["q_dequant_scale"].dtype == scale_type
    assert kw["k_dequant_scale"] is k and kw["v_dequant_scale"] is v and kw["p_quant_scale"] is scales.p
    assert kw["attention_out_dtype"] == out_dtype
    assert "out" not in kw
    decode.assert_called_once()
    assert decode.call_args.args[0].dtype == (payload if mx else dtype)
    assert decode.call_args.kwargs["k_scale"] is k and ("q_scale" in decode.call_args.kwargs) == mx
    assert (out[0] == 7).all() and (out[1:] == 13).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_int8_decode_query_and_output_dtypes(monkeypatch, dtype, out_dtype):
    from vllm_ascend.models.qwen4_exp import gbsa

    query = torch.ones(1, 2, 256, dtype=dtype)
    cache = torch.zeros(1, 1, 128, 256, dtype=torch.int8)
    output = torch.empty_like(query, dtype=out_dtype)
    lengths = torch.ones(1, dtype=torch.int32)
    table = torch.zeros(1, 1, dtype=torch.int32)
    codes = query.to(torch.int8)
    quant = Mock(return_value=(codes, torch.ones(1, 2)))
    monkeypatch.setattr(gbsa, "quantize_qsa_query", quant)
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", Mock(return_value=(None, None, lengths, None, table)))
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", Mock(return_value=torch.empty(0)))
    attention = Mock(return_value=(torch.full_like(output, 7), None))
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", attention)
    gbsa.qsa_gbsa_attention(
        query, cache, cache, torch.zeros(1, 4), table, lengths - 1, lengths - 1, lengths, output,
        k_scale=torch.ones(1, 1, 128), v_scale=torch.ones(1, 256), p_scale=torch.ones(1),
    )
    assert (output == 7).all()
    quant.assert_called_once_with(query)
    assert attention.call_args.args[0] is codes
    assert attention.call_args.kwargs["attention_out_dtype"] == out_dtype
