# SPDX-License-Identifier: Apache-2.0
"""Numerical and replay validation of the caller-owned QSA GBSA output."""

import importlib

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.gbsa import generic_block_sparse_attention, generic_block_sparse_attention_metadata

importlib.import_module("vllm_ascend.vllm_ascend_C")


@pytest.mark.parametrize("empty_selection", [False, True])
@pytest.mark.parametrize("tokens", [1, 32])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask_mode", [1, 3])
@torch.inference_mode()
def test_qsa_gbsa_out_and_replay(tokens, dtype, mask_mode, empty_selection):
    # One compressed group exposes the first four KV tokens to each query.
    heads, dim = 12, 256
    q = torch.randn(tokens, heads, dim, device="npu", dtype=dtype)
    k = torch.randn(1, 128, 1, dim, device="npu", dtype=dtype)
    v = torch.randn_like(k)
    idx = torch.zeros(1, tokens, 1, device="npu", dtype=torch.int32)
    count = torch.ones(1, tokens, device="npu", dtype=torch.int32)
    cu_q = torch.arange(tokens + 1, device="npu", dtype=torch.int64)
    used_kv = torch.full((tokens,), 128, device="npu", dtype=torch.int32)
    table = torch.zeros(tokens, 1, device="npu", dtype=torch.int32)
    attrs = dict(cu_seqlens_q=cu_q, seqused_kv=used_kv, softmax_precision=0)
    block_shape = [1, 4]
    mask = None
    max_query_len = 1
    if mask_mode == 3:
        groups = (tokens + 7) // 8
        idx = torch.full((1, groups, 8), -1, device="npu", dtype=torch.int32)
        idx[:, :, 0] = 0
        count = torch.ones(1, groups, device="npu", dtype=torch.int32)
        mask = torch.zeros(1, groups, 32, device="npu", dtype=torch.int32)
        mask[:, :, :4] = (1 << min(tokens, 8)) - 1
        cu_q = torch.tensor([0, tokens], device="npu", dtype=torch.int64)
        used_kv = torch.tensor([128], device="npu", dtype=torch.int32)
        table = torch.zeros(1, 1, device="npu", dtype=torch.int32)
        attrs.update(cu_seqlens_q=cu_q, seqused_kv=used_kv)
        block_shape = [8, 4]
        max_query_len = tokens
    if empty_selection:
        count.zero_()
        if mask is not None:
            mask.zero_()
    attrs["mask_mode"] = mask_mode
    metadata = generic_block_sparse_attention_metadata(
        idx,
        count,
        heads,
        1,
        dim,
        block_shape,
        max_seqlen_q=max_query_len,
        max_seqlen_kv=128,
        **attrs,
    )
    output = torch.full_like(q, float("nan"))
    assert hasattr(torch.ops._C_ascend, "npu_generic_block_sparse_attention_out"), "Rebuild the v3 C++ extension first"

    def run():
        result, _ = generic_block_sparse_attention(
            q,
            k,
            v,
            idx,
            count,
            block_shape,
            metadata=metadata,
            attn_mask=mask,
            block_table=table,
            softmax_scale=dim**-0.5,
            out=output,
            **attrs,
        )
        assert result is output

    def check():
        assert torch.isfinite(output).all(), "native output left unwritten elements"
        if empty_selection:
            torch.testing.assert_close(output, torch.zeros_like(output), rtol=0, atol=0)
            return
        scores = torch.einsum("thd,kd->thk", q.float(), k[0, :4, 0].float()) * dim**-0.5
        expected = torch.einsum("thk,kd->thd", scores.softmax(-1), v[0, :4, 0].float()).to(dtype)
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)

    run()
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    q.copy_(torch.randn_like(q))
    graph.replay()
    torch.npu.synchronize()
    check()
