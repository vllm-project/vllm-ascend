# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Test packaged operator dispatcher contracts without the DSL compiler."""

from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import packaged_attention as ops


@pytest.mark.parametrize("return_value,candidate_blocks", [(False, -1), (True, 2048)])
def test_indexer_meta_pipeline(return_value, candidate_blocks):
    q = torch.empty((7, 32, 64), dtype=torch.uint8, device="meta")
    k = torch.empty((3, 128, 1, 72), dtype=torch.uint8, device="meta")
    w = torch.empty((7, 32), dtype=torch.float32, device="meta")
    scale = torch.empty((7, 32, 1), dtype=torch.float32, device="meta")
    k_scale = torch.empty((3, 128, 1), dtype=torch.float32, device="meta")
    indices, values, candidates, lengths = ops.quant_lightning_indexer(
        q,
        k,
        w,
        scale,
        k_scale,
        512,
        0,
        layout_k="PA_BBND",
        return_value=return_value,
        candidate_topk_blocks=candidate_blocks,
        candidate_block_size=8,
    )
    assert indices.shape == (7, 1, 512)
    assert indices.dtype == torch.int32
    assert values.shape == ((7, 1, 512) if return_value else (0,))
    assert values.dtype == torch.bfloat16
    assert all(t.device.type == "meta" for t in (indices, values, candidates, lengths))
    assert candidates.dtype == lengths.dtype == torch.int32
    if candidate_blocks < 0:
        assert candidates.shape == lengths.shape == (0,)
        return

    assert candidates.shape == (7, 1, 2048)
    assert lengths.shape == (7, 1)
    sparse_indices, sparse_values = ops.quant_sparse_lightning_indexer(
        q,
        k,
        w,
        scale,
        candidates,
        lengths,
        512,
        0,
        8,
        descale_k=k_scale,
        layout_k="PA_BBND",
        return_value=return_value,
    )
    assert sparse_indices.shape == indices.shape
    assert sparse_indices.dtype == indices.dtype
    assert sparse_values.shape == values.shape
    assert sparse_values.dtype == values.dtype
    assert sparse_indices.device.type == sparse_values.device.type == "meta"


@pytest.mark.parametrize(
    "name",
    [
        "quant_lightning_indexer_metadata",
        "quant_sparse_lightning_indexer_metadata",
        "mixed_quant_sparse_flash_mla_metadata",
    ],
)
def test_metadata_meta_abi(name):
    lengths = torch.empty((7, 1), dtype=torch.int32, device="meta")
    cu = torch.empty((3,), dtype=torch.int32, device="meta")
    if name == "mixed_quant_sparse_flash_mla_metadata":
        metadata = getattr(ops, name)(
            lengths,
            lengths,
            cu_seqlens_q=cu,
            num_heads_q=64,
            num_heads_kv=1,
            head_dim=512,
            quant_mode=0,
        )
    else:
        kwargs = dict(cu_seqlens_q=cu, num_heads_q=32, num_heads_k=1, head_dim=128, topk=512)
        if name == "quant_sparse_lightning_indexer_metadata":
            kwargs.update(candidate_block_length=lengths, quant_mode=0, candidate_block_size=8)
        metadata = getattr(ops, name)(**kwargs)
    assert metadata.shape == (1024,)
    assert metadata.dtype == torch.int32
    assert metadata.device.type == "meta"


@pytest.mark.parametrize("return_lse", [False, True])
def test_attention_meta_outputs(return_lse):
    q = torch.empty((7, 64, 512), dtype=torch.bfloat16, device="meta")
    kv = torch.empty((3, 128, 1, 584), dtype=torch.uint8, device="meta")
    output, lse = ops.mixed_quant_sparse_flash_mla(
        q,
        ori_kv=kv,
        quant_mode=0,
        return_softmax_lse=return_lse,
    )
    assert output.shape == (7, 64, 512)
    assert output.dtype == torch.bfloat16
    assert lse.shape == ((1, 7, 64) if return_lse else (0,))
    assert lse.dtype == torch.float32
    assert output.device.type == lse.device.type == "meta"


@pytest.mark.parametrize(("quant_mode", "expected_quant_mode"), [(1, 4), (2, 2)])
@pytest.mark.parametrize("return_lse", [False, True])
def test_attention_dispatches_to_cann(monkeypatch, return_lse, quant_mode, expected_quant_mode):
    calls = Mock()
    output = torch.empty((7, 64, 512), dtype=torch.bfloat16, device="meta")
    lse = torch.empty((1, 7, 64) if return_lse else (0,), dtype=torch.float32, device="meta")
    calls.return_value = (output, lse)
    monkeypatch.setattr(ops, "_get_cann_mqsmla_op", lambda: calls)

    q = torch.empty((7, 64, 512), dtype=torch.bfloat16, device="meta")
    kv = torch.empty((3, 128, 1, 544), dtype=torch.uint8, device="meta")

    out, out_lse = ops._mixed_quant_sparse_flash_mla_impl(
        q,
        ori_kv=kv,
        quant_mode=quant_mode,
        return_softmax_lse=return_lse,
    )

    args, kwargs = calls.call_args
    assert args[0] is q
    assert args[1] == expected_quant_mode
    assert kwargs["ori_kv"] is kv
    assert kwargs["rope_head_dim"] == 64
    assert kwargs["cmp_ratio"] == 1
    assert kwargs["layout_q"] == "TND"
    assert kwargs["layout_kv"] == "PA_BBND"
    assert kwargs["return_softmax_lse"] is return_lse
    assert out is output
    assert out_lse is lse


def test_attention_and_metadata_forward_cmp_ratio_for_sharded_heads(monkeypatch):
    attn_calls = Mock(
        return_value=(
            torch.empty((3, 8, 512), dtype=torch.bfloat16, device="meta"),
            torch.empty((0,), dtype=torch.float32, device="meta"),
        )
    )
    meta_calls = Mock(return_value=torch.empty((1024,), dtype=torch.int32, device="meta"))
    monkeypatch.setattr(ops, "_get_cann_mqsmla_op", lambda: attn_calls)
    monkeypatch.setattr(ops, "_get_cann_mqsmla_metadata_op", lambda: meta_calls)

    ori = torch.empty((3, 1), dtype=torch.int32, device="meta")
    cmp = torch.empty((3, 1), dtype=torch.int32, device="meta")
    meta_out = ops._mixed_quant_sparse_flash_mla_metadata_impl(
        ori,
        cmp,
        num_heads_q=8,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        batch_size=1,
        ori_topk=128,
        cmp_topk=512,
        cmp_ratio=2,
    )
    assert meta_out.shape == (1024,)
    assert meta_calls.call_args.args == (8, 1, 512, 1)
    assert meta_calls.call_args.kwargs["cmp_ratio"] == 2

    q = torch.empty((3, 8, 512), dtype=torch.bfloat16, device="meta")
    kv = torch.empty((2, 128, 1, 544), dtype=torch.uint8, device="meta")
    ops._mixed_quant_sparse_flash_mla_impl(
        q,
        ori_kv=kv,
        quant_mode=1,
        softmax_scale=0.5,
        cmp_ratio=2,
        return_softmax_lse=False,
    )
    assert attn_calls.call_args.args[1] == 4
    assert attn_calls.call_args.kwargs["cmp_ratio"] == 2

    # Exercise torch.library custom op schema and fake registration with cmp_ratio=2.
    fake_meta = ops.mixed_quant_sparse_flash_mla_metadata(
        ori,
        cmp,
        num_heads_q=8,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        cmp_ratio=2,
    )
    fake_out, fake_lse = ops.mixed_quant_sparse_flash_mla(
        q,
        ori_kv=kv,
        quant_mode=1,
        cmp_ratio=2,
    )
    assert fake_meta.shape == (1024,)
    assert fake_out.shape == q.shape and fake_lse.shape == (0,)


def test_metadata_dispatches_to_cann(monkeypatch):
    calls = Mock()
    calls.return_value = torch.empty((1024,), dtype=torch.int32, device="meta")
    monkeypatch.setattr(ops, "_get_cann_mqsmla_metadata_op", lambda: calls)

    ori = torch.empty((7, 1), dtype=torch.int32, device="meta")
    cmp = torch.empty((7, 1), dtype=torch.int32, device="meta")
    out = ops._mixed_quant_sparse_flash_mla_metadata_impl(
        ori,
        cmp,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        batch_size=4,
        ori_topk=512,
        cmp_topk=2048,
    )

    args, kwargs = calls.call_args
    assert args == (64, 1, 512, 1)
    assert kwargs["ori_topk_length"] is ori
    assert kwargs["cmp_topk_length"] is cmp
    assert kwargs["batch_size"] == 4
    assert kwargs["ori_topk"] == 512
    assert kwargs["cmp_topk"] == 2048
    assert kwargs["cmp_ratio"] == 1
    assert kwargs["layout_q"] == "TND"
    assert kwargs["layout_kv"] == "PA_BBND"
    assert out.shape == (1024,)
