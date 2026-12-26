# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Test packaged operator dispatcher contracts without the DSL compiler."""

import sys
from types import ModuleType
from unittest.mock import Mock, call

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


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_attention_retires_eager_dsl_stream_uses(monkeypatch, capturing, return_lse):
    calls = Mock()
    calls.is_capturing.return_value = capturing
    stream = calls.current_stream.return_value
    npu_utils = ModuleType("torch_npu.npu.utils")
    monkeypatch.setattr(npu_utils, "_erase_stream", calls.erase_stream, raising=False)
    monkeypatch.setitem(sys.modules, npu_utils.__name__, npu_utils)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", calls.is_capturing)
    monkeypatch.setattr(torch.npu, "current_stream", calls.current_stream)
    monkeypatch.setattr(ops, "_get_dsl_ops", lambda _: (calls.attention, None))
    q = torch.empty((7, 64, 512), dtype=torch.bfloat16)
    kv = torch.empty((3, 128, 1, 584), dtype=torch.uint8)

    out, lse = ops._mixed_quant_sparse_flash_mla_impl(q, ori_kv=kv, quant_mode=0, return_softmax_lse=return_lse)

    assert calls.attention.call_args.args[0] is q
    assert calls.attention.call_args.kwargs["out"] is out
    assert calls.attention.call_args.kwargs["lse"] is lse
    assert lse.shape == ((1, 7, 64) if return_lse else (0,))
    submitted = calls.attention.call_args
    expected = [call.attention(*submitted.args, **submitted.kwargs), call.is_capturing()]
    if not capturing:
        expected.extend(
            [
                call.current_stream(q.device),
                call.current_stream().record_event(),
                call.current_stream().wait_event(stream.record_event.return_value),
                call.erase_stream(q, stream),
                call.erase_stream(out, stream),
            ]
        )
    assert calls.mock_calls == expected


def test_repo_mqsmla_metadata_adapter_bridges_mode4(monkeypatch):
    captured = {}

    def fake_repo_metadata(**kwargs):
        captured["kwargs"] = kwargs
        return torch.zeros(1024, dtype=torch.int32)

    monkeypatch.setattr(ops, "_try_get_repo_mqsmla_ops", lambda: (None, fake_repo_metadata))
    lengths = torch.zeros((4, 1), dtype=torch.int32)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    out = torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla_metadata(
        lengths,
        lengths,
        cu_seqlens_q=cu,
        batch_size=None,
        max_seqlen_q=4,
        max_seqlen_ori_kv=128,
        max_seqlen_cmp_kv=512,
        num_heads_q=8,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=4,
        ori_topk=128,
        cmp_topk=512,
        rope_head_dim=64,
        cmp_ratio=2,
        ori_mask_mode=0,
        cmp_mask_mode=0,
        ori_win_left=-1,
        ori_win_right=-1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    )
    assert out.shape == (1024,)
    kw = captured["kwargs"]
    assert kw["quant_mode"] == 1  # mode 4 compute shares the mode 1 scheduler
    assert kw["batch_size"] == 1
    assert (kw["ori_topk"], kw["cmp_topk"]) == (128, 512)
    assert (kw["rope_head_dim"], kw["cmp_ratio"]) == (64, 2)
    assert kw["ori_topk_length"] is lengths and kw["cmp_topk_length"] is lengths

    # has_cmp_kv=False drops the unused cmp length tensor for the repo op.
    torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla_metadata(
        lengths,
        lengths,
        cu_seqlens_q=cu,
        num_heads_q=8,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=4,
        ori_topk=128,
        cmp_topk=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=False,
    )
    kw = captured["kwargs"]
    assert kw["cmp_topk_length"] is None and kw["cmp_topk"] == 0


def test_repo_mqsmla_compute_adapter_routes_mode4(monkeypatch):
    captured = {}

    def fake_repo_attention(q, quant_mode, **kwargs):
        captured["q"] = q
        captured["quant_mode"] = quant_mode
        captured["kwargs"] = kwargs
        return q, torch.empty((0,), dtype=torch.float32)

    monkeypatch.setattr(ops, "_try_get_repo_mqsmla_ops", lambda: (fake_repo_attention, None))
    q = torch.zeros((3, 8, 512), dtype=torch.bfloat16)
    kv = torch.zeros((2, 128, 1, 544), dtype=torch.uint8)
    metadata = torch.zeros(1024, dtype=torch.int32)
    out, lse = ops._mixed_quant_sparse_flash_mla_impl(
        q,
        ori_kv=kv,
        metadata=metadata,
        quant_mode=4,
        softmax_scale=0.5,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=False,
    )
    assert out is q and lse.shape == (0,)
    assert captured["q"] is q and captured["quant_mode"] == 4
    kw = captured["kwargs"]
    assert kw["ori_kv"] is kv and kw["metadata"] is metadata
    assert kw["rope_head_dim"] == 64 and kw["softmax_scale"] == 0.5
    assert kw["topk_value_mode"] == 1


def test_mode4_tp1_falls_back_to_dsl_mode1_when_repo_ops_missing(monkeypatch):
    meta_calls = {}
    compute_calls = {}

    def fake_dsl_metadata(*args, **kwargs):
        meta_calls["kwargs"] = kwargs
        return torch.zeros(1024, dtype=torch.int32)

    def fake_dsl_attention(q, **kwargs):
        compute_calls["q"] = q
        compute_calls["kwargs"] = kwargs

    monkeypatch.setattr(ops, "_try_get_repo_mqsmla_ops", lambda: None)
    monkeypatch.setattr(ops, "_get_dsl_ops", lambda _: (fake_dsl_attention, fake_dsl_metadata))
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)

    lengths = torch.zeros((4, 1), dtype=torch.int32)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    meta = torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla_metadata(
        lengths,
        lengths,
        cu_seqlens_q=cu,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=4,
    )
    assert meta.shape == (1024,)
    assert meta_calls["kwargs"]["quant_mode"] == 1

    q = torch.zeros((3, 64, 512), dtype=torch.bfloat16)
    kv = torch.zeros((2, 128, 1, 544), dtype=torch.uint8)
    out, lse = ops._mixed_quant_sparse_flash_mla_impl(
        q,
        ori_kv=kv,
        metadata=meta,
        quant_mode=4,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=False,
    )
    assert out.shape == q.shape and lse.shape == (0,)
    assert compute_calls["q"] is q
    assert compute_calls["kwargs"]["quant_mode"] == 1


def test_mode4_sharded_heads_raise_clear_error_when_repo_ops_missing(monkeypatch):
    monkeypatch.setattr(ops, "_try_get_repo_mqsmla_ops", lambda: None)
    lengths = torch.zeros((4, 1), dtype=torch.int32)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cann_ops_transformer.mixed_quant_sparse_flash_mla"):
        torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla_metadata(
            lengths,
            lengths,
            cu_seqlens_q=cu,
            num_heads_q=8,
            num_heads_kv=1,
            head_dim=512,
            quant_mode=4,
        )

    q = torch.zeros((3, 8, 512), dtype=torch.bfloat16)
    kv = torch.zeros((2, 128, 1, 544), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="cann_ops_transformer.mixed_quant_sparse_flash_mla"):
        ops._mixed_quant_sparse_flash_mla_impl(
            q,
            ori_kv=kv,
            quant_mode=4,
            layout_q="TND",
            layout_kv="PA_BBND",
        )


def test_non_mode4_routes_both_metadata_and_compute_to_dsl(monkeypatch):
    repo_called = False

    def fail_repo(*args, **kwargs):
        nonlocal repo_called
        repo_called = True
        raise AssertionError("repo_ops should not be used for non-mode-4 calls")

    dsl_meta_kw = {}
    dsl_compute_kw = {}

    def fake_dsl_metadata(*args, **kwargs):
        dsl_meta_kw.update(kwargs)
        return torch.zeros(1024, dtype=torch.int32)

    def fake_dsl_attention(q, **kwargs):
        dsl_compute_kw.update(kwargs)

    monkeypatch.setattr(ops, "_try_get_repo_mqsmla_ops", lambda: (fail_repo, fail_repo))
    monkeypatch.setattr(ops, "_get_dsl_ops", lambda _: (fake_dsl_attention, fake_dsl_metadata))
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)

    lengths = torch.zeros((4, 1), dtype=torch.int32)
    meta = torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla_metadata(
        lengths,
        lengths,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
    )
    assert meta.shape == (1024,)
    assert dsl_meta_kw["quant_mode"] == 1

    q = torch.zeros((3, 64, 512), dtype=torch.bfloat16)
    kv = torch.zeros((2, 128, 1, 544), dtype=torch.uint8)
    ops._mixed_quant_sparse_flash_mla_impl(q, ori_kv=kv, metadata=meta, quant_mode=1)
    assert dsl_compute_kw["quant_mode"] == 1
    assert not repo_called
