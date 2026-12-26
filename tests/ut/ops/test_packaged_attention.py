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

    out, lse = ops._mixed_quant_sparse_flash_mla_impl(q, ori_kv=kv, quant_mode=4, return_softmax_lse=return_lse)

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
    assert kwargs["layout_q"] == "TND"
    assert kwargs["layout_kv"] == "PA_BBND"
    assert kwargs["return_softmax_lse"] is return_lse
    assert out is output
    assert out_lse is lse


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
    assert kwargs["layout_q"] == "TND"
    assert kwargs["layout_kv"] == "PA_BBND"
    assert out.shape == (1024,)


def test_metadata_mode4_and_a5_dispatch(monkeypatch):
    calls = Mock(return_value=torch.ones(1024, dtype=torch.int32))
    monkeypatch.setattr(ops, "_get_dsl_ops", lambda _: (None, calls))
    ori, cmp = torch.ones((7, 1), dtype=torch.int32), torch.zeros((7, 1), dtype=torch.int32)
    result = ops.mixed_quant_sparse_flash_mla_metadata(
        ori,
        cmp,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=4,
        ori_topk=512,
        cmp_topk=512,
        cmp_ratio=2,
    )
    assert result.shape == (1024,) and calls.call_args.args == ()
    kwargs = calls.call_args.kwargs
    assert kwargs["ori_topk_length"] is ori and kwargs["cmp_topk_length"] is cmp
    assert (kwargs["quant_mode"], kwargs["ori_topk"], kwargs["cmp_topk"], kwargs["cmp_ratio"]) == (4, 512, 512, 2)

    cann = Mock(return_value=torch.ones(1024, dtype=torch.int32))
    monkeypatch.setattr(ops, "_get_cann_mqsmla_metadata_op", lambda: cann)
    result = ops.mixed_quant_sparse_flash_mla_metadata(
        ori,
        cmp,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        ori_topk=512,
        cmp_topk=512,
        cmp_ratio=2,
    )
    assert result.shape == (1024,)
    args, kwargs = cann.call_args
    assert args == (64, 1, 512, 1)
    assert kwargs["ori_topk_length"] is ori and kwargs["cmp_topk_length"] is cmp
    assert kwargs["ori_topk"] == 512 and kwargs["cmp_topk"] == 512
    assert "cmp_ratio" not in kwargs


def test_attention_mode4_out_retry_and_supported_dispatch(monkeypatch):
    calls = []
    q = torch.empty((7, 64, 512), dtype=torch.bfloat16)
    out, lse = torch.empty_like(q), torch.empty((1, 7, 64), dtype=torch.float32)
    reject_out = True

    def attention(q, **kwargs):
        calls.append(kwargs)
        if "out" in kwargs:
            if reject_out:
                raise TypeError("unexpected keyword argument 'out'")
            kwargs["out"].fill_(1)
            kwargs["lse"].fill_(2)
            return
        return out, lse

    monkeypatch.setattr(ops, "_get_dsl_ops", lambda _: (attention, None))
    monkeypatch.setattr(ops, "_retire_eager_temporaries", lambda *_: None)
    monkeypatch.setattr(ops, "_DSL_ATTENTION_TAKES_OUT", [True])
    output, softmax_lse = ops._mixed_quant_sparse_flash_mla_impl(q, quant_mode=4, rope_head_dim=64, cmp_ratio=2)
    assert output is out and softmax_lse is lse and len(calls) == 2
    assert {"out", "lse"} <= set(calls[0]) and calls[0]["cmp_ratio"] == 2
    assert "out" not in calls[1] and "lse" not in calls[1] and calls[1]["rope_head_dim"] == 64
    assert ops._DSL_ATTENTION_TAKES_OUT[0] is False

    calls.clear()
    reject_out = False
    monkeypatch.setattr(ops, "_DSL_ATTENTION_TAKES_OUT", [True])
    output, softmax_lse = ops._mixed_quant_sparse_flash_mla_impl(
        q,
        ori_kv=torch.empty((3, 128, 1, 584), dtype=torch.uint8),
        quant_mode=4,
        rope_head_dim=64,
        return_softmax_lse=True,
    )
    assert len(calls) == 1 and "cmp_ratio" not in calls[0]
    assert output is calls[0]["out"] and softmax_lse is calls[0]["lse"]
    assert torch.all(output == 1) and torch.all(softmax_lse == 2)


def test_delivered_loader_prefers_colocated_metadata_and_mode4_qli(monkeypatch):
    compute_module = ModuleType("delivered_compute")
    attention, metadata = object(), object()
    compute_module.mixed_quant_sparse_flash_mla = attention  # type: ignore[attr-defined]
    compute_module.mixed_quant_sparse_flash_mla_metadata = metadata  # type: ignore[attr-defined]
    monkeypatch.setattr(ops, "_import_dsl_module", lambda candidates, attr: compute_module)
    monkeypatch.setattr(ops, "_smla_quant_mode", lambda: 4)
    ops._get_dsl_ops.cache_clear()
    try:
        assert ops._get_dsl_ops("mixed_quant_sparse_flash_mla") == (attention, metadata)
    finally:
        ops._get_dsl_ops.cache_clear()

    delivered, cann = (object(), object()), (object(), object())
    monkeypatch.setattr(ops, "_get_dsl_ops", lambda name: delivered)
    monkeypatch.setattr(ops, "_get_cann_qli_ops", lambda: cann)
    monkeypatch.setattr(ops, "_smla_quant_mode", lambda: 1)
    assert ops._get_qli_ops() == cann
    monkeypatch.setattr(ops, "_smla_quant_mode", lambda: 4)
    assert ops._get_qli_ops() == delivered


def test_delivered_indexer_metadata_uses_keyword_pair(monkeypatch):
    seen: dict[str, object] = {}

    def qli_metadata(num_heads_q, quant_mode, cmp_ratio, **extra):
        assert not extra
        seen.update(num_heads_q=num_heads_q, quant_mode=quant_mode, cmp_ratio=cmp_ratio)
        return torch.ones(2048, dtype=torch.int32)

    monkeypatch.setattr(ops, "_get_qli_ops", lambda: (None, qli_metadata))
    monkeypatch.setattr(ops, "_DROPPED_WARNED", {})
    monkeypatch.setattr(ops, "_smla_quant_mode", lambda: 4)
    with pytest.warns(UserWarning, match="does not accept"):
        result = ops.quant_lightning_indexer_metadata(
            num_heads_q=64,
            num_heads_k=1,
            head_dim=128,
            topk=512,
            cmp_ratio=2,
            candidate_topk_blocks=-1,
            candidate_block_size=-1,
        )
    assert result.shape == (2048,) and seen == {"num_heads_q": 64, "quant_mode": 5, "cmp_ratio": 2}

    seen.clear()
    lengths = torch.ones(4, dtype=torch.int32)

    def qsli_metadata(num_heads_q, quant_mode, candidate_block_length, candidate_block_size, **extra):
        assert not extra
        seen.update(
            num_heads_q=num_heads_q,
            quant_mode=quant_mode,
            candidate_block_length=candidate_block_length,
            candidate_block_size=candidate_block_size,
        )
        return torch.ones(2048, dtype=torch.int32)

    monkeypatch.setattr(ops, "_get_dsl_ops", lambda name: (None, qsli_metadata))
    with pytest.warns(UserWarning, match="does not accept"):
        result = ops.quant_sparse_lightning_indexer_metadata(
            lengths,
            num_heads_q=64,
            num_heads_k=1,
            head_dim=128,
            topk=512,
            quant_mode=5,
            candidate_block_size=8,
        )
    assert result.shape == (2048,)
    assert seen == {
        "num_heads_q": 64,
        "quant_mode": 5,
        "candidate_block_length": lengths,
        "candidate_block_size": 8,
    }
