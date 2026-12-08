# SPDX-License-Identifier: Apache-2.0
from unittest import mock

import pytest
import torch

from vllm_ascend.attention.sparse_flash_mla import (
    _ensure_sinks,
    _get_eager_sharedkv_ops,
    _get_sharedkv_ops,
    sharedkv_flash_mla,
    sharedkv_flash_mla_metadata,
    sparse_flash_mla,
    sparse_flash_mla_metadata,
)


@pytest.mark.parametrize("plan_size", [1024, 2048])
def test_sharedkv_eager_dispatch_respects_plan_capacity(plan_size):
    device = mock.Mock(type="npu")
    with (
        mock.patch("vllm_ascend.attention.sparse_flash_mla.enable_custom_op", return_value=True),
        mock.patch("vllm_ascend.attention.utils.get_sparse_flash_mla_plan_buffer_size", return_value=plan_size),
        mock.patch.object(torch.ops, "_C_ascend") as native,
        mock.patch("vllm_ascend.attention.sparse_flash_mla._get_sparse_flash_mla_ops") as toolkit,
    ):
        ops = _get_eager_sharedkv_ops.__wrapped__(device)
        if plan_size == 1024:
            assert ops == (native.npu_sparse_flash_mla_cann, native.npu_sparse_flash_mla_metadata_cann)
        else:
            assert ops is toolkit.return_value


def test_sharedkv_compile_uses_registered_graph_converters():
    with (
        mock.patch.object(torch.compiler, "is_compiling", return_value=True),
        mock.patch("vllm_ascend.attention.sparse_flash_mla._get_sparse_flash_mla_ops") as toolkit,
    ):
        assert _get_sharedkv_ops(torch.empty(0)) is toolkit.return_value


@pytest.mark.parametrize("ratio", [1, 4, 128])
def test_sharedkv_pair_uses_same_paged_lengths(ratio):
    used = torch.tensor([133, 261], dtype=torch.int32)
    cu_q = torch.tensor([0, 2, 3], dtype=torch.int32)
    args = dict(cmp_ratio=ratio, seqused_kv=used, cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_q)
    plan = torch.arange(1024, dtype=torch.int32)
    attention = mock.Mock()
    metadata = mock.Mock(return_value=plan)
    with mock.patch("vllm_ascend.attention.sparse_flash_mla._get_sharedkv_ops", return_value=(attention, metadata)):
        result = sharedkv_flash_mla_metadata(**args, has_cmp_kv=ratio > 1, seqused_q=torch.empty(0), max_seqlen_kv=261)
        sharedkv_flash_mla(torch.empty(0), **args, sinks=torch.ones(4), metadata=result)
    for call in (metadata.call_args, attention.call_args):
        kwargs = call.kwargs
        assert kwargs["cu_seqlens_q"] is cu_q and kwargs["seqused_ori_kv"] is used
        assert kwargs["layout_kv"] == "PA_BBND"
        assert "cu_seqlens_ori_kv" not in kwargs and "seqused_q" not in kwargs
        if ratio > 1:
            torch.testing.assert_close(kwargs["seqused_cmp_kv"], used // ratio)
            torch.testing.assert_close(kwargs["cmp_residual_kv"], used % ratio)
        else:
            assert "seqused_cmp_kv" not in kwargs and "cmp_residual_kv" not in kwargs
    assert metadata.call_args.kwargs["cmp_ratio"] == ratio
    assert attention.call_args.kwargs["cmp_ratio"] == ratio
    assert attention.call_args.kwargs["metadata"] is plan
    assert attention.call_args.kwargs["topk_value_mode"] == 1


def test_sharedkv_dspark_keeps_logical_indices_and_lengths():
    indices = torch.tensor([[[4, 5, -1]]], dtype=torch.int32)
    lengths = torch.tensor([[2]], dtype=torch.int32)
    args = dict(cmp_ratio=1, seqused_kv=torch.tensor([6], dtype=torch.int32), ori_mask_mode=0, ori_topk_length=lengths)
    attention, metadata = mock.Mock(), mock.Mock()
    with mock.patch("vllm_ascend.attention.sparse_flash_mla._get_sharedkv_ops", return_value=(attention, metadata)):
        plan = sharedkv_flash_mla_metadata(**args, has_cmp_kv=False, ori_topk=indices.shape[-1])
        sharedkv_flash_mla(torch.empty(0), **args, ori_sparse_indices=indices, sinks=torch.ones(4), metadata=plan)
    assert metadata.call_args.kwargs["ori_topk"] == 3
    assert metadata.call_args.kwargs["cmp_ratio"] == 1
    assert attention.call_args.kwargs["cmp_ratio"] == 1
    assert attention.call_args.kwargs["ori_sparse_indices"] is indices
    for call in (metadata.call_args, attention.call_args):
        assert call.kwargs["ori_mask_mode"] == 0 and call.kwargs["ori_topk_length"] is lengths


def test_adapter_enforces_bf16_paged_layout():
    metadata_op = mock.Mock(return_value=torch.empty(0))
    attention_op = mock.Mock(return_value=torch.empty(0))
    with mock.patch(
        "vllm_ascend.attention.sparse_flash_mla._get_sparse_flash_mla_ops",
        return_value=(attention_op, metadata_op),
    ):
        sparse_flash_mla_metadata(layout_kv="PA_ND")
        sparse_flash_mla(torch.empty(0), layout_kv="PA_ND", sinks=torch.ones(1))

    assert metadata_op.call_args.kwargs["layout_kv"] == "PA_BBND"
    assert attention_op.call_args.kwargs["layout_kv"] == "PA_BBND"


def test_adapter_drops_kv_cu_seqlens_for_paged_layout():
    """SparseFlashMla only accepts KV cu_seqlens when layout_kv is TND."""
    metadata_op = mock.Mock(return_value=torch.empty(0))
    attention_op = mock.Mock(return_value=torch.empty(0))
    cu_ori = torch.tensor([0, 4], dtype=torch.int32)
    cu_cmp = torch.tensor([0, 1], dtype=torch.int32)
    with mock.patch(
        "vllm_ascend.attention.sparse_flash_mla._get_sparse_flash_mla_ops",
        return_value=(attention_op, metadata_op),
    ):
        sparse_flash_mla_metadata(cu_seqlens_ori_kv=cu_ori, cu_seqlens_cmp_kv=cu_cmp)
        sparse_flash_mla(torch.empty(0), cu_seqlens_ori_kv=cu_ori, cu_seqlens_cmp_kv=cu_cmp, sinks=torch.ones(1))

    assert "cu_seqlens_ori_kv" not in metadata_op.call_args.kwargs
    assert "cu_seqlens_cmp_kv" not in metadata_op.call_args.kwargs
    assert "cu_seqlens_ori_kv" not in attention_op.call_args.kwargs
    assert "cu_seqlens_cmp_kv" not in attention_op.call_args.kwargs


def test_adapter_rejects_missing_sinks():
    """A sinks tensor allocated inside the adapter would be freed as soon as
    the call returns, while a captured ACL Graph still holds its address."""
    with pytest.raises(ValueError, match="caller-owned per-head sinks"):
        _ensure_sinks({})


def test_adapter_keeps_caller_owned_sinks():
    sinks = torch.ones(4, dtype=torch.float32)
    kwargs = {"sinks": sinks}
    _ensure_sinks(kwargs)
    assert kwargs["sinks"] is sinks


def test_adapter_drops_dspark_draft_indices_but_keeps_vision():
    """DSpark draft (decode) passes borrow-mode indices that A5 BF16
    SparseFlashMla cannot execute (kernel trap 507015); the adapter drops
    them so attention is derived from the caller's window and the non-causal
    metadata, like the FP8 mixed-quant adapter. Vision prefill passes indices
    alongside the prefill-only cu_seqlens_ori_kv and must keep them for its
    span-level bidirectional masking."""
    metadata_op = mock.Mock(return_value=torch.empty(0))
    attention_op = mock.Mock(return_value=torch.empty(0))
    indices = torch.zeros((2, 8), dtype=torch.int32)
    with mock.patch(
        "vllm_ascend.attention.sparse_flash_mla._get_sparse_flash_mla_ops",
        return_value=(attention_op, metadata_op),
    ):
        sparse_flash_mla(torch.empty(0), ori_sparse_indices=indices, sinks=torch.ones(1))
        assert "ori_sparse_indices" not in attention_op.call_args.kwargs

        sparse_flash_mla(
            torch.empty(0),
            ori_sparse_indices=indices,
            cu_seqlens_ori_kv=torch.tensor([0, 4], dtype=torch.int32),
            sinks=torch.ones(1),
        )
        assert attention_op.call_args.kwargs["ori_sparse_indices"] is indices


def test_adapter_passes_caller_window_and_widens_on_full_coverage():
    """Window assignment mirrors the FP8 mixed-quant adapter of #18808: the
    caller's win_left/win_right pass through unchanged; a full-coverage index
    set (eager mode, max_seqlen_kv supplied) widens the right edge to the
    batch total so the window alone covers the same KV."""
    metadata_op = mock.Mock(return_value=torch.empty(0))
    attention_op = mock.Mock(return_value=torch.empty(0))
    indices = torch.zeros((2, 8), dtype=torch.int32)
    with mock.patch(
        "vllm_ascend.attention.sparse_flash_mla._get_sparse_flash_mla_ops",
        return_value=(attention_op, metadata_op),
    ):
        # caller's window passes through untouched (no max_seqlen_kv)
        sparse_flash_mla(
            torch.empty(0),
            ori_sparse_indices=indices,
            ori_win_left=132,
            ori_win_right=0,
            sinks=torch.ones(1),
        )
        kw = attention_op.call_args.kwargs
        assert kw["ori_win_left"] == 132
        assert kw["ori_win_right"] == 0
        assert "ori_sparse_indices" not in kw

        # full-coverage indices widen the right edge; the adapter treats
        # a missing or raising stream-capture check as eager (not capturing),
        # so the widening runs identically with and without an NPU device
        full = torch.arange(8, dtype=torch.int32).repeat(2)
        sparse_flash_mla(
            torch.empty((10, 4, 8)),
            ori_sparse_indices=full,
            max_seqlen_kv=8,
            sinks=torch.ones(1),
        )
        kw = attention_op.call_args.kwargs
        assert kw["ori_win_left"] == 0
        assert kw["ori_win_right"] == 10 - 1
        assert "ori_sparse_indices" not in kw
