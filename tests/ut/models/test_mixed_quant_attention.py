# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import mixed_quant_attention as mqa
from vllm_ascend.models.deepseek_v41.cache_config import INT8_KV_RECORD_BYTES


@pytest.fixture
def cann_ops(monkeypatch):
    namespace = SimpleNamespace(
        kv_compress_epilog=Mock(),
        mixed_quant_sparse_flash_mla=Mock(return_value=(torch.empty(1, 2, 512), None)),
        mixed_quant_sparse_flash_mla_metadata=Mock(return_value=torch.empty(1024, dtype=torch.int32)),
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace())
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", namespace)
    monkeypatch.setattr(mqa, "wait_for_device_metadata", Mock())
    return namespace


@pytest.mark.parametrize("kind", ["win", "cmp"])
def test_int8_writer_preserves_page_stride_and_slot_mapping(cann_ops, kind):
    # Simulate the shared allocator's page padding.
    cache = torch.empty(3, 4 * INT8_KV_RECORD_BYTES + 64, dtype=torch.int8)
    cache = cache[:, : 4 * INT8_KV_RECORD_BYTES].view(3, 4, 1, INT8_KV_RECORD_BYTES)
    values = torch.empty(2, 512, dtype=torch.float16)
    slots = torch.tensor([5, -1, 7], dtype=torch.int64)

    mqa.int8_write_attention_cache(cache, slots, values, kind=kind)

    written = cann_ops.kv_compress_epilog.call_args.kwargs
    assert written["cache"].dtype == torch.uint8
    assert written["cache"].data_ptr() == cache.data_ptr()
    assert written["cache"].stride() == cache.stride()
    assert written["x"].dtype == torch.bfloat16
    assert written["quant_mode"] == "int8_bf16"
    assert written["quant_group_size"] == 64
    torch.testing.assert_close(written["slot_mapping"], slots[:2])


@pytest.mark.parametrize("ratio, ori_mask", [(0, 4), (1, 3), (2, 4)])
def test_int8_reader_and_metadata_agree_on_cann_abi(cann_ops, ratio, ori_mask):
    q = torch.empty(1, 2, 512, dtype=torch.bfloat16)
    cache = torch.empty((2, 4, 1, INT8_KV_RECORD_BYTES), dtype=torch.int8)
    query_start = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([5], dtype=torch.int32)
    cmp_lens = seq_lens // ratio if ratio else None
    residual = seq_lens % ratio if ratio == 2 else None
    plan = mqa.int8_build_smla_metadata(
        num_heads_q=2,
        head_dim=512,
        num_reqs=1,
        cu_seqlens_q=query_start,
        seq_lens=seq_lens,
        cmp_seq_lens=cmp_lens,
        cmp_residual=residual,
        max_seqlen_q=1,
        max_seqlen_ori_kv=5,
        max_seqlen_cmp_kv=5 // ratio if ratio else 0,
        index_topk=4,
        compress_ratio=ratio,
        ori_mask_mode=ori_mask,
        ori_win_left=3,
        ori_win_right=0,
    )
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    metadata = SimpleNamespace(
        swa=SimpleNamespace(
            int8_smla_plans={ratio: plan},
            num_reqs=1,
            block_table=table,
            seq_lens=seq_lens,
            query_start_loc=query_start,
            replay_block_table=None,
            ori_mask_mode=ori_mask,
            ori_win_left=3,
            ori_win_right=0,
        ),
        attention=SimpleNamespace(block_table=table, cache_seq_lens=cmp_lens, cmp_residual=residual) if ratio else None,
    )

    result = mqa.int8_qsmla(
        q,
        cache,
        cache if ratio else None,
        metadata,
        torch.tensor([[0, 1]], dtype=torch.int64) if ratio else None,
        window_size=4,
        sinks=torch.zeros(2),
        softmax_scale=0.1,
        compressed_lengths=torch.tensor([2], dtype=torch.int32) if ratio else None,
        compress_ratio=ratio,
        index_topk=4,
    )

    call = cann_ops.mixed_quant_sparse_flash_mla.call_args.kwargs
    plan_args = cann_ops.mixed_quant_sparse_flash_mla_metadata.call_args
    assert result is cann_ops.mixed_quant_sparse_flash_mla.return_value[0]
    assert plan_args.args == (2, 1, 512, 1)
    assert call["quant_mode"] == 1
    assert call["topk_value_mode"] == 1
    assert call["metadata"] is plan
    assert call["ori_kv"] is cache
    assert call["cmp_ratio"] == (ratio or 1)
    assert call["cmp_mask_mode"] == (3 if ratio else 0)
    assert plan_args.kwargs["has_cmp_kv"] is bool(ratio)
    assert "ori_sparse_indices" not in call
    for key in ("layout_q", "layout_kv", "cmp_ratio", "ori_mask_mode", "cmp_mask_mode", "rope_head_dim"):
        assert call[key] == plan_args.kwargs[key]
    assert (call["ori_win_left"], call["ori_win_right"]) == ((3, 0) if ori_mask == 4 else (-1, -1))
    torch.testing.assert_close(call["seqused_ori_kv"], plan_args.kwargs["seqused_ori_kv"])
    if not ratio:
        assert plan_args.kwargs["cmp_topk"] == 0
        assert not any(key.startswith("cmp_") and key not in {"cmp_ratio", "cmp_mask_mode"} for key in call)
        assert "seqused_cmp_kv" not in call
        return

    assert call["cmp_kv"] is cache
    for key in ("seqused_cmp_kv", "cmp_residual_kv"):
        torch.testing.assert_close(call[key], plan_args.kwargs[key])
    if ratio == 1:
        assert call["cmp_residual_kv"] is None
    else:
        torch.testing.assert_close(call["cmp_residual_kv"], residual)
    torch.testing.assert_close(call["cmp_sparse_indices"], torch.tensor([[[0, 1, -1, -1]]], dtype=torch.int32))
    torch.testing.assert_close(call["cmp_topk_length"], torch.tensor([[2]], dtype=torch.int32))
