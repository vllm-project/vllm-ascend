# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.models.glm54 import qsmla
from vllm_ascend.models.glm54.attention import Glm54HiSparseImpl
from vllm_ascend.models.glm54.hisparse import make_two_bank_attention


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.setattr(qsmla, "_supported_query", lambda *args: True)
    meta = NS(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        req_id_per_token=torch.tensor([0, 0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([129], dtype=torch.int32),
        block_table=torch.tensor([[0, 3]], dtype=torch.int32),
        num_prefills=0,
        num_decode_tokens=3,
        pcp_partitioned=False,
        c8_overlap=True,
    )
    q = torch.ones(3, 3, 512, dtype=torch.bfloat16)
    rope = torch.ones(3, 3, 64, dtype=q.dtype)
    pages = torch.zeros(4, 128, 1, 656, dtype=torch.int8)
    slots = torch.tensor([[127, -1, 128, 128], [1, -1, -1, -1], [-1] * 4], dtype=torch.int32)
    op = Mock(return_value=(torch.ones(3, 4, 512, dtype=q.dtype), None))
    monkeypatch.setattr(qsmla, "load_op", lambda: op)
    return q, rope, pages, slots, meta, op


def test_optional_wheel_selects_int8_even_without_catlass(monkeypatch):
    descriptor = NS(backend="catlass_dsl", kernel_id="catlass_dsl/glm_v5/mixed_quant_sparse_flash_mla/Ascend950")
    entry = Mock()
    wheel = NS(
        glm_v5=NS(mixed_quant_sparse_flash_mla=entry), get_global_registry=lambda: NS(descriptors=lambda: [descriptor])
    )
    monkeypatch.setitem(sys.modules, "flashinfer", wheel)
    profile = NS(device_adaptor_family=qsmla.DeviceAdaptorFamily.STANDARD)
    monkeypatch.setattr(qsmla, "get_current_hardware_profile", lambda: profile)
    load = qsmla.load_op.__wrapped__
    assert load() is None
    descriptor.backend = "ascendc"
    descriptor.kernel_id = "ascendc/glm_v5/mixed_quant_sparse_flash_mla/native/Ascend910C"
    assert load() is entry
    for family in (qsmla.DeviceAdaptorFamily.FP8_OPTIMIZED, qsmla.DeviceAdaptorFamily.COMPATIBILITY):
        profile.device_adaptor_family = family
        assert load() is None


def test_window_pads_heads_preserves_offsets_and_propagates_launch_failure(batch):
    q, rope, pages, slots, meta, op = batch
    main = pages.clone()
    impl = NS(scale=0.0625, sfa_qsfa_tile_size=128)
    args = impl, q, rope, slots.unsqueeze(1), main, pages, meta, meta
    assert qsmla.try_window(*args, 64) is None
    op.assert_not_called()
    result = qsmla.try_window(*args, 128)
    torch.testing.assert_close(result, q)
    (packed, window, history, _, _, ids, _, _), kw = op.call_args
    assert window is pages and history is main
    assert packed.shape == (3, 4, 576) and not packed[:, 3].any()
    assert ids.shape == (3, 2048) and (ids[:, 4:] == -1).all()
    assert kw["cu_seqlens_q"] is meta.query_start_loc
    assert kw["backend"] == "ascendc" and kw["softmax_scale"] == impl.scale
    op.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        qsmla.try_window(*args, 128)


def test_short_window_starts_at_first_real_page(batch):
    q, rope, pages, slots, meta, op = batch
    meta.seq_lens.fill_(2)
    table = torch.tensor([[3]], dtype=torch.int32)
    selection = (pages.squeeze(2), slots, False)
    qsmla.try_decode(op, q, rope, selection, 0.125, metadata=meta, window=pages, table=table)
    (_, _, _, local, _, _, ends, lengths), _ = op.call_args
    assert local.tolist() == [[3, -1], [3, -1], [-1, -1]]
    assert ends.tolist() == [1, 2, 0]
    assert lengths[-1] == 0


@pytest.mark.parametrize("mapped", [False, True])
def test_hisparse_reuses_resolved_rows_in_both_passes(batch, mapped):
    q, rope, pages, slots, meta, op = batch
    cache = pages[::2].squeeze(2)
    if mapped:
        slots[0, 2:] = 256
    impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
    impl.c8_cache_dtype = torch.int8
    impl.index_group_index = 0
    impl.has_kv_reuse_cache = True
    impl.scale, impl.sfa_qsfa_tile_size = 0.125, 128
    with patch.object(AscendHiSparseImpl, "forward", side_effect=lambda *args: args[3]):
        assert not impl.forward("main", None, None, meta).c8_overlap
        assert meta.c8_overlap
    first = impl._attention_physical(q, rope, cache, slots, indices_are_mapped=mapped, lengths=(1, 1))
    torch.testing.assert_close(first, q)
    _, empty_window, main, _, table, indices, ends, lengths = op.call_args.args
    assert empty_window is main and main.shape[0] > 1
    assert main.data_ptr() == cache.data_ptr()
    assert ends.tolist() == [0, 0, 0]
    capacity = 2048 * 128 if mapped else 2 * 128
    assert lengths.tolist() == [capacity] * 3
    if mapped:
        assert table[0, :4].tolist() == [0, -1, 2, 2]
        assert indices[0, :4].tolist() == [127, 255, 256, 384]
    else:
        assert table.tolist() == [[0, 2]] * 3
        torch.testing.assert_close(indices[:, :4], slots)
    # A subsequent resolver call can reuse the input buffer before Loop2.
    slots.fill_(-1)
    attend = make_two_bank_attention(NS(impl=impl), (pages,), meta, meta.block_table, 128)
    later = attend(q, rope, None)
    torch.testing.assert_close(later[:2], q[:2])
    assert not later[2].any()
    assert op.call_count == 2
    _, window, history, local, retained, selected, ends, lengths = op.call_args.args
    assert window is pages and history.data_ptr() == cache.data_ptr()
    torch.testing.assert_close(retained, table)
    torch.testing.assert_close(selected, indices)
    assert local.tolist() == [[0, 3], [0, 3], [-1, -1]]
    assert ends.tolist() == [128, 129, 0]
    assert lengths.tolist() == [capacity, capacity, 0]
    assert op.call_args.kwargs["cu_seqlens_q"].tolist() == [0, 1, 2, 3]
    meta.num_prefills = 1
    with patch.object(AscendHiSparseImpl, "forward", side_effect=lambda *args: args[3]):
        assert impl.forward("main", None, None, meta).c8_overlap
    assert impl._loop_decode_kv is None and impl._int8_qsmla_op is None


@pytest.mark.parametrize("rank", [0, 1])
def test_dcp_shard_lengths_and_single_window(batch, rank):
    q, rope, pages, slots, meta, op = batch
    context = NS(
        kv_gather_block_ids=None,
        gather_context=object(),
        block_table=meta.block_table,
        seq_lens=torch.tensor([65], dtype=torch.int32),
    )
    meta.dcp_context = context
    impl = NS(
        scale=0.125,
        sfa_qsfa_tile_size=128,
        dcp_size=2,
        dcp_rank=rank,
        _local_topk=False,
        _finish_dcp_gather=Mock(return_value=(q, rope)),
        _remap_sparse_indices=Mock(return_value=slots),
        _merge_dcp_outputs=Mock(return_value=q),
    )
    op.return_value = (torch.ones(3, 4, 512, dtype=q.dtype), torch.ones(1, 3, 4))
    # A failed layout check must leave the pending gather available to native SFA.
    handle = context.gather_context
    assert qsmla.try_window(impl, q, rope, slots, pages, pages[::2], meta, meta, 128) is None
    assert context.gather_context is handle
    impl._finish_dcp_gather.assert_not_called()
    result = qsmla.try_window(impl, q, rope, slots, pages, pages, meta, meta, 128)
    torch.testing.assert_close(result, q)
    assert context.gather_context is None
    assert op.call_args.kwargs["return_softmax_lse"]
    assert op.call_args.args[6].tolist() == ([128, 129, 0] if rank == 0 else [0, 0, 0])
    assert op.call_args.args[7].tolist() == [65, 65, 0]
    assert impl._merge_dcp_outputs.call_args.args[1].shape == (3, 3, 1)


def test_dcp_gathered_history_uses_global_lengths_and_local_heads(batch):
    q, rope, pages, slots, meta, op = batch
    table = torch.tensor([[2, 1]], dtype=torch.int32)
    meta.dcp_context = NS(kv_gather_block_ids=torch.tensor([2, 1]), kv_gather_block_table=table)
    gathered = pages.clone()
    impl = NS(scale=0.125, sfa_qsfa_tile_size=128, _finish_dcp_kv_gather=Mock(return_value=(gathered,)))
    result = qsmla.try_window(impl, q, rope, slots, pages, pages, meta, meta, 128)
    torch.testing.assert_close(result, q)
    _, window, history, local, main, _, ends, lengths = op.call_args.args
    assert window is pages and history is gathered
    assert local is meta.block_table and main is table
    assert ends.tolist() == lengths.tolist() == [129]
    assert not op.call_args.kwargs["return_softmax_lse"]
