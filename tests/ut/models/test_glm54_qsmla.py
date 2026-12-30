# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata, AscendSFAMetadataBuilder
from vllm_ascend.models.glm54 import qsmla
from vllm_ascend.models.glm54.attention import Glm54HiSparseImpl, Glm54SFAMetadataBuilder, Glm54SFAPCPDCPMetadataBuilder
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


@pytest.fixture
def pcp_layout(monkeypatch, request):
    # Two chunks per rank, with a short final chunk. Rank 0 owns the first two
    # tokens and the last one, which belong to the same request but are disjoint.
    group = NS(world_size=getattr(request, "param", 4), rank_in_group=0)
    tokens = 4 * group.world_size - 1
    monkeypatch.setattr("vllm.distributed.get_pcp_group", lambda: group)
    ranks: list[list[NS]] = [[] for _ in range(group.world_size)]
    ranks[0] = [
        NS(global_batch_req_idx=0, global_batch_slice=slice(0, 2), rank_local_batch_slice=slice(0, 2), num_tokens=2),
        NS(
            global_batch_req_idx=0,
            global_batch_slice=slice(tokens - 1, tokens),
            rank_local_batch_slice=slice(2, 3),
            num_tokens=1,
        ),
    ]
    global_batch = NS(
        num_reqs=1, is_dummy=False, num_draft_tokens=0, query_start_loc_np=[0, tokens], num_computed_tokens_np=[128]
    )
    config = NS(
        model_config=NS(enforce_eager=True),
        cache_config=NS(cache_dtype="int8"),
        parallel_config=NS(prefill_context_parallel_size=group.world_size, decode_context_parallel_size=1),
    )
    common = NS(
        pcp_context=NS(global_batch=global_batch, segments_by_rank=ranks),
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 2, 3], dtype=torch.int32),
    )
    meta = AscendSFAMetadata(
        num_actual_tokens=3,
        pcp_partitioned=True,
        pcp_has_global_prefill=True,
        query_start_loc=common.query_start_loc_cpu.clone(),
        cum_query_lens=common.query_start_loc_cpu[1:],
        positions=torch.tensor([127, 128, 126 + tokens]),
        slot_mapping=torch.arange(3),
        # The CPU upper bounds certify the split. Only actual lengths go to the kernel.
        seq_lens_cpu=torch.tensor([130, 128 + tokens], dtype=torch.int32),
        seq_lens=torch.tensor([129, 127 + tokens], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [0, 1]], dtype=torch.int32),
        sin=None,
        cos=None,
    )
    return config, common, meta


def _build_pcp_bank(config, common, metadata, builder_cls=Glm54SFAMetadataBuilder):
    builder = builder_cls.__new__(builder_cls)
    builder.vllm_config = config
    with patch.object(AscendSFAMetadataBuilder, "_build", return_value=metadata):
        return builder._build(common)


@pytest.mark.parametrize("pcp_layout", [2, 4, 8, 16], indirect=True)
def test_pcp_window_keeps_disjoint_segments_and_actual_lengths(batch, pcp_layout):
    q, rope, pages, slots, _, op = batch
    config, common, main = pcp_layout
    local = replace(main, block_table=torch.tensor([[2, 3], [2, 3]], dtype=torch.int32), seq_lens=main.seq_lens.clone())
    main = _build_pcp_bank(config, common, main)
    local = _build_pcp_bank(config, common, local)
    impl = NS(scale=0.125, sfa_qsfa_tile_size=128)
    result = qsmla.try_window(impl, q, rope, slots, pages, pages, main, local, 128)
    torch.testing.assert_close(result, q)
    op.assert_called_once()
    _, _, _, window_table, main_table, _, window_lens, main_lens = op.call_args.args
    assert window_table is local.block_table and main_table is main.block_table
    assert window_lens is local.seq_lens and main_lens is main.seq_lens
    assert op.call_args.kwargs["cu_seqlens_q"] is main.query_start_loc
    assert not op.call_args.kwargs["return_softmax_lse"]


@pytest.mark.parametrize("gather_kv", [True, False])
def test_pcp_window_requires_complete_dcp_history(batch, pcp_layout, gather_kv):
    q, rope, pages, slots, _, op = batch
    config, common, main = pcp_layout
    config.parallel_config.decode_context_parallel_size = 2
    local = _build_pcp_bank(config, common, replace(main))
    main = _build_pcp_bank(config, common, main, Glm54SFAPCPDCPMetadataBuilder)
    handle = Mock()
    table = main.block_table.flip(1)
    main.dcp_context = NS(
        kv_gather_block_ids=torch.tensor([0, 1]) if gather_kv else None,
        kv_gather_block_table=table if gather_kv else None,
        gather_context=handle,
    )
    gathered = pages.clone()
    impl = NS(dcp_size=2, scale=0.125, sfa_qsfa_tile_size=128, _finish_dcp_kv_gather=Mock(return_value=(gathered,)))
    result = qsmla.try_window(impl, q, rope, slots, pages, pages, main, local, 128)
    if gather_kv:
        torch.testing.assert_close(result, q)
        assert op.call_args.args[2] is gathered and op.call_args.args[4] is table
        assert op.call_args.args[7] is main.seq_lens
        assert not op.call_args.kwargs["return_softmax_lse"]
    else:
        assert result is None and main.dcp_context.gather_context is handle
        impl._finish_dcp_kv_gather.assert_not_called()
        op.assert_not_called()


def test_pcp_window_accepts_query_segments(pcp_layout):
    from vllm.v1.attention.ops.pcp import QuerySegment

    config, common, meta = pcp_layout
    tokens = common.pcp_context.global_batch.query_start_loc_np[-1]
    common.pcp_context.segments_by_rank[0] = [QuerySegment(0, 0, 2), QuerySegment(0, tokens - 1, 1)]
    assert qsmla.pcp_window_layout(config, common, meta) == ((0, 2, 130), (0, 3, 143))


@pytest.mark.parametrize("reason", ["decode_graph", "draft"])
def test_pcp_window_uses_verified_segments_in_mixed_batches(pcp_layout, reason):
    config, common, meta = pcp_layout
    if reason == "decode_graph":
        config.model_config.enforce_eager = False
    else:
        common.pcp_context.global_batch.num_draft_tokens = 1
    assert qsmla.pcp_window_layout(config, common, meta) == ((0, 2, 130), (0, 3, 143))


@pytest.mark.parametrize("reason", ["missing", "offset", "bound", "dummy", "rank_count", "dtype", "empty"])
def test_pcp_window_rejects_unverified_layout(pcp_layout, reason):
    config, common, meta = pcp_layout
    if reason == "missing":
        common.pcp_context.segments_by_rank = None
    elif reason == "offset":
        common.query_start_loc_cpu[1] = 1
    elif reason == "bound":
        meta.seq_lens_cpu[0] += 1
    elif reason == "dummy":
        common.pcp_context.global_batch.is_dummy = True
    elif reason == "rank_count":
        config.parallel_config.prefill_context_parallel_size += 1
    elif reason == "dtype":
        config.cache_config.cache_dtype = "auto"
    else:
        meta.num_actual_tokens = 0
    assert qsmla.pcp_window_layout(config, common, meta) is None


@pytest.mark.parametrize("reason", ["missing_layout", "short_table"])
def test_pcp_window_falls_back_before_launch(batch, pcp_layout, reason):
    q, rope, pages, slots, _, op = batch
    config, common, main = pcp_layout
    local = replace(main)
    main = _build_pcp_bank(config, common, main)
    assert getattr(main, qsmla.PCP_WINDOW_LAYOUT_ATTR) is not None
    if reason == "short_table":
        local = _build_pcp_bank(config, common, local)
        local.block_table = local.block_table[:, :1].contiguous()
    impl = NS(scale=0.125, sfa_qsfa_tile_size=128)
    assert qsmla.try_window(impl, q, rope, slots, pages, pages, main, local, 128) is None
    op.assert_not_called()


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
