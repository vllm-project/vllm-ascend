# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import ParallelConfig
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.worker import cp_utils

from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import DCPImplMixin
from vllm_ascend.attention.context_parallel.mla_cp import (
    AscendMlaDCPImpl,
    AscendMlaDCPMetadataBuilder,
    DCPChunkedContextMetadata,
)
from vllm_ascend.attention.mla_v1 import AscendMLAImpl, AscendMLAMetadataBuilder
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("pcp,dcp", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_mla_target_and_draft_accept_target_interleave(monkeypatch, is_draft, pcp, dcp):
    draft = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="draft" if is_draft else "generate",
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(model_type="deepseek_v3"),
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=dcp, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        ),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        speculative_config=None,
    )
    monkeypatch.setattr(mla_v1, "get_current_vllm_config", lambda: draft)
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: SimpleNamespace(enable_kv_nz=False))
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
    monkeypatch.setattr(mla_v1, "enable_fa_quant", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mla_v1, "enabling_mlapo", lambda *_: False)
    monkeypatch.setattr(AscendMLAImpl, "_can_use_flashmla", Mock(return_value=False))
    impl = AscendMLAImpl(
        num_heads=1,
        head_size=16,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
        attn_type=None,
        kv_sharing_target_layer_name=None,
        q_lora_rank=None,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=2,
        qk_head_dim=10,
        v_head_dim=8,
        rotary_emb=None,
        q_proj=Mock(),
        kv_b_proj=Mock(),
        o_proj=Mock(),
    )
    target = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2, decode_context_parallel_size=1, cp_kv_cache_interleave_size=768
        ),
        speculative_config=object(),
    )
    monkeypatch.setattr(cp_utils, "get_layers_from_vllm_config", lambda *_: {"draft": SimpleNamespace(impl=impl)})
    cp_utils.check_attention_cp_compatibility(target, target_layer_names=set())
    assert impl.use_pcp == (pcp > 1)
    assert impl.use_dcp == (dcp > 1)


@pytest.mark.parametrize("tp_size,pcp_size", [(1, 2), (4, 2), (2, 4)])
@pytest.mark.parametrize("logical_pcp", [True, False], ids=["target", "replicated-draft"])
def test_query_gather_restores_only_distinct_tp_heads(tp_size, pcp_size, logical_pcp):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.dcp_size = tp_size * pcp_size
    impl.use_pcp = logical_pcp
    impl.pcp_group = SimpleNamespace(world_size=pcp_size)
    impl.tp_group = SimpleNamespace(
        all_gather=Mock(side_effect=lambda q, dim: torch.cat([q + 100 * rank for rank in range(tp_size)], dim=dim))
    )
    impl.dcp_group = SimpleNamespace(all_gather=Mock(side_effect=AssertionError("duplicated PCP query heads")))
    q_nope = torch.arange(12).float().view(2, 2, 3)
    q_pe = torch.arange(8).float().view(2, 2, 2)
    actual_nope, actual_pe = impl.reorg_decode_q(q_nope, q_pe)
    if tp_size == 1:
        assert actual_nope is q_nope and actual_pe is q_pe
        impl.tp_group.all_gather.assert_not_called()
    else:
        impl.tp_group.all_gather.assert_called_once()
        torch.testing.assert_close(actual_nope, torch.cat([q_nope + 100 * r for r in range(tp_size)], dim=1))
        torch.testing.assert_close(actual_pe, torch.cat([q_pe + 100 * r for r in range(tp_size)], dim=1))
    impl.dcp_group.all_gather.assert_not_called()


@pytest.mark.parametrize("tp_size,pcp_size,tp_rank,dcp_rank", [(1, 2, 0, 1), (4, 2, 2, 6), (2, 4, 1, 7)])
def test_current_attention_selects_tp_local_heads(tp_size, pcp_size, tp_rank, dcp_rank):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    num_heads = 2
    impl.dcp_size = tp_size * pcp_size
    impl.dcp_rank = dcp_rank
    impl.pcp_group = SimpleNamespace(world_size=pcp_size)
    impl.tp_group = SimpleNamespace(rank_in_group=tp_rank)
    q_nope = torch.arange(2 * tp_size * 3).float().view(1, 2 * tp_size, 3)
    q_pe = q_nope[..., :2]
    actual_nope, actual_pe = impl._local_decode_query(q_nope, q_pe, num_heads=num_heads)
    start = tp_rank * num_heads
    torch.testing.assert_close(actual_nope, q_nope[:, start : start + 2])
    torch.testing.assert_close(actual_pe, q_pe[:, start : start + 2])
    assert actual_nope.shape[1] == num_heads


@pytest.mark.parametrize("tp_size,pcp_size", [(1, 2), (4, 2), (2, 4)])
@pytest.mark.parametrize("defer", [False, True], ids=["full-kv", "history-current"])
def test_output_exchange_uses_sfa_tp_and_pcp_groups(tp_size, pcp_size, defer):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.dcp_size = tp_size * pcp_size
    impl.pcp_group = SimpleNamespace(world_size=pcp_size, unique_name="pcp")
    impl.tp_group = SimpleNamespace(world_size=tp_size, unique_name="tp")
    impl.dcp_group = SimpleNamespace(unique_name="physical-dcp")
    out = torch.randn(2, 2 * tp_size, 3)
    lse = torch.randn(2, 2 * tp_size, 1)
    result = object()
    with patch("torch.ops.vllm.dcp_a2a_fused", return_value=result) as exchange:
        assert impl._merge_dcp_attention_output(out, lse, defer_combine=defer) is result
    args = exchange.call_args.args
    assert args[0] is out and args[1] is lse
    assert args[2:] == (tp_size, 1, "tp", "pcp")
    assert exchange.call_args.kwargs == {"defer_combine": defer}


def test_local_decode_query_supports_one_gqa_query():
    impl = DCPImplMixin.__new__(DCPImplMixin)
    num_heads = 2
    impl.dcp_size = 8
    impl.dcp_rank = 5
    impl.pcp_group = SimpleNamespace(world_size=2)
    impl.tp_group = SimpleNamespace(rank_in_group=2)
    query = torch.arange(24).float().view(1, 8, 3)
    (local_query,) = impl._local_decode_query(query, num_heads=num_heads)
    torch.testing.assert_close(local_query, query[:, 4:6])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("defer", [False, True])
def test_merge_preserves_input_dtype(dtype, defer):
    impl = DCPImplMixin.__new__(DCPImplMixin)
    impl.dcp_size = 1
    impl.pcp_group = SimpleNamespace(world_size=1)
    impl.dcp_group = SimpleNamespace(unique_name="unused")
    out = torch.ones(2, 2, 4, dtype=dtype)
    lse = torch.ones(2, 2, 1, dtype=torch.float32)
    with patch("torch.ops.vllm.dcp_a2a_fused", side_effect=lambda x, *args, **kwargs: x) as merge:
        actual = impl._merge_dcp_attention_output(out, lse, defer_combine=defer)
    assert actual is out and actual.dtype == dtype
    assert merge.call_args.args[0] is out
    assert merge.call_args.args[1] is lse
    assert merge.call_args.args[2:] == (1, 1, "")
    assert merge.call_args.kwargs == {"defer_combine": defer}


@pytest.mark.parametrize("use_dcp", [False, True])
def test_capture_preserves_dcp_dummy_metadata(use_dcp):
    builder = AscendMLAMetadataBuilder.__new__(AscendMLAMetadataBuilder)
    builder.flashmla_state = None
    builder.use_dcp = use_dcp
    builder.reorder_batch_threshold = 3
    expected = object()
    builder.build = Mock(return_value=expected)
    common = SimpleNamespace(attn_state=None, is_prefilling=None, num_reqs=3, num_actual_tokens=9, max_query_len=3)
    assert builder.build_for_cudagraph_capture(common) is expected
    args = builder.build.call_args.args
    assert args[0] == 0
    captured = args[1]
    assert captured is not common
    assert captured.attn_state == AscendAttentionState.ChunkedPrefill
    assert common.attn_state is None and common.is_prefilling is None
    if use_dcp:
        assert captured.is_prefilling.shape == (3,)
        assert not captured.is_prefilling.any()
    else:
        assert captured.is_prefilling is None


@pytest.mark.parametrize("interleave", [1, 2, 4])
@pytest.mark.parametrize("local_histories", [[0, 7, 12], [3, 6], [0, 0]])
def test_chunk_reorg_maps_local_fragments_in_dcp_rank_order(interleave, local_histories):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.dcp_size = 4
    impl.kv_lora_rank = 1
    impl.qk_rope_head_dim = 1
    impl.pcp_group = SimpleNamespace(world_size=2)
    global_histories = torch.tensor([4, 12], dtype=torch.int32)
    local = torch.tensor(local_histories, dtype=torch.int32)
    local_lengths = get_dcp_local_seq_lens(local, dcp_size=4, cp_kv_cache_interleave_size=interleave)
    pad = ((global_histories + 4 * interleave - 1) // (4 * interleave) * interleave).tolist()
    offsets = [0, pad[0], sum(pad)]
    table = [1] * len(local_histories)
    meta = DCPChunkedContextMetadata(
        cu_seq_lens=torch.tensor([0]),
        starts=torch.tensor([[0, 0]]),
        seq_tot=[sum(pad)],
        max_seq_lens=[max(local_histories, default=0)],
        workspace=torch.empty(0),
        chunk_seq_lens=local.view(1, -1),
        chunk_seq_lens_npu=local.view(1, -1),
        chunk_actual_seq_lengths_kv_list=[local.cumsum(0).tolist()],
        padded_local_chunk_seq_lens=[pad],
        local_context_lens_allranks=local_lengths.tolist(),
        cu_seq_lens_lst=[[0] + local.cumsum(0).tolist()],
        local_chunk_starts=[[0, 0]],
        pcp_global_req_indices=table,
        padded_local_cu_seq_lens_lst=[offsets],
    )
    senders = []
    for rank in range(4):
        rows = []
        for request, count in enumerate(pad):
            positions = torch.arange(count)
            values = (positions // interleave) * (4 * interleave) + rank * interleave + positions % interleave
            latent = (request * 100 + values).float().view(count, 1, 1)
            rows.append(torch.cat((latent, latent + 1000), dim=-1))
        senders.append(torch.cat(rows))
    recv = torch.cat(senders)
    impl._dcp_all_gather = lambda packed, dim, recv=recv: recv
    latent, rope = impl._reorg_kvcache(
        torch.empty(sum(pad), 1, 1), torch.empty(sum(pad), 1, 1), chunked_context=meta, chunk_idx=0, toks=sum(pad)
    )
    expected = [
        100 + position
        for count in local_histories
        for rank in range(4)
        for position in range(count)
        if (position // interleave) % 4 == rank
    ]
    assert latent.flatten().tolist() == expected
    assert rope.flatten().tolist() == [x + 1000 for x in expected]


def _build_chunks(
    histories, workspace, *, dcp_size=1, interleave=1, block_size=128, global_lens=None, mapping=None, **options
):
    # The upstream builder constructor installs device-specific kernels. Start
    # with the prefill rows it receives and exercise both real chunk planners.
    cls = AscendMlaDCPMetadataBuilder if dcp_size > 1 else AscendMLAMetadataBuilder
    builder = cls.__new__(cls)
    builder.use_dcp = dcp_size > 1
    builder.chunked_prefill_enabled = True
    builder.chunked_prefill_workspace_size = workspace
    builder.chunked_prefill_workspace = torch.empty(0)
    builder.block_size = block_size
    builder.cp_virtual_block_size = dcp_size * interleave
    builder.cp_local_block_size = interleave
    builder.dcp_size = dcp_size
    builder.device = torch.device("cpu")
    builder.num_decodes = 0
    builder.num_prefills = len(histories)
    builder.query_lens = torch.ones(len(histories), dtype=torch.int32)
    builder.seq_lens = torch.tensor(histories, dtype=torch.int32) + builder.query_lens
    common = SimpleNamespace(num_reqs=len(histories), pcp_partitioned=global_lens is not None)
    if global_lens is not None:
        batch = SimpleNamespace(
            num_reqs=len(global_lens),
            is_prefilling_np=np.ones(len(global_lens), dtype=bool),
            seq_lens_np=np.array(global_lens, dtype=np.int32),
        )
        table = torch.arange(7, 7 + 2 * len(global_lens), dtype=torch.int32).view(-1, 2)
        common.pcp_cache_group_idx = 0
        common.pcp_context = AscendPCPAttentionContext(
            global_batch=batch,
            global_block_tables=(table,),
            global_slot_mappings=torch.empty((1, 0), dtype=torch.long),
            hidden_restore_idx=torch.empty(0, dtype=torch.long),
            local_to_global_req_indices=mapping,
        )

    cpu_zeros = torch.zeros

    def zeros_without_pinning(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return cpu_zeros(*args, **kwargs)

    with (
        patch.object(torch.Tensor, "pin_memory", lambda x: x),
        patch.object(torch.Tensor, "npu", lambda x: x, create=True),
        patch("torch.zeros", zeros_without_pinning),
    ):
        return builder.build_chunked_metadata(0, common, **options)


class TestMLAChunkLayout(TestCase):
    def test_explicit_plan_and_workspace_override_default_budget(self):
        for pcp in (False, True):
            with self.subTest(pcp=pcp):
                meta = _build_chunks(
                    [3, 9],
                    8,
                    dcp_size=4,
                    block_size=4,
                    global_lens=[12] if pcp else None,
                    mapping=(0, 0) if pcp else None,
                    chunk_plan_lens_cpu=torch.tensor([20] if pcp else [8, 12]),
                    chunk_workspace_size=48,
                )
                self.assertEqual(meta.padded_local_chunk_seq_lens, [[5]] if pcp else [[2, 3]])
                self.assertEqual(meta.chunk_seq_lens.tolist(), [[3, 9]])

    def test_global_plan_maps_repeated_fragments_to_the_same_block_table(self):
        meta = _build_chunks([3, 9, 20], 56, dcp_size=4, block_size=4, global_lens=[12, 24], mapping=(0, 0, 1))
        self.assertEqual(meta.pcp_global_req_indices, [0, 0, 1])
        self.assertEqual(meta.pcp_global_block_table.tolist(), [[7, 8], [9, 10]])
        self.assertEqual(meta.padded_local_chunk_seq_lens, [[3, 4], [0, 2]])
        self.assertEqual(meta.chunk_actual_seq_lengths_kv_list, [[3, 12, 28], [0, 0, 4]])
        self.assertEqual(meta.chunk_seq_lens.tolist(), [[3, 9, 16], [0, 0, 4]])
        self.assertEqual(meta.seq_tot, [7, 2])
        self.assertEqual(meta.padded_local_cu_seq_lens_lst, [[0, 3, 7], [0, 0, 2]])

    def test_empty_history_and_minimum_aligned_workspace(self):
        self.assertIsNone(_build_chunks([0, 0], 128, dcp_size=2))
        with self.assertRaisesRegex(ValueError, "fit one aligned chunk"):
            _build_chunks([1], 127, dcp_size=2)
        with patch.object(AscendMlaDCPMetadataBuilder, "_get_pcp_prefill_kv_inputs") as pcp_inputs:
            metadata = _build_chunks([1], 128, dcp_size=2)
        pcp_inputs.assert_not_called()
        self.assertEqual(metadata.chunk_seq_lens.tolist(), [[1]])


@pytest.mark.parametrize(
    "pcp_size,dcp_size,max_num_seqs,interleave,expected",
    [
        (1, 1, 32, 128, 65536),
        (2, 1, 32, 128, 65536),
        (1, 16, 32, 128, 65536),
        (2, 2, 32, 128, 65536),
        (2, 16, 2, 128, 65536),
        (2, 16, 16, 128, 65536),
        (2, 16, 17, 128, 65536),
        (2, 16, 32, 128, 65536),
        (2, 16, 64, 128, 65536),
        (2, 16, 32, 256, 65536),
        (1, 1, 2048, 128, 65536),
        (2, 16, 2048, 128, 65536),
    ],
)
def test_pcp_dcp_workspace_is_independent_of_request_count(pcp_size, dcp_size, max_num_seqs, interleave, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=8192),
        cache_config=SimpleNamespace(block_size=128),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=interleave,
        ),
    )
    assert AscendMlaDCPMetadataBuilder.determine_chunked_prefill_workspace_size(config) == expected


@pytest.mark.parametrize("workspace_size", [65536, 131072])
def test_pcp_dcp_chunk_plan_packs_requests_within_budget(workspace_size):
    histories = [4096, 4120] * 32
    metadata = _build_chunks(
        histories,
        workspace_size,
        dcp_size=16,
        interleave=128,
        block_size=2048,
        global_lens=[4128] * 32,
        mapping=tuple(row for row in range(32) for _ in range(2)),
    )
    assert metadata.chunk_seq_lens.sum(0).tolist() == histories
    assert all(t * 16 <= workspace_size // 2 for t in metadata.seq_tot)
    assert all(t <= workspace_size for t in metadata.chunk_seq_lens.sum(1).tolist())
    assert len(metadata.seq_tot) > 1


@pytest.mark.parametrize("has_prefill", [False, True])
def test_pcp_dcp_prefill_plan_excludes_cached_tail(has_prefill):
    builder = AscendMlaDCPMetadataBuilder.__new__(AscendMlaDCPMetadataBuilder)
    builder.num_decodes = 1
    builder.num_prefills = 2 if has_prefill else 0
    table = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
    context = SimpleNamespace(
        global_batch=SimpleNamespace(
            num_reqs=2,
            is_prefilling_np=np.array([has_prefill, True]),
            prefill_runs_as_decode_np=np.array([False, True]),
            seq_lens_np=np.array([24, 1024]),
        ),
        local_to_global_req_indices=(1, 0, 0) if has_prefill else None,
        global_block_tables=(table,),
    )

    common = SimpleNamespace(pcp_context=context, pcp_cache_group_idx=0)
    lengths, local_rows, block_table = builder._get_pcp_prefill_kv_inputs(common)

    if has_prefill:
        assert lengths.tolist() == [24, 0]
        assert local_rows == [0, 0]
        torch.testing.assert_close(block_table, table)
    else:
        assert lengths is local_rows is block_table is None


@pytest.mark.parametrize("contexts", [[128] * 513, [0, 513, 0, 129, 128, 7], [1] * 513])
def test_context_chunks_cover_each_request_without_exceeding_workspace(contexts):
    meta = _build_chunks(contexts, 256)
    assert all(0 < size <= 256 for size in meta.seq_tot)
    for request, context in enumerate(contexts):
        offset = 0
        for starts, lengths in zip(meta.starts.tolist(), meta.chunk_seq_lens.tolist()):
            if lengths[request]:
                assert starts[request] == offset
                assert starts[request] % 128 == 0
                offset += lengths[request]
        assert offset == context


@pytest.mark.parametrize("dcp_size,interleave", [(2, 1), (4, 4), (4, 128)])
@pytest.mark.parametrize("use_pcp", [False, True])
def test_packed_chunks_reorg_covers_each_history_once(dcp_size, interleave, use_pcp):
    global_lens = [1300, 0, 39, 900, 17]
    mapping = [row for row in range(len(global_lens)) for _ in range(2)] if use_pcp else list(range(len(global_lens)))
    histories = [max(0, global_lens[row] - (index % 2) * 7) for index, row in enumerate(mapping)]
    if not use_pcp:
        global_lens = histories
    meta = _build_chunks(
        histories,
        1024,
        dcp_size=dcp_size,
        interleave=interleave,
        global_lens=global_lens if use_pcp else None,
        mapping=tuple(mapping),
    )
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.kv_lora_rank = impl.qk_rope_head_dim = 1
    seen: list[list[float]] = [[] for _ in histories]
    for chunk, counts in enumerate(meta.padded_local_chunk_seq_lens):
        senders = []
        for rank in range(dcp_size):
            rows = []
            for request, count in enumerate(counts):
                positions = torch.arange(count) + meta.local_chunk_starts[chunk][request]
                values = positions // interleave * (dcp_size * interleave) + rank * interleave + positions % interleave
                latent = (request * 10000 + values).float().view(count, 1, 1)
                rows.append(torch.cat((latent, latent + 100000), dim=-1))
            senders.append(torch.cat(rows))
        recv = torch.cat(senders)
        impl._dcp_all_gather = lambda packed, dim, recv=recv: recv
        toks = meta.seq_tot[chunk]
        latent, rope = impl._reorg_kvcache(
            torch.empty(toks, 1, 1), torch.empty(toks, 1, 1), chunked_context=meta, chunk_idx=chunk, toks=toks
        )
        torch.testing.assert_close(rope, latent + 100000)
        offset = 0
        for row, count in enumerate(meta.chunk_seq_lens[chunk].tolist()):
            seen[row].extend(latent[offset : offset + count].flatten().tolist())
            offset += count
        assert toks * dcp_size <= 1024 // (2 if use_pcp else 1)
    for row, history in enumerate(histories):
        assert sorted(seen[row]) == [mapping[row] * 10000 + token for token in range(history)]
