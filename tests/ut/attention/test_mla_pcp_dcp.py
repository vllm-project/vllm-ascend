# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import ParallelConfig

from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel import common_cp
from vllm_ascend.attention.context_parallel.mla_cp import (
    AscendMlaDCPImpl,
    AscendMlaDCPMetadataBuilder,
)
from vllm_ascend.attention.mla_v1 import AscendMLAImpl, AscendMLAMetadataBuilder
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

if vllm_version_is("0.36.0"):
    from vllm.v1.worker import cp_utils  # type: ignore[import-not-found]
else:
    from vllm.v1.worker.gpu import cp_utils


def _make_mla_impl(monkeypatch, is_draft, pcp, dcp, *, tp=None, impl_cls=AscendMLAImpl):
    draft = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="draft" if is_draft else "generate",
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(model_type="deepseek_v3"),
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=dcp if tp is None else tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
        ),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        speculative_config=None,
    )
    monkeypatch.setattr(mla_v1, "get_current_vllm_config", lambda: draft)
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
    monkeypatch.setattr(mla_v1, "enable_fa_quant", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mla_v1, "enabling_mlapo", lambda *_: False)
    monkeypatch.setattr(AscendMLAImpl, "_can_use_flashmla", Mock(return_value=False))
    return impl_cls(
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
        q_proj=torch.nn.Identity(),
        kv_b_proj=torch.nn.Identity(),
        o_proj=torch.nn.Identity(),
    )


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("pcp,dcp", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_mla_target_and_draft_accept_target_interleave(monkeypatch, is_draft, pcp, dcp):
    impl = _make_mla_impl(monkeypatch, is_draft, pcp, dcp)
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


def _make_dcp_impl(monkeypatch, tp, pcp, tp_rank=0, dcp_rank=0, draft=False):
    def group(name, size, rank):
        def gather(x, dim):
            assert x.is_contiguous()
            return torch.cat([x + 100 * i for i in range(size)], dim=dim)

        return SimpleNamespace(
            unique_name=name,
            world_size=size,
            rank_in_group=rank,
            device_group=object(),
            all_gather=Mock(side_effect=gather),
        )

    dcp = tp * pcp
    monkeypatch.setattr(common_cp, "get_dcp_group", lambda: group("dcp", dcp, dcp_rank))
    monkeypatch.setattr(common_cp, "get_tp_group", lambda: group("tp", tp, tp_rank))
    monkeypatch.setattr(common_cp, "get_pcp_group", lambda: group("pcp", pcp, dcp_rank // tp))
    return _make_mla_impl(
        monkeypatch, draft, 1 if draft else pcp, dcp, tp=dcp if draft else tp, impl_cls=AscendMlaDCPImpl
    )


@pytest.mark.parametrize("tp,pcp,tp_rank,dcp_rank", [(1, 2, 0, 1), (4, 2, 2, 6), (2, 4, 1, 7)])
@pytest.mark.parametrize("draft", [False, True], ids=["target", "replicated-draft"])
def test_decode_gather_and_local_selection_round_trip(monkeypatch, tp, pcp, tp_rank, dcp_rank, draft):
    impl = _make_dcp_impl(monkeypatch, tp, pcp, tp_rank, dcp_rank, draft)
    fragments = torch.arange(20).float().view(2, 2, 5).split([3, 2], dim=-1)
    gathered = impl.reorg_decode_q(*fragments)
    # NoPE and RoPE share one TP collective. PCP ranks already have the same query heads.
    assert impl.tp_group.all_gather.call_count == int(tp > 1)
    impl.dcp_group.all_gather.assert_not_called()
    impl.pcp_group.all_gather.assert_not_called()
    for part, actual in zip(fragments, gathered, strict=True):
        if tp == 1:
            assert actual is part
        torch.testing.assert_close(actual, torch.cat([part + 100 * i for i in range(tp)], dim=1))
    for count in (1, 2):  # GQA has one fragment, MLA has latent and RoPE fragments.
        local = impl._local_decode_query(*gathered[:count], num_heads=2)
        for part, actual in zip(fragments[:count], local, strict=True):
            torch.testing.assert_close(actual, part + 100 * tp_rank)


@pytest.mark.parametrize("tp,pcp", [(1, 1), (1, 2), (4, 2), (2, 4)])
@pytest.mark.parametrize("defer", [False, True], ids=["full-kv", "history-current"])
def test_output_exchange_preserves_inputs_and_physical_groups(monkeypatch, tp, pcp, defer):
    impl = _make_dcp_impl(monkeypatch, tp, pcp)
    groups = ("tp", "pcp") if pcp > 1 else ("",)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        out = torch.ones(2, 2 * tp, 4, dtype=dtype)
        lse = torch.ones(2, 2 * tp, 1, dtype=torch.float32)
        result = object()
        with patch("torch.ops.vllm.dcp_a2a_fused", return_value=result) as exchange:
            assert impl._merge_dcp_attention_output(out, lse, defer_combine=defer) is result
        args = exchange.call_args.args
        assert args[0] is out and args[1] is lse
        assert args[2:] == (tp, 1, *groups)
        assert exchange.call_args.kwargs == {"defer_combine": defer}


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
    meta = _build_chunks(
        local_histories,
        128,
        dcp_size=4,
        interleave=interleave,
        block_size=4,
        global_lens=[4, 12],
        mapping=(1,) * len(local_histories),
    )
    pad = meta.chunk_seq_lens_npu[0].tolist()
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

    # A layer without RoPE shares the same row mapping and has no positional columns.
    impl.qk_rope_head_dim = 0
    impl._dcp_all_gather = lambda packed, dim: recv[..., :1].contiguous()
    latent, rope = impl._reorg_kvcache(
        torch.empty(sum(pad), 1, 1), torch.empty(sum(pad), 1, 0), chunked_context=meta, chunk_idx=0, toks=sum(pad)
    )
    assert latent.flatten().tolist() == expected
    assert rope.shape == (len(expected), 1, 0)


def _build_chunks(
    histories,
    workspace,
    *,
    dcp_size=1,
    interleave=1,
    block_size=128,
    global_lens=None,
    mapping=None,
    num_decodes=0,
    **options,
):
    # The upstream builder constructor installs device-specific kernels. Start
    # with the local rows it receives and exercise both real chunk planners.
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
    builder.num_decodes = num_decodes
    builder.num_prefills = len(histories) - num_decodes
    builder.query_lens = torch.ones(len(histories), dtype=torch.int32)
    builder.seq_lens = torch.tensor(histories, dtype=torch.int32) + builder.query_lens
    common = SimpleNamespace(num_reqs=len(histories), pcp_partitioned=global_lens is not None)
    if global_lens is not None:
        batch = SimpleNamespace(
            num_reqs=len(global_lens),
            is_prefilling_np=np.arange(len(global_lens)) >= num_decodes,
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

    with patch.object(torch.Tensor, "pin_memory", lambda x: x):
        return builder.build_chunked_metadata(0, common, **options)


@pytest.mark.parametrize("decode", [0, 1])
def test_idle_prefill_rank_joins_cache_write_then_history_gathers(monkeypatch, decode):
    # One padded prefill slot, with or without a replicated decode prefix.
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.use_pcp = impl.use_dcp = True
    impl.is_pcp_decode_sharded = impl.use_quant_flashmla = impl.fa_quant_layer = False
    impl.enable_mlapo = impl.use_mla_rope = True
    impl.fused_qkv_a_proj = impl.layerwise_kv_cache_hook = None
    impl.num_heads = impl.v_head_dim = impl.qk_rope_head_dim = impl.kv_lora_rank = 1
    impl.dcp_size = 2
    impl.kv_a_proj_with_mqa = lambda x: (x,)
    impl._decode_requires_current_kv = lambda _: False
    impl._cache_requires_prolog_v3_writer = lambda _: False
    impl._uses_strided_kv_adapter = lambda: False
    impl.mla_preprocess_decode = lambda *_, projected_q=None: object()
    impl._forward_decode = lambda *_: torch.ones(1, 1)
    impl.o_proj = lambda x, **kwargs: (x,)
    calls = []

    def mock_dcp_all_gather(kv, dim):
        calls.append(("gather", kv.size(0)))
        return torch.cat([kv, kv], dim=dim)

    impl.exec_kv_prefill = lambda kv, *args, **kwargs: calls.append(("write", kv.tolist()))
    impl._dcp_all_gather = mock_dcp_all_gather
    monkeypatch.setattr(mla_v1, "_EXTRA_CTX", SimpleNamespace(num_tokens=decode + 1))
    monkeypatch.setattr(mla_v1.DeviceOperator, "kv_cache_load", Mock())
    for name in ("wait_for_kv_layer_from_connector", "notify_kv_cache_written", "maybe_save_kv_layer_to_connector"):
        monkeypatch.setattr(mla_v1, name, Mock())
    prefill = SimpleNamespace(
        pcp_local_num_input_tokens=decode + 1,
        cos=torch.ones(1, 1),
        sin=torch.zeros(1, 1),
        chunked_context=_build_chunks([], 16, dcp_size=2, block_size=4, global_lens=[20], mapping=()),
    )
    metadata = SimpleNamespace(
        pcp_partitioned=True,
        pcp_idle_prefill=True,
        num_actual_tokens=decode,
        num_decodes=decode,
        num_decode_tokens=decode,
        num_prefills=0,
        prefill=prefill,
        external_flashmla=None,
        slot_mapping=torch.arange(2 * (1 + decode)),
    )
    hidden = torch.arange((decode + 1) * 2).view(-1, 2).bfloat16()
    cache = (torch.zeros(2, 4, 1, 1).bfloat16(),) * 2
    output = impl.forward("layer", hidden, cache, metadata, torch.empty(decode + 1, 1))
    assert output.flatten().tolist() == [1] * decode + [0]
    assert calls == [("write", hidden[decode:].tolist()), ("gather", 4), ("gather", 4), ("gather", 2)]


class TestMLAChunkLayout(TestCase):
    def test_explicit_alignment_respects_dcp_interleave_cycle(self):
        for alignment in (0, -8, 4):
            with self.subTest(alignment=alignment), self.assertRaisesRegex(ValueError, "chunk_alignment"):
                _build_chunks([9], 4, dcp_size=2, interleave=4, chunk_alignment=alignment)

        # A larger valid alignment must still control where the next chunk starts.
        meta = _build_chunks([25], 24, dcp_size=2, interleave=4, block_size=8, chunk_alignment=16)
        self.assertEqual(meta.starts.tolist(), [[0], [8]])

    def test_mixed_batch_loads_global_prefill_row_for_both_local_fragments(self):
        # The decode row stays in the global table but contributes no prefill history.
        meta = _build_chunks(
            [31, 7, 10],
            16,
            num_decodes=1,
            dcp_size=2,
            interleave=4,
            block_size=8,
            global_lens=[32, 11],
            mapping=(0, 1, 1),
        )
        self.assertEqual(meta.pcp_global_block_table.tolist(), [[7, 8], [9, 10]])
        self.assertEqual(meta.starts.tolist(), [[0, 0], [0, 4]])
        self.assertEqual(meta.chunk_seq_lens_npu.tolist(), [[0, 4], [0, 4]])
        self.assertEqual(meta.chunk_seq_lens.tolist(), [[7, 8], [0, 2]])
        self.assertEqual(meta.chunk_actual_seq_lengths_kv_list, [[7, 15], [0, 2]])

    def test_plain_mla_rejects_invalid_chunk_request_indices(self):
        # Reusing the only planned row would load 16 rows into an 8-row workspace.
        for indices in ([0, 0], [0, -1], [0], [0, 1]):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "chunk_request_indices"):
                _build_chunks(
                    [8, 8], 8, block_size=4, chunk_plan_lens_cpu=torch.tensor([8]), chunk_request_indices=indices
                )

    def test_only_upload_consumed_chunk_load_tensors(self):
        for histories, workspace, options, starts, load_lens, kv_ends in (
            ([128, 256], 512, {}, [[0, 0]], [[128, 256]], [[128, 384]]),
            ([128, 256], 512, {"dcp_size": 2, "interleave": 128}, [[0, 0]], [[128, 128]], [[128, 384]]),
            (
                [3, 11],
                8,
                {"block_size": 4, "chunk_plan_lens_cpu": torch.tensor([11, 3]), "chunk_request_indices": [1, 0]},
                [[0, 0], [0, 8]],
                [[0, 8], [3, 3]],
                [[0, 8], [3, 6]],
            ),
        ):
            with (
                self.subTest(histories=histories, **options),
                patch.object(mla_v1, "async_tensor_h2d", wraps=mla_v1.async_tensor_h2d) as upload,
            ):
                meta = _build_chunks(histories, workspace, **options)
                upload.assert_called_once()
                packed = upload.call_args.args[0]
                self.assertEqual(packed.dtype, torch.int32)
                self.assertEqual(packed.tolist(), [starts, load_lens])
                self.assertEqual(meta.starts.tolist(), starts)
                self.assertEqual(meta.chunk_seq_lens_npu.tolist(), load_lens)
                self.assertEqual(meta.chunk_actual_seq_lengths_kv_list, kv_ends)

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
                self.assertEqual(meta.chunk_seq_lens_npu.tolist(), [[5]] if pcp else [[2, 3]])
                self.assertEqual(meta.chunk_seq_lens.tolist(), [[3, 9]])

    def test_global_plan_maps_repeated_fragments_to_the_same_block_table(self):
        with patch.object(mla_v1, "async_tensor_h2d", wraps=mla_v1.async_tensor_h2d) as upload:
            meta = _build_chunks([3, 9, 20], 56, dcp_size=4, block_size=4, global_lens=[12, 24], mapping=(0, 0, 1))
        upload.assert_called_once()
        self.assertEqual(upload.call_args.args[0].shape, (2, 2, 2))
        self.assertEqual(meta.pcp_global_block_table.tolist(), [[7, 8], [9, 10]])
        self.assertEqual(meta.starts.tolist(), [[0, 0], [0, 4]])
        self.assertEqual(meta.chunk_seq_lens_npu.tolist(), [[3, 4], [0, 2]])
        self.assertEqual(meta.chunk_actual_seq_lengths_kv_list, [[3, 12, 28], [0, 0, 4]])
        self.assertEqual(meta.chunk_seq_lens.tolist(), [[3, 9, 16], [0, 0, 4]])
        self.assertEqual(meta.seq_tot, [7, 2])
        self.assertEqual(meta.reorg_indices[0][:12].tolist(), [0, 7, 14, 0, 1, 2, 7, 8, 14, 15, 21, 22])
        self.assertEqual(meta.reorg_indices[1].tolist(), [0, 2, 4, 6])

    def test_empty_rank_uses_the_same_global_chunks_as_query_owners(self):
        # A mixed batch can leave a rank with only replicated decode rows.
        # A wholly idle rank may instead carry a zero-token placeholder.
        for histories, mapping in (([], ()), ([0], (0,)), ([1], (0,)), ([19], (0,))):
            with self.subTest(histories=histories):
                meta = _build_chunks(histories, 16, dcp_size=2, block_size=4, global_lens=[20], mapping=mapping)
                self.assertEqual(meta.seq_tot, [4, 4, 2])
                self.assertEqual(meta.starts.tolist(), [[0], [4], [8]])
                self.assertEqual(meta.reorg_indices[-1].numel(), max(0, sum(histories) - 16))

    def test_empty_history_and_minimum_aligned_workspace(self):
        with patch.object(mla_v1, "async_tensor_h2d") as upload:
            self.assertIsNone(_build_chunks([0, 0], 128, dcp_size=2))
            upload.assert_not_called()
        with self.assertRaisesRegex(ValueError, "fit one aligned chunk"):
            _build_chunks([1], 127, dcp_size=2)
        self.assertEqual(_build_chunks([1], 128, dcp_size=2).chunk_seq_lens.tolist(), [[1]])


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


@pytest.mark.parametrize("dcp_size,interleave", [(2, 1), (2, 128), (4, 4), (4, 128)])
@pytest.mark.parametrize("use_pcp", [False, True])
def test_packed_chunks_reorg_covers_each_history_once(dcp_size, interleave, use_pcp):
    global_lens = [1300, 0, 39, 900, 17]
    if use_pcp and interleave == 128:
        # Check empty shards and both sides of a virtual block against the original token positions.
        block = dcp_size * interleave
        global_lens.extend([23, block - 1, block, block + 1])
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
    for chunk, counts in enumerate(meta.chunk_seq_lens_npu.tolist()):
        senders = []
        for rank in range(dcp_size):
            rows = []
            for request, count in enumerate(counts):
                positions = torch.arange(count) + meta.starts[chunk, request]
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
