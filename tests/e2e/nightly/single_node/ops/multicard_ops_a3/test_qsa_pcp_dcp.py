# SPDX-License-Identifier: Apache-2.0
"""QSA PCP-axis numerical gate; launch with torchrun and pytest --noconftest."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("torch_npu")

from vllm.v1.kv_cache_interface import CircularBufferSpec  # noqa: E402

from tests.e2e.nightly.single_node.ops.multicard_ops_a3 import cp_test_utils  # noqa: E402
from tests.e2e.nightly.single_node.ops.multicard_ops_a3.cp_test_utils import (  # noqa: E402
    WORLD,
    _assert_bf16_accuracy,
    _force_chunk_budget,
    paged_cache,
)
from vllm_ascend.attention.context_parallel import common_cp  # noqa: E402
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata  # noqa: E402
from vllm_ascend.models.qwen4_exp import qsa  # noqa: E402
from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention  # noqa: E402
from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter  # noqa: E402
from vllm_ascend.models.qwen4_exp.qsa import (  # noqa: E402
    AscendDCPQSAIndexerMetadataBuilder,
    AscendQSAImpl,
    AscendQSAIndexer,
    _gather_pcp_cache_rows,
)
from vllm_ascend.models.qwen4_exp.qsa_cp import prepare_qsa_dcp_prefill  # noqa: E402

distributed = cp_test_utils.distributed
groups = cp_test_utils.groups

pytestmark = pytest.mark.skipif(WORLD not in (2, 4, 8), reason="requires torchrun with 2, 4 or 8 NPUs")


@pytest.mark.parametrize("decode_tokens", [1, 4])
@torch.inference_mode()
def test_qsa_mixed_cache_gather_preserves_rows(groups, monkeypatch, decode_tokens):
    tp, pcp = groups
    world, rank, chunk = pcp.world_size, pcp.rank_in_group, 3
    total, local_rows = decode_tokens + 2 * world * chunk, decode_tokens + 2 * chunk
    layouts = torch.stack(
        [
            torch.cat(
                (
                    torch.arange(decode_tokens),
                    torch.arange(r * chunk, (r + 1) * chunk) + decode_tokens,
                    torch.arange((2 * world - 1 - r) * chunk, (2 * world - r) * chunk) + decode_tokens,
                )
            )
            for r in range(world)
        ]
    )
    flat = layouts.flatten()
    restore = torch.tensor([(flat == row).nonzero()[0, 0] for row in range(total)], device="npu")
    write_mask = torch.ones_like(layouts, dtype=torch.bool)
    write_mask[1:, :decode_tokens] = False
    starts = torch.tensor([0, decode_tokens, total], dtype=torch.int32)
    local_starts = torch.tensor([0, decode_tokens, decode_tokens + chunk, local_rows], dtype=torch.int32)
    table = torch.tensor([[1], [3]], dtype=torch.int32, device="npu")
    context = SimpleNamespace(
        global_batch=SimpleNamespace(
            num_reqs=2,
            num_tokens=total,
            query_start_loc=starts.npu(),
            query_start_loc_np=starts.numpy(),
            seq_lens=torch.tensor([decode_tokens, total - decode_tokens], device="npu"),
            positions=torch.arange(total, device="npu"),
            num_scheduled_tokens=np.diff(starts.numpy()),
            is_prefilling_np=np.array([False, True]),
        ),
        global_block_tables=(table,),
        global_slot_mappings=torch.arange(total, device="npu").unsqueeze(0),
        local_token_indices=layouts[rank].npu(),
        local_num_tokens=local_rows,
        hidden_restore_idx=restore,
        padded_gather_idx=flat.npu(),
        gathered_kv_write_mask=write_mask.flatten().npu(),
    )
    common = AscendCommonAttentionMetadata(
        query_start_loc=local_starts.npu(),
        query_start_loc_cpu=local_starts,
        seq_lens=torch.tensor([decode_tokens, (rank + 1) * chunk, (2 * world - rank) * chunk], device="npu"),
        num_reqs=3,
        num_actual_tokens=local_rows,
        max_query_len=max(decode_tokens, chunk),
        max_seq_len=total,
        block_table_tensor=table[[0, 1, 1]],
        slot_mapping=torch.zeros(local_rows, dtype=torch.long, device="npu"),
        is_prefilling=torch.tensor([False, True, True]),
        pcp_context=context,
        pcp_cache_group_idx=0,
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=total),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, parallel_drafting=False, max_num_new_slots_for_drafting=0
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=world, cp_kv_cache_interleave_size=4, pcp_shard_decode_requests=False
        ),
    )
    monkeypatch.setattr(common_cp, "get_dcp_group", lambda: pcp)
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: pcp)
    spec = CircularBufferSpec(block_size=4, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    metadata = AscendDCPQSAIndexerMetadataBuilder(spec, ["raw"], config, torch.device("npu")).build(0, common)
    expected = (torch.arange(total * 8).reshape(total, 2, 4) + tp.rank_in_group * 8192).npu()
    result = _gather_pcp_cache_rows(expected[layouts[rank].npu()], context, total, metadata.pcp_cache_gather)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("query_lengths", [(128, 128), (128, 127), (3, 0, 5)])
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("interleave", [4, 128])
@torch.inference_mode()
def test_qsa_prefill_segments_preserve_causal_indices(groups, query_lengths, prepared, interleave):
    """PCP segments share paged K but retain independent causal query bounds."""
    tp, pcp = groups
    torch.manual_seed(218 + tp.rank_in_group)
    compressed = torch.randn(512, 1, 128, dtype=torch.bfloat16, device="npu")
    cache, table = paged_cache(compressed, pcp.world_size, pcp.rank_in_group, interleave // 4, 32)
    ends = [1024 + 67 * i if length else 0 for i, length in enumerate(query_lengths)]
    positions = torch.cat(
        [torch.arange(end - length, end, dtype=torch.int32, device="npu") for end, length in zip(ends, query_lengths)]
    )
    requests = torch.repeat_interleave(
        torch.arange(len(ends), dtype=torch.int32, device="npu"), torch.tensor(query_lengths, device="npu")
    )
    rows = sum(query_lengths)
    side = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=table.expand(len(ends), -1).contiguous(),
        logical_positions=positions,
        token_to_req=requests,
        seq_lens=torch.tensor(ends, dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, *np.cumsum(query_lengths)], dtype=torch.int32, device="npu"),
        visible_blocks=(positions + 1) // 4,
        dcp_size=pcp.world_size,
        dcp_rank=pcp.rank_in_group,
        dcp_interleave=interleave,
    )
    context = SimpleNamespace(
        global_batch=SimpleNamespace(num_reqs=1, seq_lens_np=np.array([2048])),
        global_block_tables=(table,),
        global_block_table_num_blocks=torch.tensor([[table.shape[1]]], device="npu"),
        local_to_global_req_indices=(0,) * len(ends),
    )
    prepare_qsa_dcp_prefill(
        side,
        SimpleNamespace(
            pcp_context=context,
            pcp_cache_group_idx=0,
            seq_lens=side.seq_lens,
            query_start_loc_cpu=torch.tensor([0, *np.cumsum(query_lengths)]),
        ),
        pcp.world_size,
        interleave,
        32,
        4,
    )
    indexer = object.__new__(AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=cache)
    indexer.dcp_group, indexer.token_topk, indexer.compress_ratio = pcp, 2048, 4
    indexer.index_n_heads, indexer.index_head_dim = 4, 128
    if prepared:
        adapter = object.__new__(Qwen4ExpPreparedInputAdapter)
        adapter._prepare_lightning(SimpleNamespace(indexer=indexer), side, full_graph=False, prepared_this_step={})
    query = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device="npu")
    result = indexer._select(query, side, None).cpu()
    # Visible groups fit below Top512, so every causal group must be returned.
    for row, position in enumerate(positions.cpu().tolist()):
        count, residual = divmod(position + 1, 4)
        ids = result[row, :512]
        assert sorted(ids[ids >= 0].tolist()) == list(range(count))
        assert result[row, 512 : 512 + residual].tolist() == list(range(count * 4, position + 1))
        assert (result[row, 512 + residual :] == -1).all()


@pytest.mark.parametrize("rows", [1, 64])
@pytest.mark.parametrize("interleave", [4, 128])
@torch.inference_mode()
def test_qsa_decode_graph_updates_empty_and_nonempty_shards(groups, rows, interleave):
    """One captured graph must follow changing lengths, including empty ranks."""
    tp, pcp = groups
    torch.manual_seed(229 + tp.rank_in_group)
    cache, table = paged_cache(
        torch.randn(512, 1, 128, dtype=torch.bfloat16, device="npu"),
        pcp.world_size,
        pcp.rank_in_group,
        interleave // 4,
        32,
    )
    positions = torch.full((rows,), 2047, dtype=torch.int32, device="npu")
    side = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=table,
        logical_positions=positions,
        token_to_req=torch.zeros(rows, dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([2048], dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device="npu"),
        visible_blocks=(positions + 1) // 4,
        dcp_size=pcp.world_size,
        dcp_rank=pcp.rank_in_group,
        dcp_interleave=interleave,
    )
    indexer = object.__new__(AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=cache)
    indexer.dcp_group, indexer.token_topk, indexer.compress_ratio = pcp, 2048, 4
    indexer.index_n_heads, indexer.index_head_dim = 4, 128
    adapter = object.__new__(Qwen4ExpPreparedInputAdapter)
    adapter._metadata_buffers = {}
    layer = SimpleNamespace(indexer=indexer)
    adapter._prepare_lightning(layer, side, full_graph=True, prepared_this_step={})
    query = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device="npu")
    indexer._select(query, side, None)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = indexer._select(query, side, None)
    for lengths in ([3] * rows, [3, 4, 7, 32, 125, 2048] * rows, [2048] * rows, [3] * rows):
        lengths = lengths[:rows]
        positions.copy_(torch.tensor(lengths, dtype=torch.int32, device="npu") - 1)
        side.visible_blocks.copy_((positions + 1) // 4)
        adapter._prepare_lightning(layer, side, full_graph=True, prepared_this_step={})
        query.mul_(0.5)
        graph.replay()
        result = output.cpu()
        for row, length in enumerate(lengths):
            count, residual = divmod(length, 4)
            expected = [
                i // (pcp.world_size * (interleave // 4)) * (interleave // 4) + i % (interleave // 4)
                for i in range(count)
                if i // (interleave // 4) % pcp.world_size == pcp.rank_in_group
            ]
            ids = result[row, :512]
            assert sorted(ids[ids >= 0].tolist()) == expected
            assert result[row, 512 : 512 + residual].tolist() == list(range(count * 4, length))
            assert (result[row, 512 + residual :] == -1).all()


@pytest.mark.parametrize(
    "phase,rows",
    [("prefill", 1), ("empty_prefill", 1), ("decode", 1), ("decode", 64), ("decode_graph", 1), ("decode_graph", 64)],
)
@pytest.mark.parametrize("length", [3, 2051])
@pytest.mark.parametrize("interleave", [4, 128, 512])
@torch.inference_mode()
def test_qsa_pcp_axis_matches_full_attention(groups, phase, rows, length, interleave, chunked=False):
    """Exercise LI, shared TopK, page restoration, GBSA and PCP LSE merge.

    Distinct seeds per TP column detect accidental cross-TP communication.
    Complete-group counts stay below Top512 so the independent reference uses
    every visible group, avoiding ambiguous ties at a TopK cutoff.
    """
    tp, pcp = groups
    torch.manual_seed(192 + tp.rank_in_group)
    world, rank = pcp.world_size, pcp.rank_in_group
    keys = torch.randn(length, 2, 256, dtype=torch.bfloat16, device="npu")
    values = torch.randn_like(keys)
    compressed = torch.randn(length // 4, 1, 128, dtype=torch.bfloat16, device="npu")
    key_cache, table = paged_cache(keys, world, rank, interleave)
    value_cache, _ = paged_cache(values, world, rank, interleave)
    index_cache, index_table = paged_cache(compressed, world, rank, interleave // 4, 32)
    rows = 0 if phase == "empty_prefill" and rank == 0 else rows
    query = torch.randn(rows, 4, 256, dtype=torch.bfloat16, device="npu")
    index_query = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device="npu")
    positions = torch.full((rows,), length - 1, dtype=torch.int32, device="npu")
    if "prefill" in phase:
        positions = torch.arange(length - rows, length, dtype=torch.int32, device="npu")
    requests = torch.zeros(rows, dtype=torch.int32, device="npu")
    lengths = torch.tensor([length], dtype=torch.int32, device="npu")
    side = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=index_table,
        logical_positions=positions,
        token_to_req=requests,
        seq_lens=lengths,
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32, device="npu"),
        visible_blocks=(positions + 1) // 4,
        dcp_size=world,
        dcp_rank=rank,
        dcp_interleave=interleave,
    )
    main = SimpleNamespace(num_actual_tokens=rows, block_table=table)
    if "prefill" in phase:
        for metadata, ratio in ((main, 1), (side, 4)):
            context = SimpleNamespace(
                global_batch=SimpleNamespace(num_reqs=1, seq_lens_np=np.array([length])),
                global_block_tables=(metadata.block_table,),
                global_block_table_num_blocks=torch.tensor([[metadata.block_table.shape[1]]], device="npu"),
                local_to_global_req_indices=(0,) if rows else (),
            )
            prepare_qsa_dcp_prefill(
                metadata,
                SimpleNamespace(
                    pcp_context=context,
                    pcp_cache_group_idx=0,
                    seq_lens=lengths,
                    query_start_loc_cpu=torch.tensor([0, rows] if rows else [0]),
                ),
                world,
                interleave,
                128 // ratio,
                ratio,
            )
    indexer = object.__new__(AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=index_cache)
    indexer.dcp_group, indexer.token_topk, indexer.compress_ratio = pcp, 2048, 4
    layer = SimpleNamespace(
        indexer=indexer, topk_indices_buffer=torch.empty(rows, 2048, dtype=torch.int32, device="npu")
    )
    impl = object.__new__(AscendQSAImpl)
    impl.dcp_size, impl.dcp_rank, impl.dcp_interleave = world, rank, interleave
    impl.dcp_group, impl.pcp_group, impl.tp_group = pcp, pcp, tp
    output = torch.empty_like(query)

    def run():
        indexer._select(index_query, side, layer.topk_indices_buffer)
        return impl._dispatch_qsa(layer, query, (key_cache, value_cache), main, output, requests, positions, lengths)

    run()
    if chunked:
        from vllm_ascend.attention.context_parallel.kv_chunk_utils import kv_cache_row_bytes

        parts = main.qsa_dcp_chunk_plan.chunks(kv_cache_row_bytes((key_cache, value_cache)))
        assert len(parts) > 1
    graph = None
    if phase == "decode_graph":
        run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        query.mul_(0.5)
        graph.replay()
    if rows:
        full_key, full_table = paged_cache(keys, 1, 0, 4)
        full_value, _ = paged_cache(values, 1, 0, 4)
        selected = torch.full((rows, 515), -1, dtype=torch.int32, device="npu")
        selected[:, : length // 4] = torch.arange(length // 4, device="npu")
        tail = (positions + 1)[:, None] // 4 * 4 + torch.arange(3, device="npu")
        selected[:, 512:] = tail.masked_fill(tail > positions[:, None], -1)
        reference = qsa_gbsa_attention(
            query, full_key, full_value, selected, full_table, requests, positions, lengths, torch.empty_like(query)
        )
        if chunked:
            # Check both schedules against an independent dense FP32 oracle.
            q = query.cpu().float().transpose(0, 1)
            k = keys.cpu().float().repeat_interleave(query.shape[1] // keys.shape[1], dim=1).transpose(0, 1)
            v = values.cpu().float().repeat_interleave(query.shape[1] // values.shape[1], dim=1).transpose(0, 1)
            scores = q @ k.transpose(1, 2) / query.shape[-1] ** 0.5
            scores.masked_fill_(torch.arange(length)[None, None, :] > positions.cpu()[None, :, None], -torch.inf)
            dense = (torch.softmax(scores, dim=-1) @ v).transpose(0, 1)
            _assert_bf16_accuracy(output, dense, "chunked")
            _assert_bf16_accuracy(reference, dense, "full")
        torch.testing.assert_close(output, reference, rtol=0.02, atol=0.02)
    torch.npu.synchronize()
    if graph is not None:
        graph.reset()


@pytest.mark.parametrize("phase", ["prefill", "empty_prefill"])
@pytest.mark.parametrize("interleave", [4, 128])
def test_chunked_qsa_attention_matches_full_history(groups, monkeypatch, phase, interleave):
    _force_chunk_budget(monkeypatch, 2 << 20)
    test_qsa_pcp_axis_matches_full_attention(groups, phase, 16, 2051, interleave, chunked=True)


@pytest.mark.parametrize("interleave", [4, 128])
def test_chunked_qsa_indexer_preserves_global_candidates(groups, monkeypatch, interleave):
    _force_chunk_budget(monkeypatch, 64 << 10)
    test_qsa_prefill_segments_preserve_causal_indices(groups, (3, 0, 5), False, interleave)
