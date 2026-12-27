# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config import ParallelConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

from vllm_ascend.models.qwen4_exp.qsa import AscendQSAStateMetadataBuilder, QSAIndexerMetadataBuilder


def _token_to_req_on_cpu(metadata: CommonAttentionMetadata, buffer: torch.Tensor) -> torch.Tensor:
    # Rebuild the row map into each builder's own buffer using the current query offsets.
    query_ends = metadata.query_start_loc_cpu[1:]
    rows = torch.arange(metadata.num_actual_tokens, dtype=query_ends.dtype)
    requests = torch.searchsorted(query_ends, rows, right=True, out_int32=True)
    return buffer[: metadata.num_actual_tokens].copy_(torch.where(rows < query_ends[-1], requests, 0))


@pytest.mark.parametrize("compressed", [False, True])
@torch.inference_mode()
def test_qsa_draft_indexer_metadata_graph_replay(compressed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only metadata refresh is captured. Build the row map outside capture without the Triton kernel.
    monkeypatch.setattr(CommonAttentionMetadata, "token_to_req_indices", _token_to_req_on_cpu)
    torch.npu.set_device(0)
    device = torch.device("npu")
    cache_args = dict(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    spec = (
        MLAAttentionSpec(**cache_args, tokens_per_state=4) if compressed else AttentionSpec(**cache_args, head_size_v=0)
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=3),
        speculative_config=None,
        parallel_config=ParallelConfig(),
    )
    builder = AscendQSAStateMetadataBuilder(spec, ["indexer"], config, device)
    builder.configure_draft_decode_metadata_update(True)
    reference = QSAIndexerMetadataBuilder(spec, ["indexer"], config, device)
    starts = torch.arange(4, dtype=torch.int32)
    metadata = CommonAttentionMetadata(
        query_start_loc=starts.to(device),
        query_start_loc_cpu=starts.clone(),
        seq_lens=torch.tensor([127, 128, 129], dtype=torch.int32, device=device),
        num_reqs=3,
        num_actual_tokens=3,
        max_query_len=1,
        max_seq_len=256,
        block_table_tensor=torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32, device=device),
        slot_mapping=torch.tensor([254, 511, 768], dtype=torch.int64, device=device),
    )
    captured = builder.build(0, metadata)
    if compressed:
        # Model-side LightningIndexer preparation binds persistent length buffers.
        captured.qsa_compressed_lengths = torch.empty_like(metadata.seq_lens)
        captured.qsa_residual_lengths = torch.empty_like(metadata.seq_lens)
        captured.qsa_cu_seqlens_q = torch.empty_like(metadata.query_start_loc)
        captured.qsa_num_live_tokens = metadata.num_actual_tokens
    builder.update_draft_decode_metadata(captured)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        builder.update_draft_decode_metadata(captured)

    for live, seq_lens, slots in ((2, [128, 132, 1], [255, 515, -1]), (3, [132, 128, 136], [259, 511, 775])):
        metadata.query_start_loc_cpu.copy_(starts.clamp_max(live))
        metadata.query_start_loc.copy_(metadata.query_start_loc_cpu)
        metadata.seq_lens.copy_(torch.tensor(seq_lens, dtype=torch.int32, device=device))
        metadata.slot_mapping.copy_(torch.tensor(slots, dtype=torch.int64, device=device))
        graph.replay()
        torch.npu.synchronize()
        expected_lengths = torch.tensor(
            seq_lens[:live] + [0] * (len(seq_lens) - live), dtype=torch.int32, device=device
        )
        torch.testing.assert_close(captured.seq_lens, expected_lengths, rtol=0, atol=0)
        rebuilt = reference.build(0, metadata)
        for field in ("token_to_req", "logical_positions", "visible_blocks", "slot_mapping", "k_work_metadata"):
            torch.testing.assert_close(getattr(captured, field).cpu(), getattr(rebuilt, field).cpu(), rtol=0, atol=0)
        if compressed:
            torch.testing.assert_close(captured.qsa_compressed_lengths, rebuilt.seq_lens // 4, rtol=0, atol=0)
            torch.testing.assert_close(captured.qsa_residual_lengths, rebuilt.seq_lens % 4, rtol=0, atol=0)
            torch.testing.assert_close(captured.qsa_cu_seqlens_q, rebuilt.query_start_loc, rtol=0, atol=0)
