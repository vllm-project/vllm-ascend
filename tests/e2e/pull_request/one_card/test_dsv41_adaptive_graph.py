# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 MRV2 metadata and C2 consumer under one reused FULL graph."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config import CUDAGraphMode
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.dsa_v41 import AscendDSAV41StateMetadataBuilder, DeepseekV41StateBackend
from vllm_ascend.core.kv_cache_compat import CircularBufferSpec
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.ops.triton.compressor.compressor_triton import _cube_core_num, compressor_from_projected
from vllm_ascend.worker.v2.model_states import default


@pytest.mark.parametrize("max_query_len", [6, STATE_RING_ROWS])
def test_v41_runner_full_graph_replays_variable_budgets(monkeypatch, max_query_len):
    # No checkpoint or draft allocator is needed: the inputs are the per-request
    # boundaries produced by adaptive verification, with deliberately stale CPU
    # lengths. Exercise the real runner -> common metadata -> V4.1 state builder.
    device = torch.device("npu:0")
    tokens, requests, width = 2 * max_query_len, 4, 512
    # Capture the largest live prefix supported by this fixed bucket. Runtime
    # metadata may shrink/grow that prefix without changing any graph address.
    logical_tokens = tokens
    capture_lengths = [max_query_len, max_query_len]
    capture_starts = [0, capture_lengths[0], logical_tokens, logical_tokens, logical_tokens]
    config: Any = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens, max_num_seqs=requests),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(head_dim=width, qk_rope_head_dim=64, sliding_window=128)
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, tensor_parallel_size=1),
    )
    spec = CircularBufferSpec(block_size=STATE_RING_ROWS, num_kv_heads=1, head_size=2 * width, dtype=torch.float32)
    name = "model.layers.2.self_attn.compressor.state_cache"
    builder = AscendDSAV41StateMetadataBuilder(spec, [name], config, device)
    # Static source RoPE is a model-loading fixture; no model forward is mocked.
    rope = torch.ones(1024, 1, 1, 64, dtype=torch.float32, device=device)
    assert builder._c2_source_cos.shape[-1] == rope.shape[-1]
    builder._c2_full_source_rope = (rope, rope)
    groups = [
        [
            AttentionGroup(
                backend=DeepseekV41StateBackend,
                layer_names=[name],
                kv_cache_spec=spec,
                kv_cache_group_id=0,
                metadata_builders=[builder],
            )
        ],
        [],
    ]
    read_spec = AttentionSpec(block_size=128, num_kv_heads=1, head_size=width, dtype=torch.bfloat16)
    cache_config: Any = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec), SimpleNamespace(kv_cache_spec=read_spec)]
    )
    runner_state: Any = default.AscendModelState.__new__(default.AscendModelState)
    runner_state.model = torch.nn.Module()
    runner_state.vllm_config = config
    runner_state.model_config = SimpleNamespace(max_model_len=1024)
    runner_state.decoder_replay = None
    monkeypatch.setattr(default, "get_ascend_config", lambda: SimpleNamespace(xlite_graph_config=None))
    batch: Any = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=requests,
        num_tokens=logical_tokens,
        num_tokens_after_padding=tokens,
        # Runtime host boundaries remain balanced placeholders; device query
        # boundaries carry the actual per-request verification budgets.
        query_start_loc_np=np.array(capture_starts, dtype=np.int32),
        query_start_loc=torch.tensor(capture_starts, dtype=torch.int32, device=device),
        num_scheduled_tokens=torch.tensor(capture_lengths),
        max_query_len=max_query_len,
        is_prefilling_np=np.zeros(requests, dtype=bool),
        prefill_runs_as_decode_np=None,
        seq_lens=torch.tensor(
            [121 + capture_lengths[0], 255 + capture_lengths[1], 999, 999], dtype=torch.int32, device=device
        ),
        seq_lens_np=np.array([121 + capture_lengths[0], 255 + capture_lengths[1], 0, 0], dtype=np.int32),
        num_computed_tokens_np=np.array([121, 255, 0, 0], dtype=np.int32),
        dcp_local_seq_lens=None,
        positions=torch.tensor(
            [*range(121, 121 + capture_lengths[0]), *range(255, 255 + capture_lengths[1])]
            + [299] * (tokens - logical_tokens),
            dtype=torch.int64,
            device=device,
        ),
        attn_state=None,
    )
    live_ring_blocks = torch.tensor([[2], [5], [0], [0]], dtype=torch.int32, device=device)
    context_blocks = torch.tensor([[2, 3], [5, 6], [0, 0], [0, 0]], dtype=torch.int32, device=device)
    blocks = (live_ring_blocks.clone(), context_blocks.clone())
    slots = torch.full((len(blocks), tokens), -1, dtype=torch.int64, device=device)
    generator = torch.Generator().manual_seed(19)
    initial = torch.randn(8, STATE_RING_ROWS, 2 * width, generator=generator) * 0.1
    state = initial.to(device)
    kv = torch.zeros(tokens, width, dtype=torch.float32, device=device)
    scores = torch.zeros_like(kv)
    output = torch.empty_like(kv, dtype=torch.bfloat16)
    cores = _cube_core_num()

    def prepare(*, for_capture=False):
        metadata = runner_state.prepare_attn(
            batch,
            CUDAGraphMode.FULL,
            block_tables=blocks,
            slot_mappings=slots,
            attn_groups=groups,
            kv_cache_config=cache_config,
            for_capture=for_capture,
        )[name]
        assert metadata.max_query_len == max_query_len
        return metadata

    def forward(*, for_capture=False):
        metadata = prepare(for_capture=for_capture)
        compressor_from_projected(
            kv,
            scores,
            state,
            metadata.c2_ring_metadata,
            output,
            max_query_len=metadata.max_query_len,
            num_cores=cores,
            prev_rows=None,
            prev_row_indices=None,
        )

    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        forward()
        with torch.npu.graph(graph, stream=stream):
            forward(for_capture=True)
    torch.npu.synchronize()
    # Reuse this graph throughout; accept only the anchor between iterations,
    # so the next residual can reference a row preceding a rejected suffix.
    reference_state = initial.clone()
    state.copy_(initial)
    captured_metadata = runner_state.attn_metadata[name]
    addresses = {
        field: getattr(captured_metadata, field).data_ptr()
        for field in ("c2_ring_metadata", "c2_complete_mask", "c2_source_positions")
    }
    # Simulate the tables and positions after upstream set_dummy_context:
    # the ring IDs alias live pages and ordinary attention has KV to read.
    # Restage only metadata, then replay the same graph used by real requests.
    batch.is_dummy = True
    batch.valid_dummy_state_slots = False
    with torch.npu.stream(stream):
        stream.wait_stream(torch.npu.default_stream())
        dummy_metadata = prepare(for_capture=True)
        graph.replay()
    torch.npu.synchronize()
    assert dummy_metadata.c2_ring_metadata.data_ptr() == addresses["c2_ring_metadata"]
    assert dummy_metadata.c2_ring_metadata[1].cpu().tolist() == [0] * requests
    assert dummy_metadata.c2_ring_metadata[4].cpu().tolist() == [0] * requests
    assert torch.equal(blocks[1], context_blocks)
    assert torch.equal(state.cpu().view(torch.uint8), initial.view(torch.uint8))

    batch.is_dummy = False
    batch.valid_dummy_state_slots = None
    blocks[0].copy_(live_ring_blocks)
    histories = [121, 255]
    for lengths in (
        [max_query_len, 1],
        [1, 1],
        [1, max_query_len],
        capture_lengths,
        [2, 3],
        capture_lengths,
    ):
        live_tokens = sum(lengths)
        assert live_tokens <= tokens and max(lengths) <= max_query_len
        starts = [0, lengths[0], live_tokens, live_tokens, live_tokens]
        batch.num_tokens = live_tokens
        host_split = (live_tokens + 1) // 2
        batch.query_start_loc_np[:] = [0, host_split, live_tokens, live_tokens, live_tokens]
        batch.num_scheduled_tokens = torch.tensor([host_split, live_tokens - host_split])
        kv_cpu = torch.randn(tokens, width, generator=generator) * 0.1
        scores_cpu = torch.randn(tokens, width, generator=generator) * 0.1
        expected = torch.zeros(tokens, width, dtype=torch.bfloat16)
        positions = torch.full((tokens,), 299, dtype=torch.int64)
        for req, (history, count, page) in enumerate(zip(histories, lengths, [2, 5])):
            for local in range(count):
                row, pos = starts[req] + local, history + local
                positions[row] = pos
                reference_state[page, pos % STATE_RING_ROWS] = torch.cat((kv_cpu[row], scores_cpu[row]))
                if pos % 2:
                    pair = reference_state[page, [(pos - 1) % STATE_RING_ROWS, pos % STATE_RING_ROWS]]
                    expected[row] = (pair[:, :width] * pair[:, width:].softmax(0)).sum(0).bfloat16()
        with torch.npu.stream(stream):
            stream.wait_stream(torch.npu.default_stream())
            kv.copy_(kv_cpu)
            scores.copy_(scores_cpu)
            batch.query_start_loc.copy_(torch.tensor(starts, dtype=torch.int32))
            batch.seq_lens.copy_(torch.tensor([h + n for h, n in zip(histories, lengths)] + [999, 999]))
            batch.positions.copy_(positions)
            # Match runtime input preparation, then replay the original graph.
            # No eager compressor call is allowed to update the ring here.
            metadata = prepare()
            assert metadata.num_actual_tokens == live_tokens
            assert metadata.num_input_tokens == tokens
            assert addresses == {field: getattr(metadata, field).data_ptr() for field in addresses}
            output.fill_(float("nan"))
            graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(state.cpu(), reference_state, rtol=0, atol=0)
        metadata = runner_state.attn_metadata[name]
        assert metadata.c2_ring_metadata[1].cpu().tolist() == lengths + [0, 0]
        assert metadata.c2_ring_metadata[4].cpu().tolist() == [2, 5, 0, 0]
        assert not metadata.c2_complete_mask[live_tokens:].any().item()
        assert torch.count_nonzero(output[live_tokens:]).item() == 0
        histories = [h + 1 for h in histories]
