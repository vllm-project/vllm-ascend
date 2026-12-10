# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DSV4.1 source-20 index-group replay using the real Ascend HiSparse data path."""

from dataclasses import dataclass

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseRuntime, ResolvedHiSparseConfig
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.models.deepseek_v41.hisparse import prepare_source_attention, resolve_attention
from vllm_ascend.utils import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="DSV4.1 source-20 packed KV replay requires Ascend 950")
BLOCK = 128
ROW_BYTES = 320
TOP_K = 512
QUERY_ROWS = 6  # Target plus five speculative verification rows.
VALID_TOP_K = 2
REGION_ROWS = 3584
LEADERS = (20, 24)
LAYERS = tuple(layer for leader in LEADERS for layer in range(leader, leader + 4))


@dataclass
class DecodeMetadata:
    num_decode_tokens: int
    num_actual_tokens: int
    num_reqs: int
    storage_block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    block_table: torch.Tensor
    cache_seq_lens: torch.Tensor
    cmp_residual: torch.Tensor | None = None


@torch.inference_mode()
def test_dsv41_hisparse_source20_two_index_groups_replay():
    device = torch.device("npu", torch.npu.current_device())
    source_blocks = torch.tensor([2, 1], dtype=torch.int32)
    host = allocate_mapped_host((3 * BLOCK, ROW_BYTES), torch.uint8)
    row = torch.arange(host.shape[0])
    column = torch.arange(ROW_BYTES)
    host.copy_((row[:, None] * 37 + column[None, :] * 13).to(torch.uint8))
    # Use unique markers even for rows separated by a multiple of 256.
    host[:, 0] = row.remainder(256).to(torch.uint8)
    host[:, 1] = (row // 256).to(torch.uint8)

    hot_blocks = 1 + REGION_ROWS // BLOCK
    hot_stride_rows = 2 * BLOCK
    hot_storage = torch.zeros(hot_blocks * hot_stride_rows * ROW_BYTES, dtype=torch.uint8, device=device)
    runtime = HiSparseRuntime(
        ResolvedHiSparseConfig(TOP_K, REGION_ROWS, QUERY_ROWS * TOP_K),
        max_num_reqs=1,
        row_width=ROW_BYTES,
        kv_dtype=torch.uint8,
        device=device,
        # Deliberately one window: each index leader must reset the swap cursor.
        max_swap_rows=QUERY_ROWS,
    )
    runtime.bind_hot_cache(
        hot_storage,
        byte_offset=0,
        block_stride=hot_stride_rows * ROW_BYTES,
        num_blocks=hot_blocks,
        block_size=BLOCK,
        block_table=torch.arange(1, hot_blocks, dtype=torch.int32, device=device)[None, :],
    )
    runtime.bind_source_cache(host, registered_host_pool=host)
    runtime.request_state_indices = torch.zeros(1, dtype=torch.int32, device=device)
    handle = HiSparseCacheHandle(runtime)
    handle.source_block_table = source_blocks[None, :].to(device)
    # No resident pages: the selected rows must resolve through the Host pool.
    handle.bind_cache(
        torch.zeros(BLOCK * ROW_BYTES, dtype=torch.uint8, device=device),
        byte_offset=0,
        block_stride=BLOCK * ROW_BYTES,
        num_blocks=1,
        block_size=BLOCK,
        block_table=torch.zeros((1, 2), dtype=torch.int32, device=device),
        slot_mapping=torch.full((QUERY_ROWS,), -1, dtype=torch.int32, device=device),
    )
    prepare_source_attention(handle)

    metadata = DecodeMetadata(
        num_decode_tokens=QUERY_ROWS,
        num_actual_tokens=QUERY_ROWS,
        num_reqs=1,
        storage_block_size=BLOCK,
        req_id_per_token=torch.zeros(QUERY_ROWS, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, QUERY_ROWS], dtype=torch.int32, device=device),
        block_table=handle.block_table,
        cache_seq_lens=torch.tensor([2 * BLOCK], dtype=torch.int32, device=device),
    )
    logical_topk = torch.empty((len(LEADERS), QUERY_ROWS, TOP_K), dtype=torch.int32, device=device)
    lengths = torch.full((QUERY_ROWS, 1), VALID_TOP_K, dtype=torch.int32, device=device)
    row_payloads = torch.empty((len(LAYERS), QUERY_ROWS, VALID_TOP_K, ROW_BYTES), dtype=torch.uint8, device=device)
    physical_indices = torch.empty((len(LAYERS), QUERY_ROWS, TOP_K), dtype=torch.int32, device=device)
    valid_counts = torch.empty((len(LAYERS), QUERY_ROWS, 1), dtype=torch.int32, device=device)

    def select_inputs(offset):
        rows = torch.arange(QUERY_ROWS, dtype=torch.int32) + offset
        selected = torch.stack(
            (
                torch.stack((5 + rows, 80 + rows), dim=1),
                torch.stack((80 + rows, 140 + rows), dim=1),
            )
        )
        fixture = torch.full(logical_topk.shape, 250, dtype=torch.int32)
        fixture[:, :, :VALID_TOP_K] = selected
        logical_topk.copy_(fixture)
        return selected

    def forward():
        for index, layer in enumerate(LAYERS):
            group = index // 4
            leader = layer == LEADERS[group]
            # Deliberately give followers the other group's inputs. They must
            # use the binding from their own leader, not these unused inputs.
            supplied = logical_topk[group if leader else 1 - group]
            cache, attention_metadata, physical, count = resolve_attention(
                handle,
                metadata,
                supplied,
                new_index_group=leader,
                logical_lengths=lengths,
            )
            if count.ndim == 1:
                count = count.unsqueeze(-1)
            physical_indices[index].copy_(physical)
            valid_counts[index].copy_(count)
            selected = physical[:, :VALID_TOP_K].long().reshape(-1)
            block_ids = attention_metadata.block_table[0].index_select(0, selected // BLOCK)
            mapped_rows = block_ids * BLOCK + selected % BLOCK
            # Read the same packed view and table passed to attention before
            # the next leader reuses the physical-index scratch rows.
            row_payloads[index].copy_(
                cache.view(-1, ROW_BYTES).index_select(0, mapped_rows).view_as(row_payloads[index])
            )

    def verify(selected, expected_stats):
        torch.npu.synchronize()
        expected_ids = source_blocks[selected.long() // BLOCK] * BLOCK + selected % BLOCK
        expected = host.index_select(0, expected_ids.flatten()).view(len(LEADERS), QUERY_ROWS, VALID_TOP_K, ROW_BYTES)
        expected = expected.repeat_interleave(4, dim=0)
        torch.testing.assert_close(row_payloads.cpu(), expected, atol=0, rtol=0)
        actual_counts = valid_counts.cpu()
        torch.testing.assert_close(actual_counts, torch.full_like(actual_counts, VALID_TOP_K))
        actual_indices = physical_indices.cpu()
        assert (actual_indices[..., :VALID_TOP_K] >= 0).all()
        assert (actual_indices[..., VALID_TOP_K:] == -1).all()
        for begin in (0, 4):
            torch.testing.assert_close(actual_indices[begin : begin + 4], actual_indices[begin].expand(4, -1, -1))
        stats = tuple(runtime.index_group.swap_stats.cpu().tolist())
        assert stats == expected_stats, stats
        return row_payloads.cpu().clone(), stats

    select_inputs(0)
    capture_stream = torch.npu.Stream(device=device)
    capture_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(capture_stream):
        forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=capture_stream):
        forward()

    def reset_cold():
        runtime.reset_hot_state()
        # Clear the payload as well as the residency table, so a replay
        # that skips the Host copy cannot pass by reading old hot bytes.
        hot_storage.fill_(0xA7)

    for offset in (0, 20):
        selected = select_inputs(offset)
        reset_cold()
        forward()
        expected_events = (QUERY_ROWS, 3 * QUERY_ROWS)
        eager, _ = verify(selected, expected_events)
        reset_cold()
        graph.replay()
        replay, stats = verify(selected, expected_events)
        torch.testing.assert_close(replay, eager, atol=0, rtol=0)

        # The same captured graph must also preserve both selections when
        # their rows are already hot, without adding any Host misses.
        graph.replay()
        warm, warm_stats = verify(selected, (5 * QUERY_ROWS, 3 * QUERY_ROWS))
        torch.testing.assert_close(warm, eager, atol=0, rtol=0)
