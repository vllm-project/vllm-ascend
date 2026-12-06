# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.flashmla_kv.decode_metadata import (
    allocate_swa_rows,
    build_row_owner,
    build_swa_rows,
    map_long_rows,
)


@pytest.mark.parametrize("page_size", [64, 128])
def test_flashmla_decode_rows_match_physical_pages_and_pad(page_size):
    def npu(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="npu")

    metadata = SimpleNamespace(
        block_table=npu([[2, 3], [4, 5], [0, 0]]),
        query_start_loc=npu([0, 2, 3, 4]),
        flat_slot_mapping=npu([135, 136, 260, -1, -1], torch.int64),
        seq_lens=npu([256, 256, 0]),
        storage_block_size=page_size,
        num_reqs=3,
    )
    logical = npu(
        [[0, page_size + 1, -1], [page_size - 1, 2 * page_size - 1, 0], [4, page_size, 0], [0, 0, 0], [0, 0, 0]]
    )
    lengths = npu([3, 2, 2, 3, 3])
    positions = npu([7, 8, 4, 1000, 2000], torch.int64)
    rows = allocate_swa_rows(positions, logical.shape[1], positions.numel())
    write_slots = positions.new_empty(positions.numel(), dtype=torch.int32)
    build_swa_rows(metadata, logical, lengths, positions, 1024, rows, write_slots=write_slots)

    expected = npu(
        [
            [2 * page_size, 3 * page_size + 1, -1],
            [3 * page_size - 1, 4 * page_size - 1, -1],
            [4 * page_size + 4, 5 * page_size, -1],
            [-1, -1, -1],
            [-1, -1, -1],
        ]
    )
    torch.testing.assert_close(rows[0][:, :3], expected)
    torch.testing.assert_close(rows[0][:, 3:], torch.full_like(rows[0][:, 3:], -1))
    torch.testing.assert_close(rows[1], npu([7, 8, 4, 0, 0]))
    torch.testing.assert_close(rows[2], npu([False, False, False, True, True], torch.bool))
    torch.testing.assert_close(rows[3], npu([1024, 1024, 1024, 0, 0]))
    torch.testing.assert_close(write_slots, npu([135, 136, 260, -1, -1]))

    metadata.flashmla_row_owner = torch.empty_like(positions, dtype=torch.int32)
    build_row_owner(metadata.query_start_loc, metadata.flashmla_row_owner)
    torch.testing.assert_close(metadata.flashmla_row_owner, npu([0, 0, 1, 2, -1]))
    long_slots = map_long_rows(logical, lengths, metadata, page_size, positions.numel())
    torch.testing.assert_close(long_slots, rows[0])


@pytest.mark.parametrize("page_size", [128, 64])
def test_flashmla_replay_uses_refreshed_long_row_owner(page_size):
    from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import write
    from vllm_ascend.third_party import flashmla

    if not flashmla.is_flashmla_available():
        pytest.skip("requires the Ascend FlashMLA extension")

    device = "npu"
    num_tokens = 256
    num_reqs = 64
    topk = 512
    page_count = 1040
    pool_size = 16
    g = torch.Generator().manual_seed(82)

    def cache(rows, width):
        value = torch.zeros((pool_size, rows, 1, width), dtype=torch.uint8, device=device)
        slots = torch.arange(rows, pool_size * rows, dtype=torch.int32, device=device)
        latent = torch.randn((slots.numel(), 512), generator=g, dtype=torch.bfloat16).to(device) * 0.1
        write(value, slots, latent)
        return value

    swa_cache = cache(128, 528)
    long_cache = cache(page_size, 288)
    starts = torch.empty(num_reqs + 1, dtype=torch.int32, device=device)
    lengths = torch.empty(num_reqs, dtype=torch.int32, device=device)
    pages = torch.empty((num_reqs, page_count), dtype=torch.int32, device=device)
    owner = torch.empty(num_tokens, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(query_start_loc=starts, seq_lens=lengths, block_table=pages, flashmla_row_owner=owner)
    logical = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    valid_lengths = torch.empty(num_tokens, dtype=torch.int32, device=device)
    positions = torch.empty(num_tokens, dtype=torch.int32, device=device)
    swa_slots = torch.empty((num_tokens, 128), dtype=torch.int32, device=device)
    native_lengths = torch.empty(num_tokens, dtype=torch.int32, device=device)
    query = torch.randn((num_tokens, 64, 512), generator=g, dtype=torch.bfloat16).to(device) * 0.1
    rope = torch.zeros((131400, 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1
    sink = torch.zeros(64, dtype=torch.float32, device=device)

    def set_inputs(live_rows: int):
        row = torch.arange(num_tokens)
        req = row // 4
        live = row < live_rows
        ref_pages = torch.randint(1, pool_size, (num_reqs, page_count), dtype=torch.int32, generator=g)
        ref_pages[:, 7] = 0
        ref_logical = torch.randint(0, 131072, (num_tokens, topk), dtype=torch.int32, generator=g)
        ref_logical[:, 0] = -1
        ref_logical[:, 1] = 7 * page_size + 1
        ref_lengths = (row * 13 + live_rows).remainder(topk + 1).to(torch.int32)
        ref_swa = torch.arange(128, 256, dtype=torch.int32).expand(num_tokens, 128).clone()
        ref_swa[~live] = -1
        starts.copy_((torch.arange(num_reqs + 1, dtype=torch.int32) * 4).clamp_max_(live_rows))
        lengths.copy_(torch.where(torch.arange(num_reqs) * 4 < live_rows, 131300, 0))
        pages.copy_(ref_pages)
        logical.copy_(ref_logical)
        valid_lengths.copy_(ref_lengths)
        positions.copy_(torch.where(live, row + 131073, 0))
        swa_slots.copy_(ref_swa)
        native_lengths.copy_(live.to(torch.int32) * topk)
        build_row_owner(starts, owner)

        page_ids = ref_logical.clamp_min(0) // page_size
        physical = ref_pages[req[:, None], page_ids.clamp_max(page_count - 1)]
        valid = (
            live[:, None]
            & (torch.arange(topk)[None, :] < ref_lengths[:, None])
            & (ref_logical >= 0)
            & (page_ids < page_count)
            & (physical > 0)
        )
        expected_owner = torch.where(live, req, -1).to(torch.int32)
        expected_slots = torch.where(valid, physical * page_size + ref_logical % page_size, -1).to(torch.int32)
        return expected_owner.to(device), expected_slots.to(device)

    def attention(slots):
        return flashmla.decode(
            False,
            0.0,
            positions,
            False,
            64,
            rope,
            8,
            32,
            True,
            True,
            True,
            query,
            swa_cache,
            swa_slots,
            512**-0.5,
            512,
            attn_sink=sink,
            extra_k_cache=long_cache,
            extra_indices_in_kvcache=slots,
            extra_topk_length=native_lengths,
        )

    set_inputs(num_tokens)
    attention(map_long_rows(logical, valid_lengths, metadata, page_size, num_tokens))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        slots = map_long_rows(logical, valid_lengths, metadata, page_size, num_tokens)
        output = attention(slots)
    for live_rows in (num_tokens, 36, 52, 220, 0, num_tokens):
        expected_owner, expected_slots = set_inputs(live_rows)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(owner, expected_owner)
        torch.testing.assert_close(slots, expected_slots)
        expected_output = attention(expected_slots)
        for result, expected in zip(output[:2], expected_output[:2], strict=True):
            torch.testing.assert_close(result.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
