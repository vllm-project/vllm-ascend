# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import write_mxfp4_indexer_cache

pytestmark = pytest.mark.skipif(not is_950(), reason="requires Ascend 950")


@pytest.mark.parametrize("with_query", [False, True])
def test_folded_writer_matches_two_pass_graph_replay(with_query):
    """Check cache writes and dense-query formatting across graph replays."""
    tokens, rows, pages, heads = 32, 128, 3, 32
    torch.manual_seed(42)
    device = "npu"
    x = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
    query = None
    if with_query:
        sf_host = torch.randint(0, 256, (tokens, heads, 4), dtype=torch.uint8)
        # Distinct words and a high bit set on the first masked K row.
        sf_host[0, 0] = torch.tensor([0x01, 0x02, 0x03, 0x84], dtype=torch.uint8)
        weights_host = torch.randn(tokens, heads, dtype=torch.float32)
        query = (sf_host.to(device), weights_host.to(device))
    slots = torch.empty((tokens, 2), dtype=torch.int32, device=device)
    token = torch.arange(tokens, dtype=torch.int32)
    pages_host = (token // 8) % pages

    def allocate_planes():
        # Distinct page paddings catch accidental reuse of the raw plane stride.
        key = torch.full((pages, rows + 16, 1, 64), 165, device=device, dtype=torch.uint8)[:, :rows]
        scale = torch.full((pages, rows + 32, 1, 4), 165, device=device, dtype=torch.uint8)[:, :rows]
        folded = torch.full((pages, rows // 8 + 1, 1, 544), 165, device=device, dtype=torch.uint8)[:, : rows // 8]
        return key, scale, folded

    actual, expected = allocate_planes(), allocate_planes()

    def write():
        return write_mxfp4_indexer_cache(x, slots, *actual[:2], dense_query=query, folded=actual[2])

    slots.fill_(-1)
    write()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = write()
    for offset in (0, rows - 4):
        addresses = torch.stack((pages_host, (token + offset) % rows), dim=1)
        addresses[::7] = -1
        slots.copy_(addresses)
        x.neg_()
        if query is not None:
            sf_host = torch.bitwise_not(sf_host)
            weights_host = -weights_host
            query[0].copy_(sf_host)
            query[1].copy_(weights_host)
        graph.replay()
        write_mxfp4_indexer_cache(x, slots, *expected[:2])
        fold_indexer_cache_rows(expected[:2], expected[2], slots)
        for got, want in zip(actual, expected):
            assert torch.equal(got, want)
        if query is not None:
            # Build each scale word from its bytes with an explicit little-endian
            # order. Compare all query rows, including those with masked K slots.
            b0, b1, b2, b3 = sf_host.reshape(-1, 4).to(torch.int32).unbind(dim=1)
            expected_sf = torch.stack((b0 | (b1 << 8), b2 | (b3 << 8)), dim=1).to(torch.int16)
            packed_sf, bf16_weights = outputs
            assert packed_sf.stride() == (1, tokens * heads)
            torch.testing.assert_close(packed_sf.cpu(), expected_sf, atol=0, rtol=0)
            torch.testing.assert_close(bf16_weights.cpu(), weights_host.to(torch.bfloat16), atol=0, rtol=0)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("with_lengths", [False, True])
def test_paged_mqa_rows_match_reference(ratio, with_lengths):
    from vllm_ascend.ops.triton.prepare_indexer_indices import build_mqa_rows

    positions = [0, 7, 9, 125, 253, 355, 0, 0]
    slots = [5, -1, 7, 8, 9, 10, -1, -1]
    ends = [2, 6]
    used = [3, 160]
    page_rows, topk = 128, 32
    request_pages = [[11, 0, 0], [21, 22, 0]]
    inputs = torch.tensor(positions, dtype=torch.int64, device="npu"), torch.tensor(slots, device="npu")
    metadata = SimpleNamespace(
        block_table=torch.tensor(request_pages, dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, *ends], dtype=torch.int32, device="npu"),
        cache_seq_lens=torch.tensor(used, dtype=torch.int32, device="npu"),
        num_reqs=len(ends),
    )
    lengths = torch.empty(len(positions), dtype=torch.int32, device="npu") if with_lengths else None
    visible, owners, pages = build_mqa_rows(*inputs, metadata, topk, lengths, ratio, page_rows)

    expected_visible, expected_owners, expected_pages = [], [], []
    for row, (position, slot) in enumerate(zip(positions, slots)):
        owner = next((req for req, end in enumerate(ends) if row < end), None)
        bound = min((position + 1) // ratio, used[owner]) if owner is not None and slot >= 0 else 0
        expected_visible.append(bound)
        if owner is not None and bound > 0:
            expected_owners.append(owner)
            count = (used[owner] + page_rows - 1) // page_rows
            expected_pages.append(request_pages[owner][:count])
        else:
            expected_owners.append(len(ends) + row)
            expected_pages.append([])
    assert visible.tolist() == expected_visible
    assert owners.tolist() == expected_owners
    for actual, expected in zip(pages.tolist(), expected_pages):
        assert actual[: len(expected)] == expected
    if lengths is not None:
        assert lengths.tolist() == [min(topk, length) for length in expected_visible]
