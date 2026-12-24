# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type, is_950
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import write_mxfp4_indexer_cache


@pytest.mark.skipif(not is_950(), reason="requires Ascend 950")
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


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_write_mxfp4_indexer_cache_preserves_skipped_bytes_at_stride_two():
    # RFC #27461 §2: encode 128 values into 64 data bytes and 4 scale bytes at stride 2.
    sentinel = 0xA5
    device = "npu"
    x = torch.arange(1, 129, dtype=torch.bfloat16, device=device).view(1, 128) / 16.0
    slots = torch.tensor([[0, 0]], dtype=torch.int32, device=device)

    data_backing = torch.full((1, 8, 1, 128), sentinel, dtype=torch.uint8, device=device)
    scale_backing = torch.full((1, 8, 1, 8), sentinel, dtype=torch.uint8, device=device)
    data_packed = torch.zeros((1, 8, 1, 64), dtype=torch.uint8, device=device)
    scale_packed = torch.zeros((1, 8, 1, 4), dtype=torch.uint8, device=device)

    write_mxfp4_indexer_cache(x, slots, data_backing[..., ::2], scale_backing[..., ::2])
    write_mxfp4_indexer_cache(x, slots, data_packed, scale_packed)

    assert (data_backing[0, 0, 0, 1::2].cpu() == sentinel).all()
    assert (scale_backing[0, 0, 0, 1::2].cpu() == sentinel).all()
    assert torch.equal(data_backing[0, 0, 0, ::2].cpu(), data_packed[0, 0, 0].cpu())
    assert torch.equal(scale_backing[0, 0, 0, ::2].cpu(), scale_packed[0, 0, 0].cpu())
