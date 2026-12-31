# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.attention import pack_c8_li_rows
from vllm_ascend.models.hy_v4_flash.hy4_keypool import _has_dynamic_pki_schedule

pytestmark = pytest.mark.skipif(not is_950(), reason="HY4 FlashInfer pooling kernels require A5")


@pytest.fixture(scope="module", autouse=True)
def require_flashinfer_hy4():
    pytest.importorskip("flashinfer.hy_v4", reason="Install FlashInfer-Ascend A5 with HY4 operators")
    if torch.npu.get_device_properties(0).cube_core_num < 32 and not _has_dynamic_pki_schedule():
        pytest.skip("Native PKI on fewer than 32 Cube cores requires FlashInfer dynamic scheduling")


@pytest.mark.parametrize(
    "batch,queries,history",
    [(9, q, 8192) for q in (1, 7, 8)] + [(16, 6, 131072), (17, 6, 133120), (32, 6, 131072)],
)
@torch.inference_mode()
def test_full_decode_pool_matches_eight_request_tiles(batch, queries, history):
    from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import select_pages

    torch.manual_seed(1024)
    device = "npu"
    block = 512
    columns = (history + block - 1) // block
    pages = 24
    tables = torch.randint(pages, (batch, columns), dtype=torch.int32, device=device)
    tables[:, :1] = 1
    vals = torch.randn(pages, block // 4, 1, 128, dtype=torch.bfloat16, device=device)
    k, ks = pack_c8_li_rows(vals)
    q = torch.randn(batch, queries, 16, 128, dtype=torch.bfloat16, device=device)
    w = torch.randn(batch, queries, 16, device=device)
    w[-1] = 0
    lens = history - torch.arange(batch, device=device)
    lens[:3] = torch.tensor([0, 2047, 2057], device=device)
    v = (lens[:, None] - queries + torch.arange(queries, device=device)).clamp_min(-1)
    v[4, -1] = -1

    def native(sl, out=None):
        return select_pages(
            q[sl].flatten(0, 1),
            w[sl].flatten(0, 1),
            k,
            tables[sl],
            v[sl],
            columns * (block // 4),
            scales=ks,
            use_pki=True,
            pki_out=out,
        )

    ref = torch.cat([native(slice(i, min(i + 8, batch))) for i in range(0, batch, 8)])
    snapshot = torch.full((batch, queries, 2048), -2, device=device, dtype=torch.int32)
    assert native(slice(None), snapshot).data_ptr() == snapshot.data_ptr()
    assert torch.equal(snapshot, ref)
    # Compare padded rows with an independent sentinel, including an all-padded request.
    expected_padding = torch.full_like(snapshot[v < 0], -1)
    assert torch.equal(snapshot[v < 0], expected_padding)


@pytest.mark.parametrize("block", [64, 512])
@pytest.mark.parametrize("queries,history", [(1, 4099), (6, 4097), (8, 4097)])
@torch.inference_mode()
def test_pki_replay_refreshes_reassigned_fp8_history(block, queries, history):
    """Replay admission refresh, tail writes and PKI together after physical page reuse."""
    from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import (
        copy_pool_keys,
        copy_pool_keys_batched,
        refresh_pages,
        seed_history,
    )
    from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import prepare_paged_indexpool_selection, select_pages

    torch.manual_seed(27484)
    batch = 16
    ratio, width = 4, 128
    groups = (history + queries) // ratio
    columns = (history + queries + block - 1) // block
    physical = batch * columns
    device = "npu"
    tables = torch.arange(physical, dtype=torch.int32, device=device).view(batch, columns)
    lengths = torch.full((batch,), history + queries, dtype=torch.int64, device=device)
    flags = torch.zeros(batch, dtype=torch.int32, device=device)
    cache = torch.zeros((physical * block, 1000), dtype=torch.uint8, device=device)
    old_keys = torch.randn((batch, groups, width), dtype=torch.bfloat16, device=device)
    initial = torch.zeros((physical, block // ratio, 1, width), dtype=torch.bfloat16, device=device)
    pages, scales = pack_c8_li_rows(initial)
    for request in range(batch):
        copy_pool_keys(cache, tables[request], old_keys[request], 0, block, ratio, write=True)
        refresh_pages(cache, pages, tables[request], block, history + queries, scales=scales, ratio=ratio)

    q = torch.randn((batch * queries, 16, width), dtype=torch.bfloat16, device=device)
    weights = torch.randn((batch * queries, 16), device=device)
    visible = lengths[:, None] - queries + torch.arange(queries, device=device)
    first = (lengths - queries) // ratio
    end = lengths // ratio
    tail_start = history // ratio
    tail_groups = (queries + ratio - 1) // ratio
    tail_keys = torch.zeros((batch, tail_groups, width), dtype=torch.bfloat16, device=device)
    tail_keys[:, : groups - tail_start].copy_(old_keys[:, tail_start:])
    snapshot = torch.full((batch, queries, 2048), -2, dtype=torch.int32, device=device)
    selection_state = prepare_paged_indexpool_selection(
        visible, columns * (block // ratio), quantized=True, use_pki=True
    )

    def candidates(data, row_scales, out=None):
        return select_pages(
            q,
            weights,
            data,
            tables,
            visible,
            columns * (block // ratio),
            scales=row_scales,
            selection_state=selection_state,
            use_pki=True,
            pki_out=out,
        )

    def decode_step():
        seed_history(cache, pages, tables, lengths, flags, block, queries, ratio, scales=scales)
        copy_pool_keys_batched(cache, tables, tail_keys, first, end, block, ratio, pages, scales)
        return candidates(pages, scales, snapshot)

    assert decode_step().data_ptr() == snapshot.data_ptr()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        decode_step()

    # Two cold requests are assigned one another's physical pages. The raw
    # transferable BF16 history is updated, but the FP8 sidecar is still old.
    tables[:2].copy_(tables[:2].flip(0))
    flags[:2].fill_(1)
    new_keys = torch.randn((2, groups, width), dtype=torch.bfloat16, device=device) * 4
    tail_keys[:2, : groups - tail_start].copy_(new_keys[:, tail_start:])
    for request in range(2):
        copy_pool_keys(cache, tables[request], new_keys[request], 0, block, ratio, write=True)

    reference_pages = pages.view(torch.uint8).clone().view(pages.dtype)
    reference_scales = scales.clone()
    for request in range(2):
        refresh_pages(
            cache, reference_pages, tables[request], block, history + queries, scales=reference_scales, ratio=ratio
        )

    stale = candidates(pages, scales)
    expected = candidates(reference_pages, reference_scales)
    assert not torch.equal(stale[:2], expected[:2])
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(pages.view(torch.uint8), reference_pages.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(scales, reference_scales, rtol=0, atol=0)
    assert torch.equal(snapshot, expected)
    flags.zero_()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(snapshot, expected)
