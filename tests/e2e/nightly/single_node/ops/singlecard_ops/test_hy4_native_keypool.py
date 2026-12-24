# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.attention import pack_c8_li_rows, prepare_tail, select_many_c8
from vllm_ascend.models.hy_v4_flash.hy4_keypool import pool_complete_groups, pool_key_indices

pytestmark = pytest.mark.skipif(not is_950(), reason="HY4 FlashInfer pooling kernels require A5")


@pytest.fixture(scope="module", autouse=True)
def require_flashinfer_hy4():
    pytest.importorskip("flashinfer.hy_v4", reason="Install FlashInfer-Ascend A5 with HY4 operators")


@pytest.mark.parametrize("groups", [128, 512, 1024])
@torch.inference_mode()
def test_flashinfer_keypool_matches_fp32_reference(groups):
    torch.manual_seed(1024)
    raw = torch.randn(groups, 4, 128, device="npu", dtype=torch.bfloat16)
    wk = torch.randn(128, 128, device="npu") * 0.02
    gate = torch.randn_like(wk) * 0.02
    ape = torch.randn(4, 128, device="npu") * 0.1
    values = torch.nn.functional.linear(raw.float(), wk)
    weights = (torch.nn.functional.linear(raw.float(), gate) + ape).softmax(dim=1)
    expected = (values * weights).sum(dim=1)
    torch.testing.assert_close(pool_complete_groups(raw, wk, gate, ape), expected, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("groups", [16, 32])
@torch.inference_mode()
def test_decode_keypool_norm_rope(groups):
    torch.manual_seed(161)
    raw = torch.randn(groups, 4, 128, dtype=torch.bfloat16)
    wk, gate = torch.randn(2, 128, 128) * 0.02
    ape = torch.randn(4, 128) * 0.1
    gamma = torch.rand(128)
    phase = torch.randn(groups, 32)
    cos, sin = phase.cos(), phase.sin()

    def pool(rows, cosine, sine):
        return pool_complete_groups(
            rows.npu(), wk.npu(), gate.npu(), ape.npu(), gamma=gamma.npu(), rope=(cosine.npu(), sine.npu())
        )

    actual = pool(raw, cos, sin)
    if groups == 32:
        serial = torch.cat([pool(*chunk) for chunk in zip(raw.split(16), cos.split(16), sin.split(16))])
        assert torch.equal(actual, serial)
    # The fused kernel rounds to BF16 only after rotating the last 64 channels.
    weights = (raw.double() @ gate.double().T + ape).softmax(dim=1)
    pooled = ((raw.double() @ wk.double().T) * weights).sum(dim=1)
    normalized = pooled * (pooled.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt() * gamma
    even, odd = normalized[:, 64::2], normalized[:, 65::2]
    expected = torch.cat((normalized[:, :64], even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu().double(), expected, rtol=0.008, atol=1e-5)


@pytest.mark.parametrize("rows,visible", [(1, 2048), (11, 133129), (15, 133140), (17, 133121), (603, 133140)])
@torch.inference_mode()
def test_flashinfer_pki_matches_qli(rows, visible):
    torch.manual_seed(1024)
    query = torch.randn(rows, 16, 128, device="npu", dtype=torch.bfloat16)
    key = torch.randn(visible // 4, 128, device="npu", dtype=torch.bfloat16)
    weights = torch.randn(rows, 16, device="npu")
    packed_key = pack_c8_li_rows(key)
    actual = pool_key_indices(pack_c8_li_rows(query), weights, packed_key, visible, 4, 2048)
    positions = torch.arange(visible - rows, visible, device=query.device)
    expected = select_many_c8(
        query,
        weights,
        packed_key,
        visible - rows + 16,
        tail=prepare_tail(positions, 4),
        ratio=4,
        budget=511,
    )
    # Order is not relevant to the candidate-set comparison.
    torch.testing.assert_close(actual.sort(dim=-1).values, expected.sort(dim=-1).values, rtol=0, atol=0)
    assert ((actual == -1) | ((actual >= 0) & (actual <= positions[:, None]))).all().item()


@pytest.mark.parametrize("batch,queries,history", [(9, 1, 8192), (16, 6, 131072), (17, 6, 133120), (32, 6, 131072)])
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
@pytest.mark.parametrize("queries,history", [(1, 4099), (6, 4097)])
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
