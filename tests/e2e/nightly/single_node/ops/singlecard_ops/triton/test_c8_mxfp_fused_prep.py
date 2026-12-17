# SPDX-License-Identifier: Apache-2.0
"""NPU byte-parity gate for the opt-in C8 MXFP8 preparation draft."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.attention.attention_c8_mxfp import (
    mxfp_k_scale_slot_index,
    mxfp_packet_section_sizes,
    mxfp_paged_cache_views,
    scatter_mxfp_k_scale_cache,
    scatter_mxfp_pa_nz_kv_cache,
)
from vllm_ascend.ops.triton.c8_mxfp_fused_prep import can_fuse_c8_mxfp_prep, fused_c8_mxfp_prep


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend 950 NPU")
@pytest.mark.parametrize("tokens", [3, 12, 17, 48, 128])
@pytest.mark.parametrize("first_slot", [512, 1019])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("q_scale_n2tgd", [False, True])
def test_fused_prep_matches_cann_bytes(tokens: int, first_slot: int, padded: bool, q_scale_n2tgd: bool):
    torch.manual_seed(25878)
    q = torch.randn((tokens, 16, 256), dtype=torch.bfloat16, device="npu")
    k = torch.randn((tokens, 2, 256), dtype=torch.bfloat16, device="npu")
    v = torch.randn((tokens, 2, 256), dtype=torch.bfloat16, device="npu")
    q[0].zero_()
    k[0].zero_()
    v[0].zero_()
    v_recip = torch.exp2(torch.randint(-3, 4, (512,), device="npu").float()).to(torch.bfloat16)
    slots = torch.arange(first_slot, first_slot + tokens, dtype=torch.int64, device="npu")
    if padded:
        slots[-1] = -1
    metadata = SimpleNamespace(num_actual_tokens=tokens, slot_mapping=slots)
    pitch = sum(mxfp_packet_section_sizes(2, 512, 256, 256))
    num_blocks = 4
    initial = torch.full((num_blocks * pitch,), 31, dtype=torch.int8, device="npu")
    ref_raw, fused_raw = initial.clone(), initial.clone()
    ref_cache = mxfp_paged_cache_views(ref_raw, num_blocks, 2, 256, 256, 512)
    fused_cache = mxfp_paged_cache_views(fused_raw, num_blocks, 2, 256, 256, 512)
    assert can_fuse_c8_mxfp_prep(q, k, v, v_recip, fused_cache, metadata)

    q_ref, q_scale_ref = torch_npu.npu_dynamic_mx_quant(q, dst_type=torch.float8_e4m3fn)
    k_ref, k_scale_ref = torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn)
    v_ref = torch_npu.npu_quantize(v.view(tokens, -1), v_recip, None, torch.float8_e4m3fn, -1, False)
    scatter_mxfp_pa_nz_kv_cache(k_ref, v_ref.view_as(k_ref), ref_cache[0], ref_cache[1], slots)
    scatter_mxfp_k_scale_cache(
        k_scale_ref.view(torch.uint8), ref_cache[2], mxfp_k_scale_slot_index(slots, 512)
    )
    q_fused, q_scale_fused = fused_c8_mxfp_prep(
        q, k, v, v_recip, fused_cache, metadata, q_scale_n2tgd=q_scale_n2tgd
    )
    torch.npu.synchronize()

    assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
    q_scale_expected = q_scale_ref.view(torch.uint8)
    if q_scale_n2tgd:
        q_scale_expected = q_scale_expected.reshape(tokens, 2, 8, 4, 2).permute(1, 0, 2, 3, 4).contiguous()
    assert torch.equal(q_scale_fused.view(torch.uint8), q_scale_expected)
    assert torch.equal(fused_raw, ref_raw)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend 950 NPU")
def test_fused_prep_query_only_keeps_cache_unchanged():
    tokens = 12
    query = torch.randn((tokens, 16, 256), dtype=torch.bfloat16, device="npu")
    pitch = sum(mxfp_packet_section_sizes(2, 512, 256, 256))
    raw = torch.full((4 * pitch,), 31, dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw, 4, 2, 256, 256, 512)
    metadata = SimpleNamespace(num_actual_tokens=tokens, slot_mapping=None)
    assert can_fuse_c8_mxfp_prep(query, None, None, None, cache, metadata)

    q_ref, scale_ref = torch_npu.npu_dynamic_mx_quant(query, dst_type=torch.float8_e4m3fn)
    q_fused, scale_fused = fused_c8_mxfp_prep(query, None, None, None, cache, metadata)
    torch.npu.synchronize()

    expected_scale = scale_ref.view(torch.uint8).reshape(tokens, 2, 8, 4, 2).permute(1, 0, 2, 3, 4)
    assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(scale_fused.view(torch.uint8), expected_scale)
    assert torch.all(raw == 31)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend 950 NPU")
def test_fused_prep_graph_replay_reads_new_inputs():
    tokens = 12
    pitch = sum(mxfp_packet_section_sizes(2, 512, 256, 256))
    query = torch.zeros((tokens, 16, 256), dtype=torch.bfloat16, device="npu")
    key = torch.zeros((tokens, 2, 256), dtype=torch.bfloat16, device="npu")
    value = torch.zeros((tokens, 2, 256), dtype=torch.bfloat16, device="npu")
    v_recip = torch.ones((512,), dtype=torch.bfloat16, device="npu")
    slots = torch.arange(512, 512 + tokens, dtype=torch.int64, device="npu")
    metadata = SimpleNamespace(num_actual_tokens=tokens, slot_mapping=slots)
    raw = torch.full((4 * pitch,), 31, dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw, 4, 2, 256, 256, 512)

    # Compile before capture; replay must use the same buffers with new contents.
    fused_c8_mxfp_prep(query, key, value, v_recip, cache, metadata)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        q_fused, scale_fused = fused_c8_mxfp_prep(query, key, value, v_recip, cache, metadata)

    for seed, first_slot in ((10, 512), (20, 1019)):
        torch.manual_seed(seed)
        query.copy_(torch.randn_like(query))
        key.copy_(torch.randn_like(key))
        value.copy_(torch.randn_like(value))
        slots.copy_(torch.arange(first_slot, first_slot + tokens, device="npu"))
        raw.fill_(31)
        graph.replay()

        ref_raw = torch.full_like(raw, 31)
        ref_cache = mxfp_paged_cache_views(ref_raw, 4, 2, 256, 256, 512)
        q_ref, q_scale_ref = torch_npu.npu_dynamic_mx_quant(query, dst_type=torch.float8_e4m3fn)
        k_ref, k_scale_ref = torch_npu.npu_dynamic_mx_quant(key, dst_type=torch.float8_e4m3fn)
        v_ref = torch_npu.npu_quantize(value.view(tokens, -1), v_recip, None, torch.float8_e4m3fn, -1, False)
        scatter_mxfp_pa_nz_kv_cache(k_ref, v_ref.view_as(k_ref), ref_cache[0], ref_cache[1], slots)
        scatter_mxfp_k_scale_cache(
            k_scale_ref.view(torch.uint8), ref_cache[2], mxfp_k_scale_slot_index(slots, 512)
        )
        torch.npu.synchronize()

        expected_scale = q_scale_ref.view(torch.uint8).reshape(tokens, 2, 8, 4, 2).permute(1, 0, 2, 3, 4)
        assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(scale_fused.view(torch.uint8), expected_scale)
        assert torch.equal(raw, ref_raw)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend 950 NPU")
def test_fused_prep_int32_slots_beyond_two_gib_cache_offset():
    """The runner supplies int32 slots even when a page's byte offset exceeds 2 GiB."""
    tokens = 2
    block = 4100
    num_blocks = block + 2
    pitch = sum(mxfp_packet_section_sizes(2, 512, 256, 256))
    assert block * pitch > 2**31
    q = torch.randn((tokens, 16, 256), dtype=torch.bfloat16, device="npu")
    k = torch.randn((tokens, 2, 256), dtype=torch.bfloat16, device="npu")
    v = torch.randn((tokens, 2, 256), dtype=torch.bfloat16, device="npu")
    v_recip = torch.ones((512,), dtype=torch.bfloat16, device="npu")
    slots = torch.tensor([block * 512 + 4, block * 512 + 5], dtype=torch.int32, device="npu")
    metadata = SimpleNamespace(num_actual_tokens=tokens, slot_mapping=slots)
    raw = torch.empty((num_blocks * pitch,), dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw, num_blocks, 2, 256, 256, 512)
    target_page = raw[block * pitch : (block + 1) * pitch]
    target_page.fill_(31)
    assert can_fuse_c8_mxfp_prep(q, k, v, v_recip, cache, metadata)

    k_ref, k_scale_ref = torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn)
    v_ref = torch_npu.npu_quantize(v.view(tokens, -1), v_recip, None, torch.float8_e4m3fn, -1, False)
    scatter_mxfp_pa_nz_kv_cache(k_ref, v_ref.view_as(k_ref), cache[0], cache[1], slots)
    scatter_mxfp_k_scale_cache(k_scale_ref.view(torch.uint8), cache[2], mxfp_k_scale_slot_index(slots, 512))
    expected_page = target_page.clone()

    target_page.fill_(31)
    fused_c8_mxfp_prep(q, k, v, v_recip, cache, metadata)
    torch.npu.synchronize()
    assert torch.equal(target_page, expected_page)
