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
from vllm_ascend.ops.triton.c8_mxfp_fused_prep import fused_c8_mxfp_prep


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend 950 NPU")
@pytest.mark.parametrize("tokens", [3, 12, 17, 48])
@pytest.mark.parametrize("first_slot", [512, 1019])
@pytest.mark.parametrize("padded", [False, True])
def test_fused_prep_matches_cann_bytes(tokens: int, first_slot: int, padded: bool):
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

    q_ref, q_scale_ref = torch_npu.npu_dynamic_mx_quant(q, dst_type=torch.float8_e4m3fn)
    k_ref, k_scale_ref = torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn)
    v_ref = torch_npu.npu_quantize(v.view(tokens, -1), v_recip, None, torch.float8_e4m3fn, -1, False)
    scatter_mxfp_pa_nz_kv_cache(k_ref, v_ref.view_as(k_ref), ref_cache[0], ref_cache[1], slots)
    scatter_mxfp_k_scale_cache(
        k_scale_ref.view(torch.uint8), ref_cache[2], mxfp_k_scale_slot_index(slots, 512)
    )
    q_fused, q_scale_fused = fused_c8_mxfp_prep(q, k, v, v_recip, fused_cache, metadata)
    torch.npu.synchronize()

    assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
    q_scale_expected = (
        q_scale_ref.view(torch.uint8).reshape(tokens, 2, 8, 4, 2).permute(1, 0, 2, 3, 4).contiguous()
    )
    assert torch.equal(q_scale_fused.view(torch.uint8), q_scale_expected)
    assert torch.equal(fused_raw, ref_raw)
