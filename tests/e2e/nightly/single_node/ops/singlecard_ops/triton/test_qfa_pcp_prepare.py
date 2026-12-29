# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the PCP writer on two independent local buffers before testing transport."""

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qfa_pcp_prepare import prepare_qfa_pcp


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.QFA_INT8_PCP2_IPC),
    reason="Requires the A3 PCP2 QFA writer",
)
@pytest.mark.parametrize("rows,actual,block", [(17, 0, 128), (29, 27, 2176), (7616, 7616, 2176)])
@pytest.mark.parametrize("kv_only", [True, False])
def test_receiver_specific_slots(rows, actual, block, kv_only):
    generator = torch.Generator().manual_seed(293)
    # Split projections retain the wider row stride. Distinct receivers have
    # different page mappings, including a non-aligned first page and a tail.
    q = torch.randn(actual, 32, 256, generator=generator, dtype=torch.bfloat16).npu()
    kv = torch.randn(rows, 4, 256, generator=generator, dtype=torch.bfloat16).npu()
    k, v = kv.chunk(2, dim=1)
    v_scale = torch.tensor([0.015625, 0.03125], device="npu", dtype=torch.float32)
    payload = block * 2 * 256
    end = payload + block * 2 * 4
    pitch = end + payload + 512
    pages = rows // block + 5
    cache = torch.full((2, pages, pitch), 53, dtype=torch.int8, device="npu")
    # Rank 1 writes its own cache first. Sender columns occupy the second half
    # of each receiver's row in the exchanged slot tensor.
    addresses = torch.tensor([cache[1].data_ptr(), cache[0].data_ptr()], dtype=torch.int64, device="npu")
    mapping = torch.full((2, 2, rows), -1, dtype=torch.int32)
    mapping[0, 1] = torch.arange(rows) + block
    mapping[1, 1] = torch.arange(rows) + 2 * block - 5
    mapping[1, 1, 10:14] = mapping[1, 1, 10:14].flip(0)
    mapping[:, 1, -2] = -1
    slots = mapping.npu()[:, 1, :]
    programs = (0, torch.npu.get_device_properties(k.device).vector_core_num) if kv_only else None
    q8, qs = prepare_qfa_pcp(q, k, v, v_scale, addresses, slots, 1, pages, block, pitch, programs=programs)
    if kv_only:
        assert q8 is None and qs is None
    elif actual:
        gold_q, gold_scale = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
        torch.testing.assert_close(q8.cpu(), gold_q.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(qs.cpu(), gold_scale.cpu().T, rtol=1e-6, atol=0)
    else:
        assert q8.shape == (0, 32, 256) and qs.shape == (32, 0)

    gold_k, gold_ks = torch_npu.npu_dynamic_quant(k.contiguous(), dst_type=torch.int8)
    gold_v = torch_npu.npu_quantize(v.contiguous(), v_scale, None, torch.int8, axis=1, div_mode=True)
    for receiver, result in enumerate(cache.cpu()):
        dest = mapping[receiver, 1].long()
        valid = dest >= 0
        page, pos = dest[valid] // block, dest[valid] % block
        for target, source in ((result[:, :payload], gold_k), (result[:, end : end + payload], gold_v)):
            view = target.view(pages, 2, 8, block, 32).permute(0, 3, 1, 2, 4)
            expected = torch.full_like(view, 53)
            expected[page, pos] = source.cpu()[valid].reshape(-1, 2, 8, 32)
            torch.testing.assert_close(view, expected, rtol=0, atol=0)
        scales = result[:, payload:end].view(torch.float32).view(pages, 2, block).transpose(1, 2)
        reference = (
            torch.full_like(result[:, payload:end], 53).view(torch.float32).view(pages, 2, block).transpose(1, 2)
        )
        reference[page, pos] = gold_ks.cpu()[valid]
        torch.testing.assert_close(scales, reference, rtol=1e-6, atol=0)
        assert (result[:, end + payload :] == 53).all()
