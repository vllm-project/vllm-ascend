# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.fla.gdn_quant_ba import gdn_quant_ba, try_gdn_quant_ba


@pytest.mark.parametrize("tokens", [0, 1, 33, 4095, 4097, 8064, 8191, 8193])
def test_unvalidated_rows_keep_native_projections(tokens):
    # Dispatch must return before touching weights or launching a kernel.
    x = torch.empty((tokens, 4096), device="meta", dtype=torch.bfloat16)
    assert try_gdn_quant_ba(None, x) is None


@pytest.mark.parametrize("tokens", [0, 2, 17, 33, 4096, 8064, 8192])
def test_gdn_quant_ba(tokens):
    if not get_current_hardware_profile().supports(HardwareCapability.GDN_PROJECTION_OVERLAP):
        pytest.skip("Requires A3 projection overlap")
    gen = torch.Generator().manual_seed(111)
    weight = torch.randn(16, 4096, dtype=torch.bfloat16, generator=gen).npu()
    x = torch.randn(tokens, 4096, dtype=torch.bfloat16, generator=gen).npu()
    if tokens:
        x[0].zero_()
    q, scale, ba = gdn_quant_ba(x, weight)
    assert q.shape == x.shape and scale.shape == (tokens,) and ba.shape == (tokens, 16)
    if tokens:
        ref_q, ref_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        assert torch.equal(q, ref_q)
        assert torch.equal(scale, ref_scale)
        assert torch.equal(ba, torch.nn.functional.linear(x, weight))
