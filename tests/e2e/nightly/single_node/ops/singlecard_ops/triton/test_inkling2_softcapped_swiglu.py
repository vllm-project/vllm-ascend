# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.activation.inkling2_softcapped_swiglu import inkling2_softcapped_swiglu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def _reference_softcapped_swiglu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    y = gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate)
    return y * up_cap * torch.tanh(up / up_cap) * gamma.float().unsqueeze(-1)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("num_rows", "intermediate_size", "dtype"),
    [
        (8, 1152, torch.bfloat16),  # BS=1, top_k=8, TP=1
        (64, 1152, torch.bfloat16),  # BS=8 (DSpark K=7 verify), TP=1
        (512, 1152, torch.bfloat16),  # BS=64, TP=1
        (4096, 1152, torch.bfloat16),  # BS=512 prefill, TP=1
        (32, 576, torch.bfloat16),  # TP=2
        (32, 288, torch.bfloat16),  # TP=4
        (32, 144, torch.bfloat16),  # TP=8 (unaligned INT8 row width)
        (17, 1152, torch.float16),  # Prime/odd row count
        (16, 2560, torch.bfloat16),  # N > 2048: multi-tile Triton (need_quant=False) & fallback (need_quant=True)
    ],
)
@torch.inference_mode()
def test_inkling2_softcapped_swiglu_triton_correctness(num_rows, intermediate_size, dtype):
    init_device_properties_triton()
    torch.manual_seed(0)
    gate_cap, up_cap = 4.0, 25.0
    x = torch.randn((num_rows, 2 * intermediate_size), dtype=dtype, device="npu") * 3.0
    gamma = torch.rand((num_rows,), dtype=torch.float32, device="npu") * 8.0

    ref_fp32 = _reference_softcapped_swiglu(x, gamma, gate_cap, up_cap)

    out, scale = inkling2_softcapped_swiglu(x, gamma, gate_cap, up_cap, need_quant=False)
    assert scale is None
    assert out.shape == (num_rows, intermediate_size)
    assert out.dtype == dtype
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (5e-3, 5e-3)
    torch.testing.assert_close(out, ref_fp32.to(dtype), rtol=rtol, atol=atol)

    out_q, out_s = inkling2_softcapped_swiglu(x, gamma, gate_cap, up_cap, need_quant=True)
    assert out_q.shape == (num_rows, intermediate_size)
    assert out_q.dtype == torch.int8
    assert out_s is not None and out_s.shape == (num_rows,) and out_s.dtype == torch.float32

    ref_scale = (ref_fp32.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
    ref_q_f = ref_fp32 / ref_scale.unsqueeze(-1)
    ref_q = torch.where(ref_q_f >= 0.0, torch.floor(ref_q_f + 0.5), -torch.floor(-ref_q_f + 0.5))
    ref_q = ref_q.clamp(-127.0, 127.0).to(torch.int8)

    torch.testing.assert_close(out_s, ref_scale, rtol=1e-3, atol=1e-5)
    assert int((out_q.to(torch.int16) - ref_q.to(torch.int16)).abs().max().item()) <= 1


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_inkling2_softcapped_swiglu_edges_and_non_contiguous():
    init_device_properties_triton()
    gate_cap, up_cap = 4.0, 25.0

    # Empty batch (M=0)
    empty_x = torch.empty((0, 2304), dtype=torch.bfloat16, device="npu")
    empty_g = torch.empty((0,), dtype=torch.float32, device="npu")
    out_e, s_e = inkling2_softcapped_swiglu(empty_x, empty_g, gate_cap, up_cap, need_quant=True)
    assert out_e.shape == (0, 1152) and out_e.dtype == torch.int8
    assert s_e is not None and s_e.shape == (0,)

    # Zero row + extreme saturation (+-100) without NaN/Inf
    x_edge = torch.zeros((9, 2304), dtype=torch.bfloat16, device="npu")
    x_edge[1, :1152] = 100.0
    x_edge[1, 1152:] = -100.0
    g_edge = torch.ones((9,), dtype=torch.float32, device="npu")
    out_q, out_s = inkling2_softcapped_swiglu(x_edge, g_edge, gate_cap, up_cap, need_quant=True)
    assert torch.isfinite(out_s).all()
    assert (out_q[0] == 0).all()
    assert (out_q[1] == -127).all()

    # Non-contiguous strided view
    base = torch.randn((16, 4608), dtype=torch.bfloat16, device="npu")
    x_strided = base[:, ::2]
    assert not x_strided.is_contiguous()
    gamma = torch.rand((16,), dtype=torch.float32, device="npu")
    out_nc, _ = inkling2_softcapped_swiglu(x_strided, gamma, gate_cap, up_cap, need_quant=False)
    ref_nc = _reference_softcapped_swiglu(x_strided, gamma, gate_cap, up_cap).to(torch.bfloat16)
    torch.testing.assert_close(out_nc, ref_nc, rtol=2e-2, atol=2e-2)
