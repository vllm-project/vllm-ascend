# SPDX-License-Identifier: Apache-2.0
"""Compare tiled C8 prefill with the existing direct-gather kernel."""

from types import SimpleNamespace

import pytest
import torch
import vllm.forward_context as fc

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import triton_split_qkv_rmsnorm_mrope
from vllm_ascend.ops.triton.linearnorm.tiled_mrope import try_tiled_qkv
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="C8 prefill on Ascend 950")
@pytest.mark.parametrize(
    "hq,hk,n,axes",
    [(4, 1, 20480, 3), (4, 1, 13312, 1), (4, 1, 1025, 3), (4, 1, 1024, 3), (8, 1, 2049, 3), (8, 2, 4096, 3)],
)
def test_tiled_rotary_rows(monkeypatch, hq, hk, n, axes):
    init_device_properties_triton()
    ctx = SimpleNamespace()
    monkeypatch.setattr(fc, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    x = torch.randn(n, 512 * (hq + hk), device="npu", dtype=torch.bfloat16)
    qw = torch.randn(256, device=x.device, dtype=x.dtype)
    kw = torch.randn_like(qw)
    cache = torch.randn(262144, 64, device=x.device, dtype=x.dtype)
    pos = torch.randint(-100, 262344, (3, n + 11), device=x.device, dtype=torch.int64 if axes == 3 else torch.int32)[
        :, :n
    ]
    if axes == 1:
        pos = pos[0]
    sections = [11, 11, 10]
    ref = triton_split_qkv_rmsnorm_mrope(
        x, qw, kw, cache, hq, hk, 256, 1e-6, sections, True, 64, has_gate=True, positions=pos
    )
    for i in range(2):
        result = try_tiled_qkv(x, qw, kw, pos, cache, hq, hk, 1e-6, sections)
        assert result is not None
        for got, expected in zip(result, ref):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        if i == 0:
            table = ctx._qwen_c8_rotary_rows[3]
        else:
            assert ctx._qwen_c8_rotary_rows[3] is table
    assert try_tiled_qkv(x[:1], qw, kw, pos[..., :1], cache, hq, hk, 1e-6, sections) is None
