# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.ops.triton.dcp import dcp_a2a


@pytest.mark.parametrize(
    "dtype,scatter_dim,head_dim,feature_stride,is_a5,expect_ascendc",
    [
        (torch.bfloat16, 1, 512, 1, False, True),
        (torch.bfloat16, 1, 1024, 1, False, True),
        (torch.bfloat16, 1, 512, 1, True, False),
        (torch.bfloat16, 0, 512, 1, False, False),
        (torch.float16, 1, 512, 1, False, False),
        (torch.float32, 1, 512, 1, False, False),
        (torch.bfloat16, 1, 1040, 1, False, False),
        (torch.bfloat16, 1, 520, 1, False, False),
        (torch.bfloat16, 1, 512, 2, False, False),
    ],
)
def test_ascendc_pack_dispatch_and_guards(
    monkeypatch, dtype, scatter_dim, head_dim, feature_stride, is_a5, expect_ascendc
):
    monkeypatch.setattr(dcp_a2a, "is_950", lambda: is_a5)
    fake_op = Mock(
        side_effect=lambda out, lse, dcp, s, m: torch.empty(
            (dcp, out.shape[1] // dcp, out.shape[0], out.shape[2] + 4), dtype=out.dtype, device=out.device
        )
    )
    fake_ns = SimpleNamespace(dcp_pack_output_lse=fake_op)
    monkeypatch.setattr(torch.ops, "_C_ascend", fake_ns, raising=False)
    triton_launch = Mock()
    monkeypatch.setattr(dcp_a2a, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(dcp_a2a, "get_vectorcore_num", lambda: 48)
    monkeypatch.setattr(dcp_a2a, "_launch_pack_dcp_output_lse", triton_launch)
    with FakeTensorMode():
        out = torch.empty_strided(
            (4, 16, head_dim),
            (16 * head_dim * feature_stride, head_dim * feature_stride, feature_stride),
            dtype=dtype,
            device="npu:0",
        )
        lse = torch.empty(4, 16, 1, dtype=torch.float32, device="npu:0")
        send = dcp_a2a.pack_dcp_output_lse(out, lse, 2, scatter_dim)
    assert fake_op.call_count == int(expect_ascendc)
    assert triton_launch.call_count == int(not expect_ascendc)
    assert send.shape[0] == 2
