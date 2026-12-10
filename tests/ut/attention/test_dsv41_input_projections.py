# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import input_projections


def test_pack_qkv_preserves_projection_order_and_e8m0_bytes():
    in_width = input_projections.QKV_INPUT_WIDTH
    group = input_projections.MX_GROUP_SIZE

    def projection(width, marker):
        scales = torch.arange(width // group, dtype=torch.uint8) + marker
        return SimpleNamespace(
            weight=torch.full((width, in_width), marker, dtype=torch.uint8).view(torch.float8_e4m3fn),
            weight_scale=scales[:, None].expand(-1, in_width // group).contiguous(),
            bias=None,
        )

    qa = projection(input_projections.Q_A_WIDTH, 17)
    kv = projection(input_projections.SWA_KV_WIDTH, 91)
    packed, scale = input_projections.pack_qkv_weights(qa, kv)
    assert scale.stride(0) == 1
    raw = scale.contiguous().view(torch.uint8)
    start = input_projections.Q_A_WIDTH
    assert int(packed.view(torch.uint8)[0, 0]) == 17
    assert int(packed.view(torch.uint8)[start, 0]) == 91
    torch.testing.assert_close(raw[:start], qa.weight_scale.repeat_interleave(group, dim=0))
    torch.testing.assert_close(raw[start:], kv.weight_scale.repeat_interleave(group, dim=0))


def test_c2_fake_projection_uses_fp32_accumulation_output():
    with torch._subclasses.fake_tensor.FakeTensorMode():
        x = torch.empty((128, 5120), dtype=torch.bfloat16)
        weight = torch.empty((1024, 5120), dtype=torch.bfloat16)
        result = input_projections.c2_project(x, weight)
    assert result.dtype == torch.float32 and result.shape == (128, 1024)


def test_c2_projection_propagates_the_native_failure(monkeypatch):
    native = Mock()
    native.bf16_gemm_nt.side_effect = RuntimeError("native cache miss")
    monkeypatch.setattr(input_projections, "load_deepgemm", lambda: native)
    x = torch.empty((2, 5120), dtype=torch.bfloat16)
    weight = torch.empty((1024, 5120), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="native cache miss"):
        input_projections.c2_project(x, weight)
