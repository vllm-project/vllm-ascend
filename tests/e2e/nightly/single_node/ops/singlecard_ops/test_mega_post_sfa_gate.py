# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.fixture(scope="module", autouse=True)
def load_custom_ops():
    assert enable_custom_op(), "Failed to load vLLM-Ascend native operators"


@pytest.mark.parametrize("tokens,gate_capacity,out_capacity,chunk", [(5, 8, 12, 1536), (3, 5, 7, 130), (0, 4, 8, 128)])
def test_mega_post_sfa_gate(tokens, gate_capacity, out_capacity, chunk):
    tp_size = 4
    generator = torch.Generator().manual_seed(7)
    attention = torch.randn((tokens, tp_size, chunk), generator=generator).to(torch.bfloat16)
    gate = torch.randn((tp_size, gate_capacity, chunk), generator=generator).to(torch.bfloat16)
    gate[:, tokens:] = torch.nan

    actual = torch.ops._C_ascend.mega_post_sfa_gate(
        attention.flatten(1).npu(), gate.npu(), tokens, tp_size, chunk, gate_capacity, out_capacity
    ).cpu()

    assert actual.shape == (tp_size * out_capacity * chunk,)
    actual = actual.view(tp_size, out_capacity, chunk)
    # Round the sigmoid to BF16 before multiplying, as in the unfused path.
    activated_gate = gate[:, :tokens].float().sigmoid().to(torch.bfloat16)
    expected = attention.transpose(0, 1) * activated_gate
    torch.testing.assert_close(actual[:, :tokens], expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(actual[:, tokens:], torch.zeros_like(actual[:, tokens:]), rtol=0, atol=0)
