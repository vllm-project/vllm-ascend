# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.mistral5.ops import clamped_relu2
from vllm_ascend.ops.triton.activation import clamped_relu2 as op

pytestmark = pytest.mark.skipif(not is_950(), reason="Fusion requires Ascend 950")


@pytest.mark.parametrize("routed", [False, True])
def test_finite_bf16_values(routed):
    values = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.bfloat16)
    x = values[values.isfinite()].npu()
    clamped = 16.0 * torch.tanh(x.float() / 16.0)
    expected = (clamped.bfloat16() if routed else clamped).relu().square().bfloat16()
    torch.testing.assert_close(op.fused_clamped_relu2(x, routed=routed), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows,width,routed", [(20480, 1024, True), (2048, 1024, False), (2048, 3072, False)])
def test_mistral5_dispatch(rows, width, routed):
    x = torch.randn((rows, width), device="npu", dtype=torch.bfloat16)
    clamped = 16.0 * torch.tanh(x.float() / 16.0)
    expected = (clamped.bfloat16() if routed else clamped).relu().square().bfloat16()
    with patch.object(op, "fused_clamped_relu2", wraps=op.fused_clamped_relu2) as fused:
        actual = clamped_relu2(x, 16.0, routed=routed)
        fused.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fallback():
    values = torch.randn((32, 1024), device="npu", dtype=torch.bfloat16)
    with patch.object(op, "fused_clamped_relu2") as fused:
        for x, limit in [
            (values, 8.0),
            (values.T, 16.0),
            (values[:1], 16.0),
            (values[:0], 16.0),
            (values.float(), 16.0),
        ]:
            expected = (limit * torch.tanh(x.float() / limit)).relu().square().to(x.dtype)
            torch.testing.assert_close(clamped_relu2(x, limit, routed=False), expected, rtol=0, atol=0)
        fused.assert_not_called()
