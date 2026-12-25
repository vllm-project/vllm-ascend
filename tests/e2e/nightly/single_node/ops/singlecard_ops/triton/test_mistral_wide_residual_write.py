# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.device_config import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="Mistral 5 wide residual writes target Ascend 950")


@pytest.mark.parametrize("rows,width", [(63, 3072), (64, 3072), (65, 5632), (2048, 3072), (1920, 5632)])
def test_mistral_wide_residual_write(rows, width):
    from vllm_ascend.models.mistral5.residual_write import AscendWideResidualConnection, WideResidualConnection
    from vllm_ascend.ops.triton.mistral import wide_residual

    torch.manual_seed(42)
    layer = AscendWideResidualConnection(3, 0.1).npu()
    with torch.no_grad():
        layer.write_logit.copy_(torch.tensor([-3.5, 0.25, 1.25], device="npu"))
        layer.retention_logit.copy_(torch.tensor([-1.1, 0.37, 1.8], device="npu"))
        streams = torch.randn(rows, 3 * width, device="npu", dtype=torch.bfloat16)
        update = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)
        expected = WideResidualConnection.write(layer, streams, update)
        with patch.object(wide_residual, "wide_residual_write", wraps=wide_residual.wide_residual_write) as op:
            result = layer.write(streams, update)
        assert op.call_count == int(rows >= 64)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
