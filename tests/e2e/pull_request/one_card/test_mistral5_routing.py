# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.mistral5.ops import combine_tokens, route_tokens


@pytest.mark.skipif(not is_950(), reason="Native Mistral 5 routing targets Ascend 950")
@pytest.mark.parametrize("rows,width", [(63, 768), (64, 768), (2048, 1536)])
def test_mistral5_expert_dispatch(rows, width):
    torch.manual_seed(42)
    x = torch.randn(rows, width, dtype=torch.bfloat16, device="npu")
    # Leave some experts unused and include an entirely padded token.
    ids = torch.randn(rows, 400, device="npu").topk(10).indices.int()
    ids[-1] = -1
    scores = torch.rand(rows, 10, device="npu")
    scores[-1] = 0
    with patch.object(torch_npu, "npu_moe_init_routing_v2", wraps=torch_npu.npu_moe_init_routing_v2) as dispatch:
        grouped, order, ends = route_tokens(x, ids, 512)
    assert dispatch.call_count == int(rows >= 64)
    flat = ids.flatten().long().clamp_min(0)
    torch.testing.assert_close(order.sort().values, torch.arange(ids.numel(), device="npu"))
    torch.testing.assert_close(flat[order], flat.sort().values)
    torch.testing.assert_close(grouped, x[order // 10])
    counts = torch.bincount(flat.cpu(), minlength=512)
    torch.testing.assert_close(ends.cpu(), counts.cumsum(0))
    gains = torch.arange(512, device="npu").bfloat16()
    result = grouped * gains[flat[order], None]
    expected = x[:, None, :] * gains[flat].view(rows, 10, 1)
    expected = (expected.float() * scores.unsqueeze(-1)).sum(1).bfloat16()
    torch.testing.assert_close(combine_tokens(result, order, scores), expected, rtol=0, atol=0)
