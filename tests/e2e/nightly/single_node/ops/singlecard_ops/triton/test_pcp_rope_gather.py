# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.pcp_rope_gather import gather_pcp_rope
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.mark.skipif(not HAS_TRITON, reason="requires Triton on Ascend")
@pytest.mark.parametrize(
    "num_tokens, contiguous, expected_gathers",
    [(0, True, 0), (1023, True, 2), (1024, True, 0), (1025, False, 0), (16384, False, 0)],
)
def test_pcp_rope_gather(num_tokens, contiguous, expected_gathers):
    init_device_properties_triton()
    num_positions = 16384
    width = 64
    tables = torch.randn((num_positions, 2, 1, 1, width), dtype=torch.bfloat16, device="npu")
    full_cos, full_sin = tables.unbind(dim=1)
    if contiguous:
        full_cos, full_sin = full_cos.contiguous(), full_sin.contiguous()

    # Cover reordered positions, the last row, and repeated zero padding.
    positions = (num_positions - 1 - torch.arange(num_tokens, dtype=torch.int64)) % num_positions
    positions[-2:] = 0
    positions = positions.npu()
    indices = positions.view(-1, 1, 1, 1).expand(num_tokens, 1, 1, width)
    expected_cos = torch.gather(full_cos, 0, indices)
    expected_sin = torch.gather(full_sin, 0, indices)

    shape = (num_tokens + 1, 1, 1, width)
    cos_storage = full_cos.new_full(shape, float("nan"))
    sin_storage = full_sin.new_full(shape, float("nan"))
    with patch.object(torch, "gather", wraps=torch.gather) as gather:
        gather_pcp_rope(positions, full_cos, full_sin, cos_storage[:num_tokens], sin_storage[:num_tokens])
        assert gather.call_count == expected_gathers

    for storage, expected in ((cos_storage, expected_cos), (sin_storage, expected_sin)):
        result = storage.cpu()
        torch.testing.assert_close(result[:num_tokens], expected.cpu(), atol=0, rtol=0)
        assert result[num_tokens:].isnan().all()
