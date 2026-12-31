# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.ops.triton.compressor.compressor_triton import (
    compressor_from_projected,
    write_pcp_ring_rows,
)

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)


@pytest.mark.parametrize("width", [128, 512])
@torch.inference_mode()
def test_pcp_chunks_share_ring_page(width):
    """A pair spanning PCP chunks reads gathered rows before the global tail write."""
    generator = torch.Generator().manual_seed(53)
    tokens, boundary = 101, 65
    kv = torch.randn(tokens, width, generator=generator)
    scores = torch.randn(tokens, width, generator=generator)
    rows = torch.cat((kv, scores), dim=1).npu()
    state = torch.randn(3, STATE_RING_ROWS, 2 * width, generator=generator)
    ring = state.npu()
    metadata = torch.tensor(
        [[0, boundary], [boundary, tokens - boundary], [0, 0], [0, boundary], [1, 1]],
        dtype=torch.int32,
        device="npu",
    )
    out = torch.empty(tokens, width, dtype=torch.bfloat16, device="npu")
    compressor_from_projected(
        kv.npu(),
        scores.npu(),
        ring,
        metadata,
        out,
        max_query_len=boundary,
        num_cores=8,
        prev_rows=rows,
        prev_row_indices=torch.tensor([-1, boundary - 1], dtype=torch.int64, device="npu"),
    )
    expected = torch.zeros(tokens, width, dtype=torch.bfloat16)
    pairs = tokens // 2
    expected[1 : 2 * pairs : 2] = (
        (scores[: 2 * pairs].reshape(pairs, 2, width).softmax(1) * kv[: 2 * pairs].reshape(pairs, 2, width))
        .sum(1)
        .bfloat16()
    )
    torch.testing.assert_close(out.cpu(), expected, rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(ring.cpu(), state, rtol=0, atol=0)
    # One canonical tail per global request; local tails can overlap ring slots.
    offsets = torch.arange(tokens - STATE_RING_ROWS, tokens, dtype=torch.int64)
    global_metadata = torch.tensor([[0], [tokens], [0], [0], [1]], dtype=torch.int32, device="npu")
    write_pcp_ring_rows(
        rows, ring, global_metadata, offsets.npu(), torch.zeros_like(offsets, device="npu"), offsets.npu()
    )
    for offset in offsets.tolist():
        state[1, offset % STATE_RING_ROWS] = torch.cat((kv[offset], scores[offset]))
    torch.testing.assert_close(ring.cpu(), state, rtol=0, atol=0)
