# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.prepare_draft_c8_metadata import try_prepare_draft_c8_metadata

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("batch,padded,window", [(1, 8, 0), (8, 8, 128), (16, 16, 128), (32, 32, 128)])
@torch.inference_mode()
def test_target_reuse_metadata_updates_and_clears_padding(batch, padded, window):
    width, topk, columns = 6, 1024, 17
    snapshot = torch.arange(batch * 2 * topk * 2).reshape(batch * 2, -1)[:, ::2] % 257 - 1
    current = torch.arange(batch * columns * 2).reshape(batch, -1)[:, ::2]
    table = torch.full((padded, columns), -77, dtype=torch.int32, device="npu")
    indices = torch.full((padded, width, topk + window + width), -77, dtype=torch.int64, device="npu")
    device_snapshot = snapshot.contiguous().npu().repeat_interleave(2, dim=1)[:, ::2]
    device_current = current.contiguous().npu().repeat_interleave(2, dim=1)[:, ::2]
    for step in range(2):
        active = torch.arange(padded) < batch
        active[step::3] = False
        sources = torch.arange(padded).clamp_max(batch - 1) * 2
        anchors = torch.arange(padded) * 7 + 5 + step * 257
        assert try_prepare_draft_c8_metadata(
            device_snapshot,
            device_current,
            table,
            indices,
            active.npu(),
            sources.npu(),
            anchors.npu(),
            batch,
            padded,
            window,
        )
        expected = torch.full(indices.shape, -1, dtype=torch.int64)
        for request in range(batch):
            if not active[request]:
                continue
            start = int(anchors[request]) - window
            history = snapshot[sources[request]]
            history = history.masked_fill((history < 0) | (history >= start), -1)
            for query in range(width):
                expected[request, query, :topk] = history
                expected[request, query, topk : topk + window] = torch.arange(start, start + window).clamp_min(-1)
                expected[request, query, topk + window : topk + window + query + 1] = anchors[request] + torch.arange(
                    query + 1
                )
        torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(table[:batch].cpu(), current.int(), rtol=0, atol=0)
        assert table[batch:].eq(0).all()
    torch.testing.assert_close(device_snapshot.cpu(), snapshot, rtol=0, atol=0)
    torch.testing.assert_close(device_current.cpu(), current, rtol=0, atol=0)
