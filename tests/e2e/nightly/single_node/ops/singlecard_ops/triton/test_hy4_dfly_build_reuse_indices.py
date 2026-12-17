# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import vllm_version_is

pytestmark = [
    pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5"),
    pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly requires paired vLLM main"),
]


@torch.inference_mode()
def test_upstream_reuse_indices_preserve_layer_slots_and_padding():
    from vllm.models.hy_v4.common.dfly_inputs import build_dfly_reuse_indices

    batch, padded, width, topk, window = 31, 32, 6, 1024, 128
    snapshots = torch.arange(2 * batch * 2 * topk, dtype=torch.int32).reshape(2, batch * 2, topk) % 257 - 1
    slots = torch.tensor([1, 0], dtype=torch.int32)
    active = torch.arange(padded) < batch
    active[::3] = False
    sources = torch.arange(padded).clamp_max(batch - 1) * 2
    anchors = torch.arange(padded) * 7 + 5
    output = torch.full((2, padded * width, topk + window + width), -77, dtype=torch.int64, device="npu")
    device_snapshots = snapshots.npu()
    build_dfly_reuse_indices(
        output,
        device_snapshots,
        slots.npu(),
        active.npu(),
        sources.npu(),
        anchors.npu(),
        topk,
        window,
        width,
        padded,
    )
    expected = torch.full_like(output.cpu(), -1).view(2, padded, width, -1)
    for layer, slot in enumerate(slots):
        for request in range(batch):
            if not active[request]:
                continue
            start = int(anchors[request]) - window
            history = snapshots[slot, sources[request]]
            history = history.masked_fill((history < 0) | (history >= start), -1)
            for query in range(width):
                expected[layer, request, query, :topk] = history
                expected[layer, request, query, topk : topk + window] = torch.arange(start, start + window).clamp_min(
                    -1
                )
                expected[layer, request, query, topk + window : topk + window + query + 1] = anchors[
                    request
                ] + torch.arange(query + 1)
    torch.testing.assert_close(output.cpu().view_as(expected), expected, rtol=0, atol=0)
    torch.testing.assert_close(device_snapshots.cpu(), snapshots, rtol=0, atol=0)
