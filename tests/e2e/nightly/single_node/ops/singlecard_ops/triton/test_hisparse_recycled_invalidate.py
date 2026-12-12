# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check recycled Host tags on real NPU tables across multiple index groups."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse import recycled_invalidate as recycled
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


@pytest.mark.skipif(
    not torch.npu.is_available() or get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5),
    reason="requires A3 or A5",
)
@pytest.mark.parametrize(
    "hot,blocks",
    [
        (14336, [3]),
        (14336, [2**24 - 1]),
        (2049, [0, 2, 4, 6, 8, 10, 12, 16]),
        (513, [17, 3, 1, 9, 5, 7, 11, 13, 15, 3]),
    ],
)
def test_recycled_groups(monkeypatch, hot, blocks):
    monkeypatch.setattr(recycled, "get_tensor_model_parallel_rank", lambda: 0)
    tags = torch.arange(22 * 3 * hot, dtype=torch.int32).view(22, 3, hot) % (19 * 128)
    tags[:, :, :6] = torch.tensor([-1, 0, 383, 384, 511, 512])
    tags[:, :, -3] = blocks[0] * 128 - 1
    tags[:, :, -2] = blocks[0] * 128
    tags[:, :, -1] = blocks[0] * 128 + 127
    tables = [row.npu() for row in tags]
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(),
        backend=SimpleNamespace(is_current_stream_capturing=torch.npu.is_current_stream_capturing),
        kernel_block_size=128,
        leader_runtimes=[SimpleNamespace(index_group=SimpleNamespace(device_global_indices=t)) for t in tables],
        _pending_invalid_block_ids=blocks,
    )
    owner = recycled.RecycledGroupInvalidator.bind(worker)
    assert owner is not None
    torch.testing.assert_close(torch.stack([t.cpu() for t in tables]), tags, rtol=0, atol=0)
    active = [2, 0]
    assert owner.try_call(worker, blocks, torch.tensor(active, device="npu", dtype=torch.int64))
    expected = tags.clone()
    for state in active:
        rows = expected[:, state]
        rows.masked_fill_(torch.isin(rows // 128, torch.tensor(blocks)), -1)
    torch.testing.assert_close(torch.stack([t.cpu() for t in tables]), expected, rtol=0, atol=0)
