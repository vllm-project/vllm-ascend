# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the direct A2/A3 producer on a non-default stream."""

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.sample.output import SamplingMaskTensors

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


def _native_op():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("Requires the A2/A3 direct kernels")
    assert enable_custom_op()
    return torch.ops._C_ascend._sampling_mask


@pytest.mark.parametrize("capacity", [0, 20, 128, 2048])
def test_native_sampling_mask(capacity):
    op = _native_op()
    vocab = 16385
    logits = torch.full((5, vocab), -torch.inf)
    logits[0, 4060:4132] = 0  # Plateau spans tiles and can exceed the prefix.
    logits[1, :2] = torch.tensor([torch.inf, torch.nan])
    logits[2, -1] = -0.0
    logits[3].fill_(1)
    logits[4, [0, 7, 8]] = 0
    live = torch.tensor([4, 0, 1], dtype=torch.int32)
    offsets = torch.tensor([0, 4, 4, 5], dtype=torch.int32)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        x = logits.to("npu")
        starts = offsets.to("npu")
        lengths = live.to("npu")
        outputs = op(x, starts, lengths, capacity, 4)
        host = SamplingMaskTensors(*outputs, vocab, 4).to_cpu_nonblocking()
        x.fill_(torch.inf)
        starts.zero_()
        lengths.zero_()
    stream.synchronize()

    finite = np.isfinite(logits.numpy())
    physical = np.zeros((12, vocab), dtype=bool)
    physical[:4] = finite[:4]
    physical[8] = finite[4]
    np.testing.assert_array_equal(host.counts.numpy(), physical.sum(axis=1))
    np.testing.assert_array_equal(host.packed_mask.numpy(), np.packbits(physical, axis=1, bitorder="little"))
    for row, mask in enumerate(physical):
        prefix = np.flatnonzero(mask)[:capacity]
        np.testing.assert_array_equal(host.token_ids[row, : len(prefix)].numpy(), prefix)
    csr = host.tolists(live.numpy())
    assert csr.cu_num_generated_tokens == [0, 4, 4, 5]
    assert csr.to_nested_list() == [np.flatnonzero(row).tolist() for row in finite]


def test_native_sampling_mask_single_slot():
    op = _native_op()
    # W=1 preserves an empty row for an inactive request. Exercise exactly
    # full and overflowing prefixes in the same call, including a subnormal.
    x = torch.full((3, 9), -torch.inf, dtype=torch.float32)
    x.view(torch.int32)[0, 8] = 1
    x[1, 0] = 1
    x[2, [0, 8]] = 0
    starts = torch.arange(4, dtype=torch.int32, device="npu")
    live = torch.tensor([1, 0, 1], dtype=torch.int32, device="npu")
    result = op(x.to("npu"), starts, live, 1, 1)
    mask = SamplingMaskTensors(*result, 9, 1)
    assert mask.counts.tolist() == [1, 0, 2]
    assert mask.packed_mask.tolist() == [[0, 1], [0, 0], [1, 1]]
    csr = mask.tolists()
    assert csr.cu_num_generated_tokens is None
    assert csr.to_nested_list() == [[8], [], [0, 8]]


@pytest.mark.parametrize("device", ["meta", "npu"])
def test_native_sampling_mask_contract(device):
    op = _native_op()
    x = torch.empty((0, 9), dtype=torch.float32, device=device)
    starts = torch.zeros(1, dtype=torch.int32, device=device)
    live = starts[:0]
    ids, bitmap, counts = op(x, starts, live, 9, 4)
    assert (ids.shape, bitmap.shape, counts.shape) == ((0, 9), (0, 2), (0,))
    assert (ids.dtype, bitmap.dtype, counts.dtype) == (torch.int32, torch.uint8, torch.int32)
    with pytest.raises(RuntimeError, match="capacity"):
        op(x, starts, live, 10, 4)
    with pytest.raises(RuntimeError, match="grid"):
        op(x, starts, live, 0, 0)
    with pytest.raises(RuntimeError, match="offsets"):
        op(x, live, live, 0, 1)
    with pytest.raises(RuntimeError, match="FP32"):
        op(x.half(), starts, live, 0, 1)
