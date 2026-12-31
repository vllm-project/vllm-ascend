# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton import prepare_qsa_lengths


@pytest.mark.parametrize("strided_vector", [None, 0, 1, 2, 3, 4])
def test_prepared_lengths_layout_and_storage(strided_vector):
    requests, rows = 129, 257
    lengths = torch.arange(requests, dtype=torch.int32, device="npu") * 5
    starts = torch.arange(requests + 1, dtype=torch.int32, device="npu") * 2
    storage = [lengths, starts]
    storage += [
        torch.full((requests + 4,), -37, dtype=dtype, device="npu") for dtype in (torch.int32, torch.int32, torch.int64)
    ]
    vectors = [lengths, starts, *(value[1:] for value in storage[2:])]
    if strided_vector is not None:
        value = vectors[strided_vector]
        backing = torch.full((value.numel() * 2,), -37, dtype=value.dtype, device="npu")
        backing[::2].copy_(value)
        storage[strided_vector] = backing
        vectors[strided_vector] = backing[::2]
    before = [value.cpu().clone() for value in storage]
    if strided_vector is not None:
        with pytest.raises(ValueError, match="contiguous one-dimensional vectors"):
            prepare_qsa_lengths(*vectors, requests, rows)
        expected = before
    else:
        prepare_qsa_lengths(*vectors, requests, rows)
        expected = [value.clone() for value in before]
        expected[2][1 : requests + 1] = before[0] // 4
        expected[3][1 : requests + 1] = before[0] % 4
        expected[4][1 : requests + 2] = before[1].clamp(max=rows)
    for actual, reference in zip(storage, expected):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
