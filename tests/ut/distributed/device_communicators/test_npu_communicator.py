# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.device_communicators.npu_communicator import (
    DeviceCommunicatorBase,
    NPUCommunicator,
)
from vllm_ascend.ops import register_custom_ops


@pytest.mark.parametrize(
    "enabled,rows,dtype,reduce_dtype",
    [
        (True, 6, torch.bfloat16, torch.float32),
        (True, 2048, torch.bfloat16, torch.float32),
        (True, 2049, torch.bfloat16, torch.bfloat16),
        (False, 6, torch.bfloat16, torch.bfloat16),
        (True, 6, torch.float16, torch.float16),
    ],
)
def test_small_aiv_reduction_preserves_input_and_output_dtype(monkeypatch, enabled, rows, dtype, reduce_dtype):
    group = NPUCommunicator.__new__(NPUCommunicator)
    group.world_size = 16
    group.quantized_ar = None
    group._fp32_small_aiv_tp = enabled

    def reduce_in_place(self, tensor):
        assert tensor.dtype == reduce_dtype
        return tensor.add_(2)

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", reduce_in_place)
    source = torch.ones((rows, 4096), dtype=dtype)
    result = group.all_reduce(source)

    assert result.dtype == source.dtype
    assert result.data_ptr() != source.data_ptr()
    torch.testing.assert_close(source, torch.ones_like(source), rtol=0, atol=0)
    torch.testing.assert_close(result, torch.full_like(result, 3), rtol=0, atol=0)


@pytest.mark.parametrize("enabled,reduce_dtype", [(True, torch.float32), (False, torch.bfloat16)])
def test_small_aiv_moe_reduce_keeps_in_place_contract(monkeypatch, enabled, reduce_dtype):
    comm = NPUCommunicator.__new__(NPUCommunicator)
    comm.quantized_ar = None
    comm._fp32_small_aiv_tp = enabled
    tp = SimpleNamespace(world_size=16, device_communicator=comm, device_group=object())
    monkeypatch.setattr(register_custom_ops, "get_tp_group", lambda: tp)
    source = torch.ones((6, 4096), dtype=torch.bfloat16)
    pointer = source.data_ptr()
    calls = []

    def all_reduce(tensor, *, group):
        assert group is tp.device_group
        assert tensor.dtype == reduce_dtype
        assert (tensor.data_ptr() != pointer) == enabled
        calls.append(1)
        tensor.add_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert register_custom_ops._tensor_model_parallel_all_reduce_inplace(source) is None

    assert calls == [1]
    assert source.dtype == torch.bfloat16
    assert source.data_ptr() == pointer
    torch.testing.assert_close(source, torch.full_like(source, 3), rtol=0, atol=0)
