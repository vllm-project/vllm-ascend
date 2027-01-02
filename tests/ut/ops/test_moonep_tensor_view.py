# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.distributed.moonep._common import create_sym_tensor_from_ptr


@pytest.mark.parametrize(
    ("options", "expected_stride", "expected_bytes", "expected_offset"),
    [
        ({}, [3, 1], 12, 0),
        ({"stride": (1, 4), "storage_offset": 2, "nbytes": 32}, [1, 4], 32, 2),
        ({"npu_format": 50, "nbytes": 512}, [3, 1], 512, 0),
    ],
    ids=["dense", "strided-slice", "packed-nz"],
)
def test_symmetric_tensor_descriptor(monkeypatch, options, expected_stride, expected_bytes, expected_offset):
    storage = Mock()
    tensor = Mock()
    monkeypatch.setattr(torch_npu._C, "_construct_storage_from_data_pointer", storage)
    monkeypatch.setattr(torch_npu._C, "_construct_NPU_Tensor_From_Storage_And_Metadata", tensor)
    address = 4096
    device = torch.device("npu:1")
    view = create_sym_tensor_from_ptr(address, (2, 3), torch.bfloat16, str(device), **options)
    expected = {
        "data_ptr": address,
        "device": device,
        "nbytes": expected_bytes,
        "dtype": torch.bfloat16,
        "size": [2, 3],
        "stride": expected_stride,
        "storage_offset": expected_offset,
    }
    if "npu_format" in options:
        expected["npu_format"] = options["npu_format"]
    storage.assert_called_once_with(address, device, expected_bytes)
    tensor.assert_called_once_with(expected, storage.return_value)
    assert view is tensor.return_value
