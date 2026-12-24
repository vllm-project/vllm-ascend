# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the three per-rank INT8 projections used by MegaGDN Decode on A3."""

import pytest
import torch
import torch_npu
from torch.multiprocessing.reductions import StorageWeakRef

from vllm_ascend.attention.mega_gdn import _decode_alias, pack_decode_weight
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.fixture
def internal_format():
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = True
    try:
        yield
    finally:
        torch.npu.config.allow_internal_format = previous in (b"enable", "enable")


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="MegaGDN TP2 requires A3")
@pytest.mark.parametrize("shape", [(5120, 48), (5120, 8192), (3072, 5120)], ids=["ba", "qkvz", "out"])
@torch.inference_mode()
def test_mega_gdn_nz_alias(shape, internal_format):
    weight = torch.randint(-128, 128, shape, dtype=torch.int8, generator=torch.Generator().manual_seed(42))
    native = torch_npu.npu_format_cast(weight.npu(), 29)
    owner = StorageWeakRef(native.untyped_storage())
    alias = _decode_alias(native)
    assert alias is not None and alias.data_ptr() == native.data_ptr()
    assert torch_npu.get_npu_format(native) == 29
    assert torch_npu.get_npu_format(alias) == 2 and alias.is_contiguous()

    # The ND descriptor must retain the allocation independently of the Parameter.
    del native
    assert not owner.expired()
    assert torch.equal(alias.cpu(), pack_decode_weight(weight))
    del alias
    assert owner.expired()
