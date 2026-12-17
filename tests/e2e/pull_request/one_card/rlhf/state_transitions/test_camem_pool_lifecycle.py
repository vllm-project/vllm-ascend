# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Real allocator teardown regression on Ascend 950."""

import gc

import pytest
import torch

from vllm_ascend.device_allocator.camem import CaMemAllocator
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="CaMem physical memory reclamation is validated on A5",
)


def test_sleep_and_release_pools_reclaim_physical_memory_with_live_tensor():
    torch.npu.set_device(0)
    allocator = CaMemAllocator.get_instance()
    assert not allocator.pointer_to_data and not allocator.allocator_and_pools
    with allocator.use_memory_pool("weights"):
        tensor = torch.ones(64 << 20, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    pointer = tensor.data_ptr()
    assert allocator.pointer_to_data
    before = torch.npu.mem_get_info()[0]
    allocator.sleep(offload_tags=())
    allocator.release_pools()
    assert torch.npu.mem_get_info()[0] - before >= tensor.nbytes
    assert tensor.data_ptr() == pointer  # metadata only; never read unmapped storage
    assert all(data.is_asleep for data in allocator.pointer_to_data.values())
    allocator.sleep(offload_tags=())
    allocator.release_pools()
    del tensor
    gc.collect()
    torch.npu.empty_cache()
    assert not allocator.pointer_to_data
