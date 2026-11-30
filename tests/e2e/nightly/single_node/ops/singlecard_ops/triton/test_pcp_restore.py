# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU validation prepared for later execution, never part of CPU-only runs."""

import pytest
import torch

from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pcp_load import PcpLayerwiseLoad
from vllm_ascend.ops.triton.pcp_restore import checked_pcp_scatter


@pytest.mark.parametrize("world", [2, 3, 8, 16])
@pytest.mark.parametrize("payload", [512, 4096, 65536])
@pytest.mark.parametrize("failed_rank", [None, 0, -1])
@pytest.mark.parametrize("empty", [False, True])
def test_checked_restore_bytes_and_failure(world, payload, failed_rank, empty):
    wire = payload + 512
    gathered = torch.zeros(world * wire, dtype=torch.uint8, device="npu")
    expected = torch.arange(world * payload, dtype=torch.int64).to(torch.uint8).reshape(world, payload)
    packets = gathered.view(world, wire)
    packets[:, :payload].copy_(expected.to("npu"))
    if failed_rank is not None:
        packets[failed_rank, payload] = 1
    target = torch.full((world, payload + 32), 0xA5, dtype=torch.uint8, device="npu")
    descriptors = (
        []
        if empty
        else [
            [gathered.data_ptr() + rank * wire, target.data_ptr() + rank * (payload + 32) + 16, payload]
            for rank in range(world)
        ]
    )
    pointers = torch.tensor(descriptors, dtype=torch.int64, device="npu").reshape(-1, 3).T.contiguous()
    result = torch.empty(1, dtype=torch.uint8, device="npu")
    checked_pcp_scatter(
        pointers, gathered, result, payload, world, 512, get_current_hardware_profile().pcp_kv_scatter_block_bytes
    )
    assert result.cpu().item() == int(failed_rank is not None)
    actual = target.cpu()
    if empty or failed_rank is not None:
        assert torch.all(actual == 0xA5)
    else:
        assert torch.equal(actual[:, 16:-16], expected)
        assert torch.all(actual[:, :16] == 0xA5) and torch.all(actual[:, -16:] == 0xA5)


def test_descriptor_allocation_avoids_pending_model_writes():
    """A freed main-stream block must not back the scatter descriptors."""
    device = torch.device("npu", torch.npu.current_device())
    main = torch.npu.current_stream()
    scatter = torch.npu.Stream(device=device)
    count = 10400
    host = torch.full((1, 3 * count), 123456789, dtype=torch.int64, pin_memory=True)
    torch.npu.synchronize()
    pending = torch.empty(host.shape, dtype=torch.int64, device=device)
    torch.npu._sleep(200_000_000)
    pending.fill_(0x6F6E6F6E6F6E6F6E)
    del pending
    loader = PcpLayerwiseLoad.__new__(PcpLayerwiseLoad)
    loader.device = device
    loader.scatter_stream = scatter
    loader._descriptor_capacity = 0
    loader._ensure_descriptors(count)
    with torch.npu.stream(scatter):
        loader._device_descriptors.copy_(host, non_blocking=True)
    scatter.synchronize()
    main.synchronize()
    assert torch.equal(loader._device_descriptors.cpu(), host)


@pytest.mark.parametrize("count,length", [(10400, 65536), (3200, 262144)])
def test_checked_restore_large_descriptor_count(count, length):
    """Exercise production-sized descriptor grids and multi-tile copy loops."""
    world = 8
    per_rank = count // world
    payload = per_rank * length
    wire = payload + 512
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        gathered = torch.empty(world * wire, dtype=torch.uint8, device="npu")
        packets = gathered.view(world, wire)
        for rank in range(world):
            packets[rank, :payload].fill_(rank + 17)
            packets[rank, payload:].zero_()
        target = torch.full((count, length + 32), 0xA5, dtype=torch.uint8, device="npu")
        src = [gathered.data_ptr() + (i // per_rank) * wire + (i % per_rank) * length for i in range(count)]
        dst = [target.data_ptr() + i * (length + 32) + 16 for i in range(count)]
        pointers = torch.tensor([src, dst, [length] * count], dtype=torch.int64, device="npu")
        result = torch.empty(1, dtype=torch.uint8, device="npu")
        checked_pcp_scatter(
            pointers,
            gathered,
            result,
            payload,
            world,
            512,
            get_current_hardware_profile().pcp_kv_scatter_block_bytes,
        )
    stream.synchronize()
    assert result.cpu().item() == 0
    actual = target.cpu()
    assert torch.all(actual[:, :16] == 0xA5) and torch.all(actual[:, -16:] == 0xA5)
    for rank in range(world):
        assert torch.all(actual[rank * per_rank : (rank + 1) * per_rank, 16:-16] == rank + 17)
