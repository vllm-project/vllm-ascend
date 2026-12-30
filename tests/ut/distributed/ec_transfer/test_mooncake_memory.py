from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import (
    memory as memory_module,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.memory import (
    AscendContiguousAllocator,
    AscendProducerMemoryPool,
)


def test_prepare_registers_2_mib_aligned_tensor():
    alignment = 2 * 1024 * 1024
    capacity = 4096
    device = torch.device("cpu")

    backing = torch.empty(capacity + alignment, dtype=torch.uint8, device=device)
    raw_tensor = backing.narrow(0, 1, capacity + alignment - 1)
    assert raw_tensor.data_ptr() % alignment != 0

    allocator = AscendContiguousAllocator(capacity)
    transfer = MagicMock()
    transfer.register_memory.return_value = 0

    with patch.object(memory_module.torch, "empty", return_value=raw_tensor):
        allocator.prepare(device, transfer)

    tensor = allocator.tensor
    assert tensor.nbytes == capacity
    assert tensor.data_ptr() % alignment == 0
    transfer.register_memory.assert_called_once_with(tensor)


def _make_pool(capacity=1024):
    allocator = AscendContiguousAllocator(capacity)
    allocator.tensor = torch.empty(capacity, dtype=torch.uint8)
    pool = AscendProducerMemoryPool(capacity, MagicMock(), allocator)
    pool._copy_staged = MagicMock(side_effect=lambda sources, targets: [d.copy_(s) for s, d in zip(sources, targets)])
    return pool


def test_headers_and_payload_are_one_atomic_allocation():
    pool = _make_pool(512)
    source = torch.arange(256, dtype=torch.uint8)
    header = torch.full((24,), 7, dtype=torch.uint8)
    staged = pool.stage_with_headers([source], [header])
    assert staged.regions == [(0, 512)]
    assert torch.equal(staged.tensors[0], source)
    assert torch.equal(staged.headers[0], header)
    assert staged.tensors[0].data_ptr() == staged.headers[0].data_ptr() + 24
    pool.release(staged)
    assert pool._allocator._free == [(0, 512)]


def test_poison_wakes_waiters_without_recycling_live_memory():
    pool = _make_pool(256)
    source = torch.zeros(256, dtype=torch.uint8)
    first = pool.stage_with_headers([source], [None])
    queued = [Event(), Event()]
    original_wait = pool._space_available.wait

    def wait():
        queued[len(pool._allocation_waiters) - 1].set()
        return original_wait()

    with patch.object(pool._space_available, "wait", side_effect=wait), ThreadPoolExecutor(2) as executor:
        waiting = [executor.submit(pool.stage_with_headers, [source], [None])]
        try:
            assert queued[0].wait(2)
            waiting.append(executor.submit(pool.reserve_bytes, [256], torch.device("cpu"), wait=True))
            assert queued[1].wait(2)
        finally:
            pool.poison()
        for future in waiting:
            with pytest.raises(RuntimeError, match="poisoned"):
                future.result(timeout=2)
    assert not pool._allocation_waiters
    pool.release(first)
    assert pool._allocator._free == []


@pytest.mark.parametrize("first_stages", [False, True])
def test_fifo_blocks_smaller_and_nonblocking_requests_from_bypassing_head(first_stages):
    pool = _make_pool(768)
    device = torch.device("cpu")
    held = pool.reserve_bytes([512], device)
    queued = [Event(), Event()]
    original_wait = pool._space_available.wait

    def wait():
        queued[len(pool._allocation_waiters) - 1].set()
        return original_wait()

    def request(size, stage):
        if stage:
            return pool.stage_with_headers([torch.zeros(size, dtype=torch.uint8)], [None])
        return pool.reserve_bytes([size], device, wait=True)

    with patch.object(pool._space_available, "wait", side_effect=wait), ThreadPoolExecutor(2) as executor:
        first = executor.submit(request, 512, first_stages)
        try:
            assert queued[0].wait(2)
            second = executor.submit(request, 256, not first_stages)
            assert queued[1].wait(2)
            # A free 256-byte region cannot be stolen from the older large request.
            assert pool.reserve_bytes([256], device) is None
            assert pool.stage([torch.zeros(256, dtype=torch.uint8)]) is None
            assert pool.reserve_bytes([1024], device, wait=True) is None
            assert pool.reserve_bytes([], device, wait=True).regions == []
            assert len(pool._allocation_waiters) == 2
        finally:
            pool.release(held)
            # Wake both on assertion failure so executor teardown cannot hang.
            if not queued[1].is_set():
                pool.poison()
        large, small = first.result(timeout=2), second.result(timeout=2)
    assert large.regions == [(0, 512)] and small.regions == [(512, 256)]
    assert not pool._allocation_waiters
    pool.release(large)
    pool.release(small)
    assert pool._allocator._free == [(0, pool.capacity)]


def test_failed_head_rolls_back_partial_allocation_and_wakes_successor():
    pool = _make_pool(768)
    device = torch.device("cpu")
    held = pool.reserve_bytes([768], device)
    queued = [Event(), Event()]
    original_wait, original_allocate = pool._space_available.wait, pool._allocator.allocate

    def wait():
        queued[len(pool._allocation_waiters) - 1].set()
        return original_wait()

    def allocate(size):
        if size == 512:
            raise RuntimeError("allocation interrupted")
        return original_allocate(size)

    with (
        patch.object(pool._space_available, "wait", side_effect=wait),
        patch.object(pool._allocator, "allocate", side_effect=allocate),
        ThreadPoolExecutor(2) as executor,
    ):
        first = executor.submit(pool.reserve_bytes, [256, 512], device, wait=True)
        try:
            assert queued[0].wait(2)
            second = executor.submit(pool.reserve_bytes, [256], device, wait=True)
            assert queued[1].wait(2)
        finally:
            pool.release(held)
            if not queued[1].is_set():
                pool.poison()
        with pytest.raises(RuntimeError, match="allocation interrupted"):
            first.result(timeout=2)
        lease = second.result(timeout=2)
    assert lease.regions == [(0, 256)]
    assert pool._allocator._free == [(256, 512)] and not pool._allocation_waiters
    pool.release(lease)
    assert pool._allocator._free == [(0, pool.capacity)]


def test_interrupted_wait_does_not_leave_a_stale_queue_head():
    pool = _make_pool(256)
    device = torch.device("cpu")
    held = pool.reserve_bytes([256], device)
    with (
        patch.object(pool._space_available, "wait", side_effect=RuntimeError("wait interrupted")),
        pytest.raises(RuntimeError, match="wait interrupted"),
    ):
        pool.reserve_bytes([256], device, wait=True)
    assert not pool._allocation_waiters
    pool.release(held)
    next_lease = pool.reserve_bytes([256], device)
    assert next_lease.regions == [(0, 256)]
    pool.release(next_lease)


def test_selective_put_lease_releases_unrelated_p2p_regions():
    pool = _make_pool(512)
    staged = pool.stage_with_headers([torch.ones(16), torch.ones(16)], [None, None])
    put = pool.retain(staged, [1])
    pool.release(staged)
    assert pool._allocator._free == [(0, 256)]
    assert torch.equal(put.tensors[0], torch.ones(16))
    pool.release(put)
    assert pool._allocator._free == [(0, 512)]
