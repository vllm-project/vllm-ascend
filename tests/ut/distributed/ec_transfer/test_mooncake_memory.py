from concurrent.futures import ThreadPoolExecutor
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


@pytest.mark.parametrize("outcome", ["success", "view_failure", "copy_failure"])
def test_headers_and_payload_are_one_atomic_allocation(outcome):
    pool = _make_pool(512)
    source = torch.arange(64, dtype=torch.float32)
    header = torch.full((1 if outcome == "view_failure" else 24,), 7, dtype=torch.uint8)
    if outcome == "view_failure":
        # A one-byte header misaligns the float32 payload before any copy starts.
        with pytest.raises(RuntimeError):
            pool.stage_with_headers([source], [header])
        assert pool._allocator._free == [(0, 512)] and not pool._poisoned
        pool._copy_staged.assert_not_called()
        pool._transfer.retain_owners.assert_not_called()
        return
    if outcome == "copy_failure":
        copy = pool._copy_staged.side_effect

        def fail_after_copy(sources, targets):
            copy(sources, targets)
            raise RuntimeError("copy completion unconfirmed")

        pool._copy_staged.side_effect = fail_after_copy
        with pytest.raises(RuntimeError, match="copy completion unconfirmed"):
            pool.stage_with_headers([source], [header])
        assert pool._poisoned and pool._allocator._free == []
        owners = pool._transfer.retain_owners.call_args.args[0]
        assert any(owner is source for owner in owners)
        assert any(owner is header for owner in owners)
        assert any(owner is pool for owner in owners)
        return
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
    first = pool.stage_wait([source])
    with ThreadPoolExecutor(1) as executor:
        waiting = executor.submit(pool.stage_wait, [source])
        pool.poison()
        with pytest.raises(RuntimeError, match="poisoned"):
            waiting.result(timeout=2)
    pool.release(first)
    assert pool._allocator._free == []


def test_selective_put_lease_releases_unrelated_p2p_regions():
    pool = _make_pool(512)
    staged = pool.stage_wait([torch.ones(16), torch.ones(16)])
    put = pool.retain(staged, [1])
    pool.release(staged)
    assert pool._allocator._free == [(0, 256)]
    assert torch.equal(put.tensors[0], torch.ones(16))
    pool.release(put)
    assert pool._allocator._free == [(0, 512)]
