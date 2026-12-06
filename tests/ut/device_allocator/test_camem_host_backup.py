# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device_allocator import camem
from vllm_ascend.device_allocator.host_backup import HOST_BACKUP_SLAB_BYTES, HostBackupPool


@pytest.fixture
def backup_allocator(monkeypatch):
    """Exercise real byte copies using CPU tensors as device allocations."""
    allocator = camem.CaMemAllocator()
    allocator._host_backup_pool = HostBackupPool(64)
    original_empty = torch.empty
    requests = []

    def empty(size, **kwargs):
        assert kwargs.pop("pin_memory") is True
        requests.append(size)
        return original_empty(size, **kwargs)

    def copy(destination, capacity, source, size, kind):
        assert capacity == size
        assert kind in (camem.ACL_MEMCPY_DEVICE_TO_HOST, camem.ACL_MEMCPY_HOST_TO_DEVICE)
        ctypes.memmove(destination, source, size)
        return 0

    monkeypatch.setattr(camem.torch, "empty", empty)
    monkeypatch.setattr(camem.torch.npu, "synchronize", Mock())
    monkeypatch.setattr(camem.torch.npu, "empty_cache", Mock())
    monkeypatch.setattr(camem.torch.accelerator, "empty_cache", Mock())
    monkeypatch.setattr(camem, "create_and_map", Mock())
    monkeypatch.setattr(camem, "unmap_and_release", Mock())
    copier = Mock(side_effect=copy)
    monkeypatch.setattr(camem, "memcpy", copier)
    return SimpleNamespace(allocator=allocator, requests=requests, copier=copier, copy=copy)


def add_allocation(allocator, size, tag="weights"):
    tensor = torch.arange(size, dtype=torch.uint8)
    pointer = tensor.data_ptr()
    data = camem.AllocationData((0, size, pointer, 0), tag)
    allocator.pointer_to_data[pointer] = data
    return tensor, data


def test_first_sleep_packs_many_allocations(backup_allocator):
    state = backup_allocator
    allocations = [add_allocation(state.allocator, 18) for _ in range(1024)]
    # This regression checks allocation requests independently of ACL copies.
    state.copier.side_effect = None
    state.copier.return_value = 0
    state.allocator.sleep("weights")
    logical_bytes = sum(data.handle[1] for _, data in allocations)
    reserved_bytes = sum(1 << (size - 1).bit_length() for size in state.requests)
    assert reserved_bytes < logical_bytes + state.allocator._host_backup_pool.slab_bytes
    assert len(state.requests) < len(allocations)


def test_sleep_wake_roundtrip_and_reuse(backup_allocator):
    state = backup_allocator
    allocator = state.allocator
    allocations = [add_allocation(allocator, size) for size in (18, 129, 33)]
    expected = [tensor.clone() for tensor, _ in allocations]
    for _ in range(3):
        allocator.sleep("weights")
        assert all(data.is_asleep for _, data in allocations)
        for tensor, _ in allocations:
            tensor.zero_()
        allocator.wake_up()
        for (tensor, data), original in zip(allocations, expected, strict=True):
            assert torch.equal(tensor, original)
            assert not data.is_asleep
    assert state.requests == [64, 64, 64]


def test_selective_wake_preserves_shared_slab(backup_allocator):
    allocator = backup_allocator.allocator
    weights, weight_data = add_allocation(allocator, 18)
    kv_cache, kv_data = add_allocation(allocator, 20, "kv_cache")
    runtime, runtime_data = add_allocation(allocator, 17, "runtime")
    expected = [tensor.clone() for tensor in (weights, kv_cache, runtime)]
    allocator.sleep(("weights", "kv_cache", "runtime"))
    for tensor in (weights, kv_cache, runtime):
        tensor.zero_()
    allocator.wake_up(["weights"])
    assert torch.equal(weights, expected[0])
    assert torch.equal(runtime, expected[2])
    assert not weight_data.is_asleep and not runtime_data.is_asleep
    assert kv_data.is_asleep
    # Discard the awake weights backup while a neighbour in the slab sleeps.
    allocator._put_to_sleep(weights.data_ptr(), weight_data, False)
    allocator.wake_up(["kv_cache"])
    assert torch.equal(kv_cache, expected[1])
    assert backup_allocator.requests == [64]


def test_free_reuses_space_without_corrupting_other_backups(backup_allocator):
    allocator = backup_allocator.allocator
    first, first_data = add_allocation(allocator, 18)
    second, _ = add_allocation(allocator, 18)
    allocator.sleep("weights")
    allocator.wake_up()
    allocator._python_free_callback(first.data_ptr())
    assert first_data.cpu_backup_tensor is None
    third, _ = add_allocation(allocator, 18)
    allocator.sleep("weights")
    second.zero_()
    third.zero_()
    allocator.wake_up()
    assert torch.equal(second, torch.arange(18, dtype=torch.uint8))
    assert torch.equal(third, torch.arange(18, dtype=torch.uint8))
    assert backup_allocator.requests == [64]
    for tensor in (second, third):
        allocator._python_free_callback(tensor.data_ptr())
    assert not allocator._cpu_backup_chunks
    assert not allocator._host_backup_pool._slabs


def test_level2_discards_only_eligible_allocations(backup_allocator, monkeypatch):
    allocator = backup_allocator.allocator
    parameter, parameter_data = add_allocation(allocator, 18)
    mixed, mixed_data = add_allocation(allocator, 70)
    kv_cache, kv_data = add_allocation(allocator, 30, "kv_cache")
    monkeypatch.setattr(camem, "discardable_allocations", lambda _: {parameter.data_ptr(), kv_cache.data_ptr()})
    allocator.sleep(("weights", "kv_cache"), discardable={parameter.data_ptr(), kv_cache.data_ptr()})
    assert parameter_data.cpu_backup_tensor is None
    assert mixed_data.cpu_backup_tensor is not None
    assert kv_data.cpu_backup_tensor is not None
    assert backup_allocator.requests == [64, 64]
    mixed.zero_()
    allocator.wake_up()
    assert torch.equal(mixed, torch.arange(70, dtype=torch.uint8))


def test_repeated_sleep_does_not_overwrite_sleeping_backup(backup_allocator):
    state = backup_allocator
    weights, data = add_allocation(state.allocator, 100)
    state.allocator.sleep("weights")
    copies = state.copier.call_count
    weights.zero_()
    state.allocator.sleep("weights")
    state.allocator.sleep(())
    assert state.copier.call_count == copies
    assert data.cpu_backup_tensor is not None
    state.allocator.wake_up()
    assert torch.equal(weights, torch.arange(100, dtype=torch.uint8))


def test_sleep_falls_back_when_full_slab_exceeds_host_limit(backup_allocator, monkeypatch):
    state = backup_allocator
    allocator = state.allocator
    allocator._host_backup_pool = HostBackupPool()
    backup_bytes = 2 * 1024 * 1024
    host_limit_bytes = 16 * 1024 * 1024
    weights, data = add_allocation(allocator, backup_bytes)
    expected = weights.clone()
    allocate = torch.empty
    attempts = []

    def limited_empty(size, **kwargs):
        attempts.append(size)
        if size > host_limit_bytes:
            raise RuntimeError("pinned allocation exceeds host limit")
        return allocate(size, **kwargs)

    monkeypatch.setattr(torch, "empty", limited_empty)
    for _ in range(2):
        allocator.sleep("weights")
        assert data.is_asleep
        camem.unmap_and_release.assert_called_once_with(data.handle)
        assert torch.equal(data.cpu_backup_tensor, expected)
        weights.zero_()
        allocator.wake_up()
        assert not data.is_asleep
        assert torch.equal(weights, expected)
        camem.unmap_and_release.reset_mock()
    assert attempts == [HOST_BACKUP_SLAB_BYTES, backup_bytes]
    assert state.requests == [backup_bytes]
    allocator._python_free_callback(weights.data_ptr())
    assert data.cpu_backup_tensor is None
    assert not allocator._cpu_backup_chunks
    assert not allocator._host_backup_pool._slabs
    assert not allocator._host_backup_pool._free_ranges


@pytest.mark.parametrize("size", [18, 100])
def test_allocation_failure_keeps_device_mapped(backup_allocator, monkeypatch, size):
    allocator = backup_allocator.allocator
    weights, data = add_allocation(allocator, size)
    allocate = torch.empty
    attempts = []

    def limited_empty(requested, **kwargs):
        attempts.append(requested)
        if size < allocator._host_backup_pool.slab_bytes or len(attempts) > 1:
            raise RuntimeError("out of host memory")
        return allocate(requested, **kwargs)

    monkeypatch.setattr(torch, "empty", limited_empty)
    with pytest.raises(RuntimeError, match="out of host memory"):
        allocator.sleep("weights")
    assert attempts == ([64, 18] if size == 18 else [64, 64, 36])
    assert not data.is_asleep
    assert data.cpu_backup_tensor is None
    assert not allocator._cpu_backup_chunks
    assert not allocator._host_backup_pool._slabs
    assert not allocator._host_backup_pool._free_ranges
    camem.unmap_and_release.assert_not_called()
    assert torch.equal(weights, torch.arange(size, dtype=torch.uint8))


@pytest.mark.parametrize("fail_on_wake", [False, True])
def test_copy_failure_can_be_retried(backup_allocator, fail_on_wake):
    state = backup_allocator
    allocator = state.allocator
    weights, data = add_allocation(allocator, 100)
    if fail_on_wake:
        allocator.sleep("weights")
        weights.zero_()
    copy_count = 0

    def fail_second_copy(*args):
        nonlocal copy_count
        copy_count += 1
        return 1 if copy_count == 2 else state.copy(*args)

    state.copier.side_effect = fail_second_copy
    operation = allocator.wake_up if fail_on_wake else lambda: allocator.sleep("weights")
    with pytest.raises(RuntimeError, match="ACL error 1"):
        operation()
    assert data.is_asleep == fail_on_wake
    assert data.cpu_backup_tensor is not None
    if not fail_on_wake:
        camem.unmap_and_release.assert_not_called()
    state.copier.side_effect = state.copy
    operation()
    if not fail_on_wake:
        weights.zero_()
        allocator.wake_up()
    assert torch.equal(weights, torch.arange(100, dtype=torch.uint8))
    assert state.requests == [64, 64]


def test_no_offload_does_not_allocate_host_memory(backup_allocator):
    allocator = backup_allocator.allocator
    _, data = add_allocation(allocator, 100)
    allocator.sleep(())
    assert data.is_asleep
    assert data.cpu_backup_tensor is None
    assert backup_allocator.requests == []
    allocator.wake_up()
    assert not data.is_asleep


def test_discard_release_hook_returns_all_chunks(backup_allocator):
    allocator = backup_allocator.allocator
    _, data = add_allocation(allocator, 130)
    allocator.sleep("weights")
    allocator.wake_up()
    # Upstream discard calls the release hook before clearing its tensor.
    allocator._release_cpu_backup(data.cpu_backup_tensor)
    data.cpu_backup_tensor = None
    assert not allocator._cpu_backup_chunks
    assert not allocator._host_backup_pool._slabs
