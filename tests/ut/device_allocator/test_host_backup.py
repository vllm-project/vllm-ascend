# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import random

import pytest
import torch

from vllm_ascend.device_allocator.host_backup import HOST_BACKUP_SLAB_BYTES, HostBackupPool


@pytest.fixture
def host_allocations(monkeypatch):
    """Use real CPU storage while recording requests to the pinned allocator."""
    original_empty = torch.empty
    requests = []

    def empty(size, **kwargs):
        assert kwargs.pop("pin_memory") is True
        requests.append(size)
        return original_empty(size, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    return requests


@pytest.mark.parametrize("size", [1, 63, 64, 65, 193])
def test_backup_spans_slabs_without_padding(size, host_allocations):
    pool = HostBackupPool(64)
    chunks = pool.allocate(size)
    assert sum(chunk.numel() for chunk in chunks) == size
    assert host_allocations == [64] * ((size + 63) // 64)
    assert all(chunk.dtype == torch.uint8 and chunk.is_contiguous() for chunk in chunks)


def test_many_allocations_share_slabs(host_allocations):
    pool = HostBackupPool(64)
    backups = [pool.allocate(18) for _ in range(1024)]
    assert sum(host_allocations) == 18 * 1024
    assert len(host_allocations) == 288
    # Independent requests would each round 18 up to 32 bytes.
    assert sum(host_allocations) < 32 * len(backups)
    assert backups[0][0].untyped_storage().data_ptr() == backups[1][0].untyped_storage().data_ptr()


def test_reuse_and_coalesce_freed_ranges(host_allocations):
    pool = HostBackupPool(64)
    first, middle, last = (pool.allocate(16) for _ in range(3))
    last[0].fill_(7)
    pool.release(middle)
    pool.release(first)
    replacement = pool.allocate(32)
    replacement[0].fill_(9)
    assert len(replacement) == 1
    assert replacement[0].data_ptr() == first[0].data_ptr()
    assert torch.equal(last[0], torch.full((16,), 7, dtype=torch.uint8))
    assert host_allocations == [64]
    pool.release(replacement)
    pool.release(last)
    assert not pool._slabs
    assert not pool._free_ranges


def test_release_multislab_backup_keeps_neighbour(host_allocations):
    pool = HostBackupPool(64)
    large = pool.allocate(130)
    neighbour = pool.allocate(12)
    neighbour[0].fill_(3)
    pool.release(large)
    assert len(pool._slabs) == 1
    replacement = pool.allocate(52)
    assert sum(host_allocations) == 192
    assert torch.equal(neighbour[0], torch.full((12,), 3, dtype=torch.uint8))
    pool.release(neighbour)
    pool.release(replacement)
    assert not pool._slabs


@pytest.mark.parametrize("allocation_error", [RuntimeError, torch.OutOfMemoryError, MemoryError])
def test_small_backup_falls_back_when_slab_exceeds_host_limit(monkeypatch, host_allocations, allocation_error):
    pool = HostBackupPool()
    backup_bytes = 2 * 1024 * 1024
    host_limit_bytes = 16 * 1024 * 1024
    allocate = torch.empty
    attempts = []

    def limited_empty(size, **kwargs):
        attempts.append(size)
        if size > host_limit_bytes:
            raise allocation_error("pinned allocation exceeds host limit")
        return allocate(size, **kwargs)

    monkeypatch.setattr(torch, "empty", limited_empty)
    chunks = pool.allocate(backup_bytes)
    assert attempts == [HOST_BACKUP_SLAB_BYTES, backup_bytes]
    assert host_allocations == [backup_bytes]
    assert sum(chunk.numel() for chunk in chunks) == backup_bytes
    pool.release(chunks)
    assert not pool._slabs
    assert not pool._free_ranges


def test_fallback_only_allocates_remaining_backup_bytes(monkeypatch, host_allocations):
    pool = HostBackupPool(64)
    existing = pool.allocate(60)
    existing[0].fill_(7)
    allocate = torch.empty
    attempts = []

    def limited_empty(size, **kwargs):
        attempts.append(size)
        if size > 6:
            raise RuntimeError("pinned allocation exceeds host limit")
        return allocate(size, **kwargs)

    monkeypatch.setattr(torch, "empty", limited_empty)
    chunks = pool.allocate(10)
    assert attempts == [64, 6]
    assert host_allocations == [64, 6]
    assert [chunk.numel() for chunk in chunks] == [4, 6]
    for chunk in chunks:
        chunk.fill_(9)
    assert torch.equal(existing[0], torch.full((60,), 7, dtype=torch.uint8))
    pool.release(chunks)
    # The smaller slab is released while the original slab still has live data.
    assert len(pool._slabs) == 1
    recovered = pool.allocate(4)
    assert recovered[0].data_ptr() == chunks[0].data_ptr()
    assert attempts == [64, 6]
    pool.release(existing)
    pool.release(recovered)
    assert not pool._slabs
    assert not pool._free_ranges


def test_fallback_failure_returns_partial_ranges(monkeypatch, host_allocations):
    pool = HostBackupPool(64)
    existing = pool.allocate(8)
    existing[0].fill_(42)
    allocate = torch.empty
    attempts = []

    def fail_allocations(size, **kwargs):
        attempts.append(size)
        raise RuntimeError("out of host memory")

    monkeypatch.setattr(torch, "empty", fail_allocations)
    with pytest.raises(RuntimeError, match="out of host memory"):
        pool.allocate(60)
    assert attempts == [64, 4]
    assert torch.equal(existing[0], torch.full((8,), 42, dtype=torch.uint8))
    monkeypatch.setattr(torch, "empty", allocate)
    recovered = pool.allocate(56)
    assert host_allocations == [64]
    pool.release(existing)
    pool.release(recovered)
    assert not pool._slabs
    assert not pool._free_ranges


@pytest.mark.parametrize("size", [64, 65])
def test_full_slab_failure_is_not_retried(size, monkeypatch, host_allocations):
    pool = HostBackupPool(64)
    attempts = []

    def fail_allocations(size, **kwargs):
        attempts.append(size)
        raise RuntimeError("out of host memory")

    monkeypatch.setattr(torch, "empty", fail_allocations)
    with pytest.raises(RuntimeError, match="out of host memory"):
        pool.allocate(size)
    assert attempts == [64]
    assert not pool._slabs
    assert not pool._free_ranges


def test_allocation_failure_returns_partial_ranges(monkeypatch, host_allocations):
    pool = HostBackupPool(64)
    existing = pool.allocate(8)
    existing[0].fill_(42)
    allocate = torch.empty

    def fail_next_slab(*args, **kwargs):
        raise RuntimeError("host allocation failed")

    monkeypatch.setattr(torch, "empty", fail_next_slab)
    with pytest.raises(RuntimeError, match="host allocation failed"):
        pool.allocate(128)
    monkeypatch.setattr(torch, "empty", allocate)
    recovered = pool.allocate(56)
    assert host_allocations == [64]
    assert torch.equal(existing[0], torch.full((8,), 42, dtype=torch.uint8))
    pool.release(existing)
    pool.release(recovered)
    assert not pool._slabs


def test_random_allocation_lifetimes_preserve_data(host_allocations):
    pool = HostBackupPool(64)
    rng = random.Random(0)
    live: list[tuple[tuple[torch.Tensor, ...], int]] = []
    for step in range(200):
        if live and rng.random() < 0.5:
            chunks, value = live.pop(rng.randrange(len(live)))
            assert all(torch.all(chunk == value) for chunk in chunks)
            pool.release(chunks)
        else:
            chunks = pool.allocate(rng.randint(1, 200))
            value = step % 256
            for chunk in chunks:
                chunk.fill_(value)
            live.append((chunks, value))
    for chunks, value in live:
        assert all(torch.all(chunk == value) for chunk in chunks)
        pool.release(chunks)
    assert not pool._slabs
    assert not pool._free_ranges


@pytest.mark.parametrize("slab_bytes", [0, -1, 3])
def test_invalid_slab_size(slab_bytes):
    with pytest.raises(ValueError, match="positive power of two"):
        HostBackupPool(slab_bytes)


@pytest.mark.parametrize("size", [0, -1])
def test_invalid_backup_size(size, host_allocations):
    with pytest.raises(ValueError, match="must be positive"):
        HostBackupPool().allocate(size)
    assert host_allocations == []


def test_default_slabs_pack_weight_sized_allocations(host_allocations):
    pool = HostBackupPool()
    allocation_bytes = 18 * 1024 * 1024
    backups = [pool.allocate(allocation_bytes) for _ in range(32)]
    logical_bytes = len(backups) * allocation_bytes
    reserved_bytes = sum(1 << (size - 1).bit_length() for size in host_allocations)
    assert reserved_bytes == logical_bytes
    assert len(host_allocations) == logical_bytes // HOST_BACKUP_SLAB_BYTES
