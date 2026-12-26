# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts for the kernel choice of HiSparse written-slot invalidation."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.hisparse import cache_ops

REQUESTS = 8
STATE_ROWS = 8
HOT_CAPACITY = 10240
BATCHED_TILE = cache_ops._BATCH_INVALIDATE_TILE


def _tensor(device, *, shape, dtype):
    numel = 1
    for dimension in shape:
        numel *= dimension
    return SimpleNamespace(
        device=device, dtype=dtype, ndim=len(shape), shape=shape, numel=lambda: numel, is_contiguous=lambda: True
    )


def _inputs(device, writes):
    return (
        _tensor(device, shape=(1,), dtype=torch.int64),
        _tensor(device, shape=(REQUESTS,), dtype=torch.int32),
        _tensor(device, shape=(writes,), dtype=torch.int32),
        _tensor(device, shape=(writes,), dtype=torch.int32),
    )


class _Recorder:
    """Stands in for a Triton kernel and records ``kernel[grid](...)`` calls."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, kwargs))

        return launch


@pytest.fixture
def kernels(monkeypatch):
    batched, direct, pack, search = _Recorder(), _Recorder(), _Recorder(), _Recorder()
    monkeypatch.setattr(cache_ops, "invalidate_written_slots_batched", batched)
    monkeypatch.setattr(cache_ops, "invalidate_kernel", direct)
    monkeypatch.setattr(cache_ops, "pack_written_slot_keys", pack)
    monkeypatch.setattr(cache_ops, "invalidate_written_slots_sorted", search)
    return SimpleNamespace(batched=batched, direct=direct, pack=pack, search=search)


def _invalidate(writes):
    cache_ops.HiSparseNPUOps.hisparse_invalidate_written_slots(
        *_inputs(SimpleNamespace(type="npu"), writes), STATE_ROWS, HOT_CAPACITY
    )


# The endpoints of the supported range and both sides of the former 64-write limit. Any
# larger count takes the same branch with the same launch grid; the counts that matter
# for the kernel itself are exercised by the single-card tests.
@pytest.mark.parametrize("writes", [1, 64, 65, 65536])
def test_written_slot_invalidation_uses_the_batched_kernel_on_a2_a3(kernels, monkeypatch, writes):
    """On A2/A3 every step takes the batched kernel: the alternatives need milliseconds there."""
    monkeypatch.setattr(cache_ops, "is_950", lambda: False)

    _invalidate(writes)

    assert len(kernels.batched.launches) == 1
    grid, arguments = kernels.batched.launches[0]
    assert grid == (HOT_CAPACITY // BATCHED_TILE, 1)
    assert arguments["REQUESTS"] == REQUESTS
    assert arguments["STATE_ROWS"] == STATE_ROWS and arguments["REGION"] == HOT_CAPACITY
    assert not kernels.direct.launches and not kernels.pack.launches and not kernels.search.launches


# 950 never takes the batched kernel; the counts on both sides of the former 64-write limit
# show the contrast with the A2/A3 branch.
@pytest.mark.parametrize("writes", [64, 65])
def test_written_slot_invalidation_keeps_the_other_kernels_on_950(kernels, monkeypatch, writes):
    """950 does not use the batched kernel; small write sets take the direct kernel there."""
    monkeypatch.setattr(cache_ops, "is_950", lambda: True)

    _invalidate(writes)

    assert not kernels.batched.launches
    assert len(kernels.direct.launches) == 1
    assert kernels.direct.launches[0][0] == (writes, HOT_CAPACITY // 256, 1)
