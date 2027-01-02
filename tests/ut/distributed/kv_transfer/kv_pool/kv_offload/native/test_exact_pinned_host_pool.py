# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for exact-size pinned host slab allocation in NPUOffloadingWorker."""

from __future__ import annotations

import ctypes
import gc
from types import SimpleNamespace

import pytest
import torch

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu as cpu_npu_mod


class _FakeAclHostRuntime:
    """In-memory stand-in for aclrtMallocHost / aclrtFreeHost backed by real ctypes buffers."""

    def __init__(self, fail_above_bytes: int | None = None, fail_at_call: int | None = None) -> None:
        self.fail_above_bytes = fail_above_bytes
        self.fail_at_call = fail_at_call
        self.alloc_calls: list[int] = []
        self.freed_addrs: list[int] = []
        self._live_buffers: dict[int, ctypes.Array[ctypes.c_int8]] = {}

    def malloc_host(self, num_bytes: int) -> int:
        call_idx = len(self.alloc_calls)
        self.alloc_calls.append(num_bytes)
        if self.fail_at_call is not None and call_idx == self.fail_at_call:
            raise RuntimeError(f"Injected aclrtMallocHost failure at call {call_idx}")
        if self.fail_above_bytes is not None and num_bytes > self.fail_above_bytes:
            raise RuntimeError(f"Injected aclrtMallocHost size limit failure for {num_bytes}")
        # Allocate 4 KiB-aligned backing so alignment checks behave like real host allocations.
        backing = (ctypes.c_int8 * (num_bytes + 4096))()
        base = ctypes.addressof(backing)
        aligned = (base + 4095) & ~4095
        self._live_buffers[aligned] = backing
        return aligned

    def free_host(self, addr: int) -> int:
        self.freed_addrs.append(addr)
        self._live_buffers.pop(addr, None)
        return 0

    def as_runtime(self) -> cpu_npu_mod._AclHostRuntime:
        return cpu_npu_mod._AclHostRuntime(
            malloc_host=self.malloc_host,
            free_host=self.free_host,
        )


def test_single_slab_layout_alignment_non_overlap_and_last_view_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeAclHostRuntime()
    monkeypatch.setattr(cpu_npu_mod, "_get_acl_host_runtime", fake.as_runtime)

    page_sizes = [131072, 49152, 1024, 65536]
    num_blocks = 3
    tensors = cpu_npu_mod._allocate_private_cpu_tensors(
        num_cpu_blocks=num_blocks,
        cpu_page_sizes=page_sizes,
        pin_memory=True,
    )

    assert len(fake.alloc_calls) == 1
    assert len(tensors) == len(page_sizes)
    assert fake.freed_addrs == []

    # Verify shapes, contiguity, alignment, non-overlapping ranges, and isolated writes.
    ranges: list[tuple[int, int]] = []
    for idx, (tensor, page_size) in enumerate(zip(tensors, page_sizes)):
        assert tensor.dtype == torch.int8
        assert tensor.device.type == "cpu"
        assert tensor.shape == (num_blocks, page_size)
        assert tensor.is_contiguous()
        ptr = tensor.data_ptr()
        assert ptr % cpu_npu_mod._EXACT_PINNED_VIEW_ALIGNMENT == 0
        nbytes = num_blocks * page_size
        ranges.append((ptr, ptr + nbytes))
        tensor.fill_(idx + 11)
    del tensor

    ranges.sort()
    for (lo1, hi1), (lo2, _hi2) in zip(ranges, ranges[1:]):
        assert hi1 <= lo2

    for idx, view in enumerate(tensors):
        assert torch.all(view == (idx + 11))
    del view

    # Retaining a single view must keep the backing slab alive.
    keeper = tensors[-1]
    tensors.clear()
    gc.collect()
    assert fake.freed_addrs == []
    assert torch.all(keeper == (len(page_sizes) - 1 + 11))

    # Dropping the final view must release the slab exactly once.
    del keeper
    gc.collect()
    assert len(fake.freed_addrs) == 1


def test_frombuffer_failure_releases_exactly_once_without_double_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeAclHostRuntime()

    def _broken_frombuffer(*args, **kwargs):
        raise RuntimeError("boom in frombuffer")

    monkeypatch.setattr(torch, "frombuffer", _broken_frombuffer)

    with pytest.raises(RuntimeError, match="boom in frombuffer"):
        cpu_npu_mod._allocate_exact_pinned_buffer(8192, fake.as_runtime())

    gc.collect()
    assert len(fake.alloc_calls) == 1
    assert len(fake.freed_addrs) == 1


def test_single_slab_failure_falls_back_to_per_tensor_exact_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reject the combined slab (20480 B) but accept each individual tensor (8192 B each).
    fake = _FakeAclHostRuntime(fail_above_bytes=12288)
    monkeypatch.setattr(cpu_npu_mod, "_get_acl_host_runtime", fake.as_runtime)

    tensors = cpu_npu_mod._allocate_private_cpu_tensors(
        num_cpu_blocks=2,
        cpu_page_sizes=[4096, 4096],
        pin_memory=True,
    )

    # Call 0: single slab (failed), calls 1 & 2: per-tensor exact allocations.
    assert len(fake.alloc_calls) == 3
    assert len(tensors) == 2
    assert fake.freed_addrs == []

    tensors[0].fill_(3)
    tensors[1].fill_(5)
    assert torch.all(tensors[0] == 3)
    assert torch.all(tensors[1] == 5)

    tensors.clear()
    gc.collect()
    assert len(fake.freed_addrs) == 2


def test_per_tensor_partial_failure_cleans_up_and_falls_back_to_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Call 0 (single slab) fails via size limit, call 1 succeeds, call 2 fails -> fallback to torch.
    fake = _FakeAclHostRuntime(fail_above_bytes=12288, fail_at_call=2)
    monkeypatch.setattr(cpu_npu_mod, "_get_acl_host_runtime", fake.as_runtime)
    torch_calls: list[tuple[tuple[int, int], bool]] = []
    freed_at_fallback_entry: list[int] = []
    real_zeros = torch.zeros

    def _spy_zeros(shape, *, dtype=None, device=None, pin_memory=False):
        freed_at_fallback_entry.append(len(fake.freed_addrs))
        torch_calls.append((tuple(shape), bool(pin_memory)))
        return real_zeros(shape, dtype=dtype, device=device, pin_memory=False)

    monkeypatch.setattr(torch, "zeros", _spy_zeros)

    tensors = cpu_npu_mod._allocate_private_cpu_tensors(
        num_cpu_blocks=2,
        cpu_page_sizes=[4096, 4096],
        pin_memory=True,
    )
    gc.collect()

    # The partial per-tensor allocation from call 1 must already be freed BEFORE
    # entering the PyTorch fallback path (not merely after the function returns).
    assert freed_at_fallback_entry == [1, 1]
    assert len(fake.freed_addrs) == 1
    assert torch_calls == [((2, 4096), True), ((2, 4096), True)]
    assert len(tensors) == 2


def test_worker_shutdown_releases_exact_slab_and_preserves_external_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeAclHostRuntime()
    pinned_registrations: list[bool] = []
    monkeypatch.setattr(cpu_npu_mod, "_get_acl_host_runtime", fake.as_runtime)
    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: True)
    monkeypatch.setattr(cpu_npu_mod, "register_pinned_host_memory", lambda: pinned_registrations.append(True))

    class _FakeHandler:
        def __init__(self, **kwargs):
            self.cpu_tensors = list(kwargs["cpu_tensors"])

        def shutdown(self):
            self.cpu_tensors = []

    monkeypatch.setattr(cpu_npu_mod, "SingleDirectionNPUOffloadingHandler", _FakeHandler)

    kv_caches = SimpleNamespace(
        tensors=[
            SimpleNamespace(page_size_bytes=2048, tensor=torch.empty((4, 2048), dtype=torch.int8)),
            SimpleNamespace(page_size_bytes=4096, tensor=torch.empty((4, 4096), dtype=torch.int8)),
        ],
        group_data_refs=[],
    )

    # Case 1: normal shutdown releases slab immediately.
    worker = cpu_npu_mod.NPUOffloadingWorker(
        kv_caches=kv_caches,
        blocks_per_chunk=2,
        num_cpu_blocks=3,
    )
    assert len(fake.alloc_calls) == 1
    assert fake.freed_addrs == []
    assert len(pinned_registrations) == 1

    worker.shutdown()
    gc.collect()
    assert len(fake.freed_addrs) == 1

    # Case 2: if an external view outlives shutdown(), backing stays alive until view drops.
    worker2 = cpu_npu_mod.NPUOffloadingWorker(
        kv_caches=kv_caches,
        blocks_per_chunk=2,
        num_cpu_blocks=3,
    )
    assert len(pinned_registrations) == 2
    leaked_view = worker2._load_handler.cpu_tensors[0]  # type: ignore[attr-defined]
    leaked_view.fill_(42)
    worker2.shutdown()
    gc.collect()
    assert len(fake.freed_addrs) == 1
    assert torch.all(leaked_view == 42)

    del leaked_view
    gc.collect()
    assert len(fake.freed_addrs) == 2


def test_worker_validation_failure_does_not_allocate_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeAclHostRuntime()
    pinned_registrations: list[bool] = []
    monkeypatch.setattr(cpu_npu_mod, "_get_acl_host_runtime", fake.as_runtime)
    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: True)
    monkeypatch.setattr(cpu_npu_mod, "register_pinned_host_memory", lambda: pinned_registrations.append(True))

    kv_caches = SimpleNamespace(
        tensors=[
            SimpleNamespace(page_size_bytes=2048, tensor=torch.empty((4, 2048), dtype=torch.int8)),
            # Second tensor fails validation (wrong dtype)
            SimpleNamespace(page_size_bytes=2048, tensor=torch.empty((4, 2048), dtype=torch.float16)),
        ],
        group_data_refs=[],
    )

    with pytest.raises(ValueError, match="two-dimensional int8"):
        cpu_npu_mod.NPUOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=1,
            num_cpu_blocks=2,
        )

    assert fake.alloc_calls == []
    assert pinned_registrations == []


def test_free_exact_pinned_ptr_survives_shutdown_cleared_globals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finalizer must not raise when module-level sys/logger are cleared at shutdown."""
    monkeypatch.setattr(cpu_npu_mod, "sys", None)
    monkeypatch.setattr(cpu_npu_mod, "logger", None)

    cpu_npu_mod._free_exact_pinned_ptr(0x1000, lambda _addr: 1)

    def _boom(_addr: int) -> int:
        raise RuntimeError("driver already unloaded")

    cpu_npu_mod._free_exact_pinned_ptr(0x2000, _boom)
