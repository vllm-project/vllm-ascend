# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for hugepage HostUvaBuffer and SharedUvaBuffer backing."""

import ctypes
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram import npu


def _fake_host_lib(*, register_rc: int = 0, devptr_rc: int = 0, unregister_rc: int = 0):
    calls: list[tuple[str, int, int]] = []

    def register(pointer, size, flags):
        calls.append(("register", pointer.value, size))
        return register_rc

    def devptr(pointer, output, flags):
        calls.append(("devptr", pointer.value, 0))
        output._obj.value = pointer.value
        return devptr_rc

    def unregister(pointer):
        calls.append(("unregister", pointer.value, 0))
        return unregister_rc

    lib = SimpleNamespace(
        aclrtMallocHost=Mock(return_value=1),
        aclrtFreeHost=Mock(return_value=0),
        aclrtHostRegisterV2=Mock(side_effect=register),
        aclrtHostGetDevicePointer=Mock(side_effect=devptr),
        aclrtHostUnregister=Mock(side_effect=unregister),
    )
    return lib, calls


def _read_vmflags_for_addr(addr: int) -> set[str]:
    with open("/proc/self/smaps", encoding="utf-8") as f:
        in_vma = False
        for line in f:
            head = line.split(maxsplit=1)[0]
            if "-" in head:
                start_s, end_s = head.split("-", 1)
                try:
                    start, end = int(start_s, 16), int(end_s, 16)
                except ValueError:
                    in_vma = False
                    continue
                in_vma = start <= addr < end
            elif in_vma and line.startswith("VmFlags:"):
                return set(line.split()[1:])
    return set()


@pytest.mark.parametrize("disable_1g", [False, True])
def test_host_uva_hugepage_fallback_order(monkeypatch, disable_1g):
    attempts: list[int | None] = []
    if disable_1g:
        monkeypatch.setenv("VLLM_ASCEND_ENGRAM_DISABLE_HUGE1G", "1")
    else:
        monkeypatch.delenv("VLLM_ASCEND_ENGRAM_DISABLE_HUGE1G", raising=False)

    def fake_alloc(nbytes, hugepage_size=None):
        attempts.append(hugepage_size)
        raise RuntimeError("no hugepages")

    monkeypatch.setattr(npu, "alloc_host_buffer", fake_alloc)
    monkeypatch.setattr(npu, "_mmap_aligned", Mock(side_effect=OSError("no mmap")))
    lib, _ = _fake_host_lib()
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)

    # 1 GiB logical size triggers 1 GiB -> 2 MiB -> THP -> aclrtMallocHost fallback.
    buf = object.__new__(npu.HostUvaBuffer)
    buf._backing_tensor = None
    buf._mmap_ptr = 0
    buf._mmap_size = 0
    buf.pointer = ctypes.c_void_p()
    buf.tensor = None
    registered_size, kind = buf._allocate_hugepage_backing((1 << 30,), torch.int8, 1 << 30)
    assert kind == ""
    assert registered_size == (1 << 30)
    expected = [npu._HUGE_2M] if disable_1g else [npu._HUGE_1G, npu._HUGE_2M]
    assert attempts == expected


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16, torch.float8_e4m3fn])
def test_host_uva_hugetlb_reuses_alloc_host_buffer_and_retry_cleanup(monkeypatch, dtype):
    elem_size = torch.empty((), dtype=dtype).element_size()
    # 3 MiB logical payload backed by a 4 MiB HugeTLB buffer (non-page-multiple payload).
    logical_bytes = 3 << 20
    mapped_bytes = 4 << 20
    backing = torch.zeros(mapped_bytes, dtype=torch.int8)
    lib, calls = _fake_host_lib()
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu, "alloc_host_buffer", Mock(return_value=backing))
    monkeypatch.setattr(npu, "_check_host_pages", Mock())

    owner = torch.nn.Module()
    shape = (logical_bytes // elem_size // 64, 64)
    buf = npu.HostUvaBuffer(shape, dtype, "cpu", "_codes_uva", owner)
    assert buf.tensor is not None
    assert buf.tensor.shape == shape
    assert buf.tensor.dtype == dtype
    assert buf.tensor.data_ptr() == backing.data_ptr()
    # Registered length must be the full aligned backing size, not unaligned logical size.
    assert calls[0] == ("register", backing.data_ptr(), mapped_bytes)
    lib.aclrtMallocHost.assert_not_called()

    # Unregister failure keeps backing alive so close() stays retryable.
    lib.aclrtHostUnregister.side_effect = [1, 0]
    with pytest.raises(RuntimeError, match="aclrtHostUnregister failed"):
        buf.close()
    assert buf._backing_tensor is backing and buf.pointer.value == backing.data_ptr()
    buf.close()
    buf.close()
    assert buf._backing_tensor is None and not buf.pointer.value
    lib.aclrtFreeHost.assert_not_called()


def test_host_uva_real_thp2m_mapping_vmflags_and_pre_pin_collapse(monkeypatch):
    events: list[str] = []
    orig_collapse = npu._collapse_thp

    def tracked_collapse(ptr, size):
        events.append("collapse")
        return orig_collapse(ptr, size)

    lib, calls = _fake_host_lib()
    orig_register = lib.aclrtHostRegisterV2.side_effect

    def tracked_register(ptr, size, flags):
        events.append("register")
        return orig_register(ptr, size, flags)

    lib.aclrtHostRegisterV2.side_effect = tracked_register
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu, "alloc_host_buffer", Mock(side_effect=RuntimeError("no hugetlb")))
    monkeypatch.setattr(npu, "_collapse_thp", tracked_collapse)

    owner = torch.nn.Module()
    buf = npu.HostUvaBuffer((1024, 2048), torch.int8, "cpu", "_codes_uva", owner)
    try:
        assert buf.pointer.value % npu._HUGE_2M == 0
        assert calls[0] == ("register", buf.pointer.value, npu._HUGE_2M)
        assert events == ["collapse", "register"]
        vmflags = _read_vmflags_for_addr(buf.pointer.value)
        assert {"dc", "dd", "hg"}.issubset(vmflags), f"unexpected VmFlags: {vmflags}"
        buf.tensor[0, 0] = 42
        assert int(buf.tensor[0, 0].item()) == 42
    finally:
        buf.close()
        buf.close()
    assert buf._mmap_ptr == 0 and not buf.pointer.value


@pytest.mark.parametrize("disable_1g", [False, True])
def test_shared_memfd_fallback_order(monkeypatch, disable_1g):
    if disable_1g:
        monkeypatch.setenv("VLLM_ASCEND_ENGRAM_DISABLE_HUGE1G", "1")
    else:
        monkeypatch.delenv("VLLM_ASCEND_ENGRAM_DISABLE_HUGE1G", raising=False)

    tried: list[int] = []

    def fake_try_hugetlb(name, huge_flag, aligned_size):
        tried.append(huge_flag)
        return None

    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", fake_try_hugetlb)
    monkeypatch.setattr(npu.os, "memfd_create", Mock(side_effect=OSError("no memfd")))

    result = npu._create_shared_memfd_backing(1 << 30)
    assert result is None
    expected = [npu._MFD_HUGE_2MB] if disable_1g else [npu._MFD_HUGE_1GB, npu._MFD_HUGE_2MB]
    assert tried == expected


def test_shared_uva_real_memfd_multi_rank_leader_only_populate(monkeypatch):
    payload_ready = threading.Event()
    attached = threading.Barrier(2)
    broadcast_values: list[str] = []
    populate_calls: list[int] = []
    collapse_calls: list[int] = []

    orig_populate = npu._populate_mapping
    orig_collapse = npu._collapse_thp

    def tracked_populate(ptr, size):
        populate_calls.append(size)
        return orig_populate(ptr, size)

    def tracked_collapse(ptr, size):
        collapse_calls.append(size)
        return orig_collapse(ptr, size)

    lib, _ = _fake_host_lib()
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda *args, **kwargs: None)
    monkeypatch.setattr(npu, "_populate_mapping", tracked_populate)
    monkeypatch.setattr(npu, "_collapse_thp", tracked_collapse)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "barrier", lambda group: attached.wait(timeout=10))
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, group: None)

    def broadcast(payload, src, group):
        if payload[0] is None:
            assert payload_ready.wait(timeout=10)
            payload[0] = broadcast_values[0]
        else:
            broadcast_values.append(payload[0])
            payload_ready.set()

    monkeypatch.setattr(npu.dist, "broadcast_object_list", broadcast)

    def create(rank):
        group = SimpleNamespace(cpu_group=None, rank_in_group=rank, world_size=2)
        return npu.SharedUvaBuffer((1024, 2048), torch.int8, "cpu", group, "_codes_uva", torch.nn.Module())

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader, follower = list(pool.map(create, (0, 1)))
    try:
        # Only rank 0 populates & collapses; follower never duplicates faulting.
        assert populate_calls == [npu._HUGE_2M]
        assert collapse_calls == [npu._HUGE_2M]
        assert leader.shm is not None and leader.shm.name.startswith("memfd:thp2m:")
        assert follower.shm is not None and follower.shm.name == leader.shm.name
        assert leader.pointer.value % npu._HUGE_2M == 0
        assert follower.pointer.value % npu._HUGE_2M == 0
        # Leader closed its creator fd after barrier.
        proc_fd_path = broadcast_values[0].split(":", 3)[3]
        assert not os.path.exists(proc_fd_path)
        for buf in (leader, follower):
            vmflags = _read_vmflags_for_addr(buf.pointer.value)
            assert {"dc", "dd", "hg"}.issubset(vmflags), f"unexpected VmFlags: {vmflags}"
        # Both ranks observe the same shared pages.
        leader.tensor[0, 0] = 99
        leader.tensor[-1, -1] = 77
        assert int(follower.tensor[0, 0].item()) == 99
        assert int(follower.tensor[-1, -1].item()) == 77
    finally:
        leader.close()
        follower.close()
        leader.close()
        follower.close()


def test_shared_uva_memfd_failed_unregister_retains_mapping_for_retry(monkeypatch):
    lib, _ = _fake_host_lib(devptr_rc=1, unregister_rc=1)
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda *args, **kwargs: None)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(npu.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, **kw: errors.__setitem__(0, error))

    group = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=1)
    with pytest.raises(npu.HostUvaBufferCleanupError, match="cleanup failed") as caught:
        npu.SharedUvaBuffer((1024, 2048), torch.int8, "cpu", group, "_codes_uva", torch.nn.Module())

    owner = caught.value.host_buffer
    assert owner.pointer.value and owner.shm is not None
    # Creator fd was unlinked (closed) immediately on rollback.
    assert owner.shm._fd == -1

    lib.aclrtHostUnregister.side_effect = lambda ptr: 0
    owner.close()
    owner.close()
    assert owner.shm is None and not owner.pointer.value


@pytest.mark.parametrize(
    ("arch", "expected_syscalls"),
    [("x86_64", (237, 239, 238)), ("aarch64", (235, 236, 237))],
)
def test_interleave_mempolicy_saves_and_restores_per_arch(monkeypatch, arch, expected_syscalls):
    _, sys_get, sys_set = expected_syscalls
    seen_calls: list[tuple[int, int]] = []

    def fake_syscall(nr, *args):
        nr_val = nr.value
        if nr_val == sys_get:
            flags = args[4].value
            if flags == npu._MPOL_F_MEMS_ALLOWED:
                mask = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_ulong))
                mask[0] = 0b11
            else:
                mode = ctypes.cast(args[0], ctypes.POINTER(ctypes.c_int))
                mask = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_ulong))
                mode[0] = 2  # MPOL_BIND
                mask[0] = 0b01
            seen_calls.append((nr_val, flags))
            return 0
        if nr_val == sys_set:
            seen_calls.append((nr_val, args[0].value))
            return 0
        raise AssertionError(f"unexpected syscall {nr_val}")

    monkeypatch.setattr(npu.platform, "machine", lambda: arch)
    monkeypatch.setattr(npu, "_libc", lambda: SimpleNamespace(syscall=fake_syscall))

    with pytest.raises(RuntimeError, match="boom"), npu._interleave_mempolicy():
        raise RuntimeError("boom")

    assert seen_calls == [
        (sys_get, 0),
        (sys_get, npu._MPOL_F_MEMS_ALLOWED),
        (sys_set, npu._MPOL_INTERLEAVE),
        (sys_set, 2),
    ]


def test_check_host_pages_warns_on_low_hugepage_coverage(monkeypatch, tmp_path, caplog):
    smaps = tmp_path / "smaps"
    smaps.write_text(
        "7f0000000000-7f0000400000 rw-s 00000000 00:01 123 /memfd:engram-thp\n"
        "Size:               4096 kB\n"
        "KernelPageSize:        4 kB\n"
        "ShmemPmdMapped:        0 kB\n",
        encoding="utf-8",
    )
    numa_maps = tmp_path / "numa_maps"
    numa_maps.write_text("7f0000000000 interleave:0-1 file=/memfd:engram-thp N0=512 N1=512\n", encoding="utf-8")

    real_open = open

    def fake_open(path, *args, **kwargs):
        if path == "/proc/self/smaps":
            return real_open(smaps, *args, **kwargs)
        if path == "/proc/self/numa_maps":
            return real_open(numa_maps, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    caplog.set_level(logging.INFO, logger=npu.logger.name)

    npu._check_host_pages(0x7F0000000000, 4 << 20, 4 << 20, "thp2m", shared=True)

    assert any("hugepage_coverage=0.0%" in rec.message and "N" not in rec.message for rec in caplog.records)
    assert any(rec.levelno == logging.WARNING and "only got 0.0% hugepages" in rec.message for rec in caplog.records)
