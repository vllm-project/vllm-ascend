# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for hugepage HostUvaBuffer and SharedUvaBuffer backing."""

import ctypes
import errno
import io
import logging
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram import npu


@pytest.fixture
def host_lib(monkeypatch):
    def devptr(pointer, output, flags):
        output._obj.value = pointer.value
        return 0

    lib = SimpleNamespace(
        aclrtMallocHost=Mock(return_value=1),
        aclrtFreeHost=Mock(return_value=0),
        aclrtHostRegisterV2=Mock(return_value=0),
        aclrtHostGetDevicePointer=Mock(side_effect=devptr),
        aclrtHostUnregister=Mock(return_value=0),
    )
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    return lib


def _read_vmflags(addr: int) -> set[str]:
    with open("/proc/self/smaps", encoding="utf-8") as f:
        in_vma = False
        for line in f:
            head = line.split(maxsplit=1)[0]
            if "-" in head and not head.endswith(":"):
                start, end = (int(x, 16) for x in head.split("-", 1))
                in_vma = start <= addr < end
            elif in_vma and line.startswith("VmFlags:"):
                return set(line.split()[1:])
    return set()


@pytest.fixture
def single_rank_group(monkeypatch):
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(npu.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, **kw: errors.__setitem__(0, error))
    return SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=1)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    ("size", "disable_1g", "expected_hugetlb"),
    [
        ((2 << 20) - 64, False, []),
        (2 << 20, False, [npu._HUGE_2M]),
        (1 << 30, False, [npu._HUGE_1G, npu._HUGE_2M]),
        (1 << 30, True, [npu._HUGE_2M]),
    ],
)
def test_uva_fallback_order(host_lib, single_rank_group, monkeypatch, shared, size, disable_1g, expected_hugetlb):
    monkeypatch.setenv("VLLM_ASCEND_ENGRAM_DISABLE_HUGE1G", "1" if disable_1g else "0")
    tried: list[int] = []

    if shared:
        monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda page_size, sz: tried.append(page_size) and None)
        monkeypatch.setattr(npu, "_populate_thp", Mock(side_effect=OSError(errno.ENOMEM, "oom")))
        monkeypatch.setattr(npu.shared_memory, "SharedMemory", Mock(side_effect=RuntimeError("legacy-shm")))
        with pytest.raises(RuntimeError, match="legacy-shm"):
            npu.SharedUvaBuffer((size,), torch.int8, "cpu", single_rank_group, "_codes_uva", torch.nn.Module())
    else:
        def fake_alloc(sz, hugepage_size=None):
            tried.append(hugepage_size)
            raise RuntimeError("no hugetlb")

        monkeypatch.setattr(npu, "alloc_host_buffer", fake_alloc)
        monkeypatch.setattr(npu, "_populate_thp", Mock(side_effect=OSError(errno.EFAULT, "efault")))
        host_lib.aclrtMallocHost.side_effect = RuntimeError("legacy-malloc")
        with pytest.raises(RuntimeError, match="legacy-malloc"):
            npu.HostUvaBuffer((size,), torch.int8, "cpu", "_codes_uva", torch.nn.Module())

    assert tried == expected_hugetlb


def test_populate_thp_propagates_resource_errors():
    fake_mm = SimpleNamespace(madvise=Mock(side_effect=OSError(errno.ENOMEM, "oom")))
    with pytest.raises(OSError) as caught:
        npu._populate_thp(fake_mm, 0, npu._HUGE_2M)
    assert caught.value.errno == errno.ENOMEM


def test_host_hugetlb_registration(host_lib, monkeypatch):
    logical_bytes, mapped_bytes = 3 << 20, 4 << 20
    backing = torch.zeros(mapped_bytes, dtype=torch.int8)
    monkeypatch.setattr(npu, "alloc_host_buffer", Mock(return_value=backing))

    shape = (logical_bytes // 2 // 64, 64)
    buf = npu.HostUvaBuffer(shape, torch.bfloat16, "cpu", "_codes_uva", torch.nn.Module())
    assert buf.tensor is not None and buf.tensor.shape == shape and buf.tensor.dtype == torch.bfloat16
    assert buf.tensor.data_ptr() == backing.data_ptr()
    assert host_lib.aclrtHostRegisterV2.call_args.args[:2] == (buf.pointer, mapped_bytes)
    host_lib.aclrtMallocHost.assert_not_called()

    host_lib.aclrtHostUnregister.side_effect = [1, 0]
    with pytest.raises(RuntimeError, match="aclrtHostUnregister failed"):
        buf.close()
    assert buf.tensor is not None and buf.pointer.value == backing.data_ptr()
    buf.close()
    buf.close()
    assert buf.tensor is None and not buf.pointer.value
    host_lib.aclrtFreeHost.assert_not_called()


def test_memfd_hugetlb_reservation(monkeypatch):
    events, closed_fds = [], []
    real_fd = os.memfd_create("fake-huge", os.MFD_CLOEXEC)
    os.ftruncate(real_fd, 4 << 20)
    real_close, real_mmap = os.close, mmap.mmap
    monkeypatch.setattr(npu.os, "memfd_create", Mock(side_effect=[101, real_fd]))
    monkeypatch.setattr(npu.os, "close", lambda fd: closed_fds.append(fd) if fd == 101 else real_close(fd))
    monkeypatch.setattr(
        npu,
        "_libc",
        lambda: SimpleNamespace(
            fallocate=lambda fd, mode, off, ln: (events.append(("fallocate", ln)), -1 if fd == 101 else 0)[1]
        ),
    )
    monkeypatch.setattr(
        npu.mmap,
        "mmap",
        lambda fd, ln, **kw: (events.append(("mmap", ln)), real_mmap(fd, ln, flags=mmap.MAP_SHARED))[1],
    )

    assert npu._try_create_hugetlb_memfd(npu._HUGE_2M, 3 << 20) is None
    assert closed_fds == [101] and events == [("fallocate", 4 << 20)]

    res = npu._try_create_hugetlb_memfd(npu._HUGE_2M, 3 << 20)
    assert res is not None
    fd, mm = res
    assert events == [("fallocate", 4 << 20), ("fallocate", 4 << 20), ("mmap", 4 << 20)]
    mm.close()
    real_close(fd)


def test_host_thp_registration(host_lib, monkeypatch):
    events: list[str] = []
    orig_collapse = npu._collapse_thp
    monkeypatch.setattr(npu, "alloc_host_buffer", Mock(side_effect=RuntimeError("no hugetlb")))
    monkeypatch.setattr(
        npu, "_collapse_thp", lambda mm, off, sz: (events.append("collapse"), orig_collapse(mm, off, sz))
    )
    host_lib.aclrtHostRegisterV2.side_effect = lambda ptr, sz, flags: (events.append("register"), 0)[1]

    buf = npu.HostUvaBuffer((3 << 10, 1024), torch.int8, "cpu", "_codes_uva", torch.nn.Module())
    try:
        assert buf.pointer.value % npu._HUGE_2M == 0
        assert host_lib.aclrtHostRegisterV2.call_args.args[1] == 4 << 20
        assert events == ["collapse", "register"]
        assert {"dc", "dd", "hg"}.issubset(_read_vmflags(buf.pointer.value))
        buf.tensor[0, 0] = 42
        assert int(buf.tensor[0, 0].item()) == 42
    finally:
        buf.close()


def test_shared_memfd_mapping(host_lib, monkeypatch):
    payload_ready, attached = threading.Event(), threading.Barrier(2)
    broadcast_values, pop_calls, col_calls = [], [], []
    orig_pop, orig_col = npu._populate_thp, npu._collapse_thp

    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda *a: None)
    monkeypatch.setattr(npu, "_populate_thp", lambda mm, off, sz: (pop_calls.append(sz), orig_pop(mm, off, sz)))
    monkeypatch.setattr(npu, "_collapse_thp", lambda mm, off, sz: (col_calls.append(sz), orig_col(mm, off, sz)))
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
        return npu.SharedUvaBuffer((3 << 10, 1024), torch.int8, "cpu", group, "_codes_uva", torch.nn.Module())

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader, follower = list(pool.map(create, (0, 1)))
    try:
        assert pop_calls == [4 << 20] and col_calls == [4 << 20]
        assert leader.shm is not None and leader.shm.name.startswith("memfd:thp2m:4194304:")
        assert follower.shm is not None and follower.shm.name == leader.shm.name
        assert [c.args[1] for c in host_lib.aclrtHostRegisterV2.call_args_list] == [4 << 20, 4 << 20]
        assert not os.path.exists(broadcast_values[0].split(":", 3)[3])
        for buf in (leader, follower):
            assert buf.pointer.value % npu._HUGE_2M == 0
            assert {"dc", "dd", "hg"}.issubset(_read_vmflags(buf.pointer.value))
        leader.tensor[0, 0], leader.tensor[-1, -1] = 99, 77
        assert int(follower.tensor[0, 0].item()) == 99 and int(follower.tensor[-1, -1].item()) == 77
    finally:
        leader.close()
        follower.close()


def test_memfd_cleanup_retry(host_lib, single_rank_group, monkeypatch):
    host_lib.aclrtHostGetDevicePointer.side_effect = lambda *a: 1
    host_lib.aclrtHostUnregister.side_effect = [1, 0]
    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda *a: None)

    with pytest.raises(npu.HostUvaBufferCleanupError, match="cleanup failed") as caught:
        npu.SharedUvaBuffer((3 << 10, 1024), torch.int8, "cpu", single_rank_group, "_codes_uva", torch.nn.Module())

    owner = caught.value.host_buffer
    assert owner.pointer.value and owner.shm is not None
    assert not os.path.exists(owner.shm.name.split(":", 3)[3])
    owner.close()
    owner.close()
    assert owner.shm is None and not owner.pointer.value


@pytest.mark.parametrize(("arch", "syscalls"), [("x86_64", (239, 238)), ("aarch64", (236, 237))])
@pytest.mark.parametrize(("orig_mode", "orig_mask_bits", "restore_rc"), [(2, 0b01, 0), (0, 0, -1)])
def test_interleave_mempolicy(monkeypatch, caplog, arch, syscalls, orig_mode, orig_mask_bits, restore_rc):
    sys_get, sys_set = syscalls
    seen: list[tuple[int, int, int]] = []

    def fake_syscall(nr, *args):
        nr_val = nr.value
        if nr_val == sys_get:
            flags = args[4].value
            mask = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_ulong))
            if flags == npu._MPOL_F_MEMS_ALLOWED:
                mask[0] = 0b11
            else:
                ctypes.cast(args[0], ctypes.POINTER(ctypes.c_int))[0] = orig_mode
                mask[0] = orig_mask_bits
            seen.append((nr_val, flags, mask[0]))
            return 0
        assert nr_val == sys_set
        mode_val = args[0].value
        mask_val = (
            0 if isinstance(args[1], ctypes.c_void_p) else ctypes.cast(args[1], ctypes.POINTER(ctypes.c_ulong))[0]
        )
        seen.append((nr_val, mode_val, mask_val))
        return restore_rc if len(seen) == 4 else 0

    monkeypatch.setattr(npu.platform, "machine", lambda: arch)
    monkeypatch.setattr(npu, "_libc", lambda: SimpleNamespace(syscall=fake_syscall))
    caplog.set_level(logging.WARNING, logger=npu.logger.name)

    with pytest.raises(RuntimeError, match="boom"), npu._interleave_mempolicy():
        raise RuntimeError("boom")

    assert seen == [
        (sys_get, 0, orig_mask_bits),
        (sys_get, npu._MPOL_F_MEMS_ALLOWED, 0b11),
        (sys_set, npu._MPOL_INTERLEAVE, 0b11),
        (sys_set, orig_mode, orig_mask_bits),
    ]
    assert any("Failed to restore NUMA mempolicy" in r.message for r in caplog.records) is (restore_rc != 0)


@pytest.mark.parametrize(
    ("shared", "smaps_text", "expect_warn"),
    [
        (True, "7f0000000000-7f0000400000 rw-s 0 0:1 1 /m\nShmemPmdMapped: 0 kB\n", True),
        (False, "7f0000000000-7f0000400000 rw-p 0 0:0 0\nAnonHugePages: 4096 kB\n", False),
        (False, None, False),
    ],
)
def test_hugepage_coverage_warning(monkeypatch, caplog, shared, smaps_text, expect_warn):
    def fake_open(*args, **kwargs):
        if smaps_text is None:
            raise OSError("unreadable")
        return io.StringIO(smaps_text)

    monkeypatch.setattr(npu, "open", fake_open, raising=False)
    caplog.set_level(logging.WARNING, logger=npu.logger.name)
    npu._check_thp_coverage(0x7F0000000000, 4 << 20, shared=shared)
    assert any(r.levelno == logging.WARNING for r in caplog.records) is expect_warn
