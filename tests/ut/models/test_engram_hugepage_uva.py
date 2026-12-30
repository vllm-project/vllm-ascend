# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for hugepage HostUvaBuffer and SharedUvaBuffer backing."""

import ctypes
import errno
import gc
import io
import logging
import mmap
import os
import threading
import weakref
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
            parts = line.split(maxsplit=1)
            if not parts:
                continue
            head = parts[0]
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
    ("size", "expected_hugetlb"),
    [
        ((2 << 20) - 64, []),
        (2 << 20, [npu._HUGE_2M]),
        (1 << 30, [npu._HUGE_1G, npu._HUGE_2M]),
    ],
)
def test_uva_fallback_order(host_lib, single_rank_group, monkeypatch, shared, size, expected_hugetlb):
    tried: list[int] = []

    if shared:
        monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda page_size, sz: tried.append(page_size) and None)
        monkeypatch.setattr(npu, "_prefer_shm_thp", lambda sz: False)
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


@pytest.mark.parametrize("err", [errno.ENOMEM, errno.EFAULT])
def test_populate_thp_propagates_resource_errors(err):
    fake_mm = SimpleNamespace(madvise=Mock(side_effect=OSError(err, os.strerror(err))))
    with pytest.raises(OSError) as caught:
        npu._populate_thp(fake_mm, 0, npu._HUGE_2M)
    assert caught.value.errno == err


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


def test_host_thp_registration_and_alias_lifetime(host_lib, monkeypatch):
    events: list[str] = []
    orig_collapse = npu._collapse_thp
    monkeypatch.setattr(npu, "alloc_host_buffer", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(
        npu, "_collapse_thp", lambda mm, off, sz: (events.append("collapse"), orig_collapse(mm, off, sz))
    )
    host_lib.aclrtHostRegisterV2.side_effect = lambda ptr, sz, flags: (events.append("register"), 0)[1]

    buf = npu.HostUvaBuffer((3 << 10, 1024), torch.int8, "cpu", "_codes_uva", torch.nn.Module())
    alias = buf.tensor
    mm_ref = weakref.ref(buf._mmap)
    ext_view = memoryview(buf._mmap)
    assert buf.pointer.value % npu._HUGE_2M == 0
    assert host_lib.aclrtHostRegisterV2.call_args.args[1] == 4 << 20
    assert events == ["collapse", "register"]
    assert {"dc", "dd", "hg"}.issubset(_read_vmflags(buf.pointer.value))
    alias[0, 0] = 42

    # External tensor alias and memoryview are alive (mirrors close_host_offload):
    # close() must unregister once without BufferError and keep mapping valid until dropped.
    buf.close()
    buf.close()
    assert host_lib.aclrtHostUnregister.call_count == 1
    assert not buf.pointer.value and mm_ref() is not None
    assert int(alias[0, 0].item()) == 42

    ext_view.release()
    del ext_view, alias
    gc.collect()
    assert mm_ref() is None


def test_thp_alignment_uses_host_pmd_size(monkeypatch):
    # Simulate 64 KiB arm64 host (512 MiB PMD) with a lightweight 8 MiB PMD stand-in.
    pmd = 8 << 20
    monkeypatch.setattr(npu, "_thp_alignment", lambda: pmd)
    mm_big, _, aligned_big = npu._map_aligned_thp(pmd, populate=False)
    mm_small, _, aligned_small = npu._map_aligned_thp(4 << 20, populate=False)
    try:
        assert aligned_big % pmd == 0 and len(mm_big) == 2 * pmd
        assert aligned_small % npu._HUGE_2M == 0 and len(mm_small) == (4 << 20) + npu._HUGE_2M
    finally:
        mm_big.close()
        mm_small.close()


@pytest.mark.parametrize(
    ("shmem_enabled", "collapse_ok", "mounts", "free_bytes", "expected"),
    [
        ("always [never]\n", False, "tmpfs /dev/shm tmpfs rw,huge=advise 0 0\n", 8 << 20, True),
        ("always [never]\n", True, "tmpfs /dev/shm tmpfs rw,huge=advise 0 0\n", 8 << 20, False),
        ("[advise] never\n", False, "tmpfs /dev/shm tmpfs rw,huge=advise 0 0\n", 8 << 20, False),
        ("always [never]\n", False, "tmpfs /dev/shm tmpfs rw 0 0\n", 8 << 20, False),
        ("always [never]\n", False, "tmpfs /dev/shm tmpfs rw,huge=advise 0 0\n", 2 << 20, False),
    ],
)
def test_prefer_shm_thp_policy(monkeypatch, shmem_enabled, collapse_ok, mounts, free_bytes, expected):
    files = {
        "/sys/kernel/mm/transparent_hugepage/shmem_enabled": shmem_enabled,
        "/proc/self/mounts": mounts,
    }
    monkeypatch.setattr(npu, "open", lambda path, *a, **kw: io.StringIO(files[path]), raising=False)
    monkeypatch.setattr(npu, "_supports_madv_collapse", lambda: collapse_ok)
    monkeypatch.setattr(npu.shutil, "disk_usage", lambda path: SimpleNamespace(free=free_bytes))
    assert npu._prefer_shm_thp(4 << 20) is expected


@pytest.mark.parametrize("attach_error", [None, PermissionError, FileNotFoundError])
def test_shared_memfd_mapping_and_peer_fallback(host_lib, monkeypatch, attach_error):
    bcast_barrier, gather_barrier, final_barrier = (threading.Barrier(2) for _ in range(3))
    bcast_slot: list[str | None] = [None]
    gather_slots: list[str | None] = [None, None]
    broadcast_history: list[str] = []
    pop_calls, col_calls = [], []
    orig_pop, orig_col = npu._populate_thp, npu._collapse_thp

    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda *a: None)
    monkeypatch.setattr(npu, "_prefer_shm_thp", lambda sz: False)
    monkeypatch.setattr(npu, "_populate_thp", lambda mm, off, sz: (pop_calls.append(sz), orig_pop(mm, off, sz)))
    monkeypatch.setattr(npu, "_collapse_thp", lambda mm, off, sz: (col_calls.append(sz), orig_col(mm, off, sz)))
    if attach_error is not None:
        monkeypatch.setattr(npu, "_attach_shared_memfd_backing", Mock(side_effect=attach_error("blocked")))
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "barrier", lambda group: final_barrier.wait(timeout=10))

    def broadcast(payload, src, group):
        if payload[0] is not None:
            bcast_slot[0] = payload[0]
            broadcast_history.append(payload[0])
        bcast_barrier.wait(timeout=10)
        payload[0] = bcast_slot[0]
        bcast_barrier.wait(timeout=10)

    def all_gather(out, val, group):
        idx = 0 if threading.current_thread().name.endswith("_0") else 1
        gather_slots[idx] = val
        gather_barrier.wait(timeout=10)
        out[:] = list(gather_slots)
        gather_barrier.wait(timeout=10)

    monkeypatch.setattr(npu.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(npu.dist, "all_gather_object", all_gather)

    def create(rank):
        group = SimpleNamespace(cpu_group=None, rank_in_group=rank, world_size=2)
        return npu.SharedUvaBuffer((3 << 10, 1024), torch.int8, "cpu", group, "_codes_uva", torch.nn.Module())

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader, follower = list(pool.map(create, (0, 1)))

    # Creator memfd fd is always closed, whether kept or fallen back to SharedMemory
    # (in-process SharedMemory creation may reuse the freed numeric fd).
    memfd_path = broadcast_history[0].rsplit(":", 1)[1]
    if os.path.exists(memfd_path):
        assert "memfd:engram" not in os.readlink(memfd_path)
    assert pop_calls == [4 << 20] and col_calls == [4 << 20]
    assert host_lib.aclrtHostRegisterV2.call_count == 2
    leader.tensor[0, 0], leader.tensor[-1, -1] = 99, 77
    assert int(follower.tensor[0, 0].item()) == 99 and int(follower.tensor[-1, -1].item()) == 77

    if attach_error is None:
        assert leader.shm is not None and leader.shm.name.startswith("memfd:thp2m:4194304:")
        assert follower.shm is not None and follower.shm.name == leader.shm.name
        assert [c.args[1] for c in host_lib.aclrtHostRegisterV2.call_args_list] == [4 << 20, 4 << 20]
        for buf in (leader, follower):
            assert buf.pointer.value % npu._HUGE_2M == 0
            assert {"dc", "dd", "hg"}.issubset(_read_vmflags(buf.pointer.value))
        # Verify close() succeeds while an external tensor alias and memoryview are alive.
        alias = leader.tensor
        mm_ref = weakref.ref(leader.shm._mm)
        ext_view = memoryview(leader.shm._mm)
        leader.close()
        leader.close()
        follower.close()
        assert int(alias[0, 0].item()) == 99 and mm_ref() is not None
        ext_view.release()
        del ext_view, alias
        gc.collect()
        assert mm_ref() is None
    else:
        assert len(broadcast_history) == 2
        assert leader.shm is not None and not leader.shm.name.startswith("memfd:")
        assert follower.shm is not None and follower.shm.name == leader.shm.name
        assert [c.args[1] for c in host_lib.aclrtHostRegisterV2.call_args_list] == [3 << 20, 3 << 20]
        leader.close()
        follower.close()


def test_attach_memfd_rejects_identity_mismatch():
    fd = os.memfd_create("id-check", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, 2 << 20)
        bad_spec = f"memfd:thp2m:{2 << 20}:0:0:/proc/{os.getpid()}/fd/{fd}"
        with pytest.raises(PermissionError, match="identity mismatch"):
            npu._attach_shared_memfd_backing(bad_spec)
    finally:
        os.close(fd)


def test_memfd_cleanup_retry(host_lib, single_rank_group, monkeypatch):
    host_lib.aclrtHostGetDevicePointer.side_effect = lambda *a: 1
    host_lib.aclrtHostUnregister.side_effect = [1, 0]
    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda *a: None)
    monkeypatch.setattr(npu, "_prefer_shm_thp", lambda sz: False)

    with pytest.raises(npu.HostUvaBufferCleanupError, match="cleanup failed") as caught:
        npu.SharedUvaBuffer((3 << 10, 1024), torch.int8, "cpu", single_rank_group, "_codes_uva", torch.nn.Module())

    owner = caught.value.host_buffer
    assert owner.pointer.value and owner.shm is not None
    assert not os.path.exists(owner.shm.name.rsplit(":", 1)[1])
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
    ("shared", "pmd_size", "smaps_text", "expect_warn"),
    [
        (True, 2 << 20, "\n7f0000000000-7f0000400000 rw-s 0 0:1 1 /m\n   \nShmemPmdMapped: 0 kB\n", True),
        (False, 2 << 20, "7f0000000000-7f0000400000 rw-p 0 0:0 0\nAnonHugePages: 4096 kB\n", False),
        (True, 512 << 20, "7f0000000000-7f0000400000 rw-s 0 0:1 1 /m\nShmemPmdMapped: 0 kB\n", False),
        (False, 2 << 20, None, False),
    ],
)
def test_hugepage_coverage_warning(monkeypatch, caplog, shared, pmd_size, smaps_text, expect_warn):
    def fake_open(*args, **kwargs):
        if smaps_text is None:
            raise OSError("unreadable")
        return io.StringIO(smaps_text)

    monkeypatch.setattr(npu, "_thp_alignment", lambda: pmd_size)
    monkeypatch.setattr(npu, "open", fake_open, raising=False)
    caplog.set_level(logging.WARNING, logger=npu.logger.name)
    npu._check_thp_coverage(0x7F0000000000, 4 << 20, shared=shared)
    assert any(r.levelno == logging.WARNING for r in caplog.records) is expect_warn
