# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused unit tests for hugepage HostUvaBuffer and SharedUvaBuffer backing."""

import ctypes
import errno
import io
import logging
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


@pytest.fixture
def require_procfs_memfd():
    if not hasattr(os, "memfd_create"):
        pytest.skip("os.memfd_create unavailable")
    fd = peer_fd = -1
    try:
        fd = os.memfd_create("engram-probe-", os.MFD_CLOEXEC)
        peer_fd = os.open(f"/proc/{os.getpid()}/fd/{fd}", os.O_RDWR)
    except OSError as exc:
        pytest.skip(f"memfd/procfs unavailable: {exc}")
    finally:
        for desc in (peer_fd, fd):
            if desc >= 0:
                os.close(desc)


@pytest.fixture
def single_rank_group(monkeypatch):
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(npu.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, **kw: errors.__setitem__(0, error))
    return SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=1)


def test_fallback_order_and_hugetlb_registration(host_lib, single_rank_group, monkeypatch):
    # 1. _populate_thp propagates both ENOMEM and EFAULT (never falls back to page touching).
    for err in (errno.ENOMEM, errno.EFAULT):
        fake_mm = SimpleNamespace(madvise=Mock(side_effect=OSError(err, os.strerror(err))))
        with pytest.raises(OSError) as caught:
            npu._populate_thp(fake_mm, 0, npu._HUGE_2M)
        assert caught.value.errno == err

    # 2. Creator memfd fds close on fallocate, non-OSError populate, or spec failures.
    closed: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(npu.os, "memfd_create", Mock(return_value=101))
        mp.setattr(npu.os, "close", closed.append)
        mp.setattr(npu, "_libc", lambda: SimpleNamespace(fallocate=lambda *a: -1))
        assert npu._try_create_hugetlb_memfd(npu._HUGE_2M, 3 << 20) is None
    assert closed == [101]

    for err_hook, target_err in (
        ("_map_aligned_thp", RuntimeError("populate-boom")),
        ("_memfd_spec", OSError(errno.EBADF, "spec-boom")),
    ):
        closed.clear()
        fake_mm = SimpleNamespace(close=Mock())
        with monkeypatch.context() as mp:
            mp.setattr(npu, "_try_create_hugetlb_memfd", lambda *a: None)
            mp.setattr(npu, "_prefer_shm_thp", lambda sz: False)
            mp.setattr(npu.os, "memfd_create", Mock(return_value=202))
            mp.setattr(npu.os, "ftruncate", Mock())
            mp.setattr(npu.os, "close", closed.append)
            mp.setattr(npu, "_map_aligned_thp", Mock(return_value=(fake_mm, 0, 0)))
            mp.setattr(npu, "_check_thp_coverage", Mock())
            mp.setattr(npu, err_hook, Mock(side_effect=target_err))
            if isinstance(target_err, OSError):
                assert npu._create_shared_memfd_backing(3 << 20) is None
                fake_mm.close.assert_called_once()
            else:
                with pytest.raises(RuntimeError, match="populate-boom"):
                    npu._create_shared_memfd_backing(3 << 20)
        assert closed == [202]

    # 3. HostUvaBuffer: 1 GiB -> 2 MiB -> THP -> aclrtMallocHost, and < 2 MiB skips hugepages.
    tried: list[int | None] = []

    def fail_alloc(sz, hugepage_size=None):
        tried.append(hugepage_size)
        raise RuntimeError("no hugetlb")

    monkeypatch.setattr(npu, "alloc_host_buffer", fail_alloc)
    monkeypatch.setattr(npu, "_map_aligned_thp", Mock(side_effect=OSError(errno.EFAULT, "efault")))
    host_lib.aclrtMallocHost.side_effect = RuntimeError("legacy-malloc")
    with pytest.raises(RuntimeError, match="legacy-malloc"):
        npu.HostUvaBuffer((1 << 30,), torch.int8, "cpu", "_codes_uva", torch.nn.Module())
    assert tried == [npu._HUGE_1G, npu._HUGE_2M]

    tried.clear()
    with pytest.raises(RuntimeError, match="legacy-malloc"):
        npu.HostUvaBuffer(((2 << 20) - 64,), torch.int8, "cpu", "_codes_uva", torch.nn.Module())
    assert tried == []

    # 4. SharedUvaBuffer: 1 GiB -> 2 MiB -> THP -> SharedMemory.
    def fail_memfd(page_size, sz):
        tried.append(page_size)
        return None

    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", fail_memfd)
    monkeypatch.setattr(npu, "_prefer_shm_thp", lambda sz: False)
    monkeypatch.setattr(npu.shared_memory, "SharedMemory", Mock(side_effect=RuntimeError("legacy-shm")))
    with pytest.raises(RuntimeError, match="legacy-shm"):
        npu.SharedUvaBuffer((1 << 30,), torch.int8, "cpu", single_rank_group, "_codes_uva", torch.nn.Module())
    assert tried == [npu._HUGE_1G, npu._HUGE_2M]

    # 5. HostUvaBuffer reuses alloc_host_buffer, registers aligned size, and retries failed unregister.
    backing = torch.zeros(4 << 20, dtype=torch.int8)
    monkeypatch.setattr(npu, "alloc_host_buffer", Mock(return_value=backing))
    host_lib.aclrtMallocHost.reset_mock()
    buf = npu.HostUvaBuffer((3 << 10, 512), torch.bfloat16, "cpu", "_codes_uva", torch.nn.Module())
    assert buf.tensor is not None and buf.tensor.shape == (3 << 10, 512)
    assert host_lib.aclrtHostRegisterV2.call_args.args[:2] == (buf.pointer, 4 << 20)
    host_lib.aclrtMallocHost.assert_not_called()
    host_lib.aclrtHostUnregister.side_effect = [1, 0]
    with pytest.raises(RuntimeError, match="aclrtHostUnregister failed"):
        buf.close()
    buf.close()
    buf.close()
    assert buf.tensor is None and not buf.pointer.value


def test_host_thp_alignment_and_alias_lifetime(host_lib, monkeypatch):
    events: list[str] = []
    orig_collapse = npu._collapse_thp

    def tracked_collapse(mm, off, sz):
        events.append("collapse")
        orig_collapse(mm, off, sz)

    def tracked_register(ptr, sz, flags):
        events.append("register")
        return 0

    monkeypatch.setattr(npu, "alloc_host_buffer", Mock(side_effect=RuntimeError))
    monkeypatch.setattr(npu, "_collapse_thp", tracked_collapse)
    host_lib.aclrtHostRegisterV2.side_effect = tracked_register

    buf = npu.HostUvaBuffer((3 << 10, 1024), torch.int8, "cpu", "_codes_uva", torch.nn.Module())
    alias = buf.tensor
    assert alias is not None and buf._mmap is not None
    mm_ref = weakref.ref(buf._mmap)
    ext_view = memoryview(buf._mmap)
    assert buf.pointer.value % npu._HUGE_2M == 0
    assert host_lib.aclrtHostRegisterV2.call_args.args[1] == 4 << 20
    assert events == ["collapse", "register"]
    alias[0, 0] = 42

    # External alias + memoryview live during close(): no BufferError; alias alone retains mapping.
    buf.close()
    buf.close()
    assert host_lib.aclrtHostUnregister.call_count == 1
    assert not buf.pointer.value and mm_ref() is not None
    ext_view.release()
    del ext_view
    assert mm_ref() is not None and int(alias[0, 0].item()) == 42
    del alias
    assert mm_ref() is None

    # Host PMD alignment (e.g. 64 KiB arm64 512 MiB PMD) aligns eligible mappings only.
    pmd = 4 << 20
    monkeypatch.setattr(npu, "_thp_alignment", lambda: pmd)
    mm_big, _, aligned_big = npu._map_aligned_thp(pmd, populate=False)
    mm_small, _, aligned_small = npu._map_aligned_thp(2 << 20, populate=False)
    try:
        assert aligned_big % pmd == 0 and len(mm_big) == 2 * pmd
        assert aligned_small % npu._HUGE_2M == 0 and len(mm_small) == (4 << 20)
    finally:
        mm_big.close()
        mm_small.close()


@pytest.mark.parametrize("peer_error", [None, PermissionError("blocked"), MemoryError("oom")])
def test_shared_memfd_multi_rank_and_peer_fallback(host_lib, require_procfs_memfd, monkeypatch, peer_error):
    bcast_barrier, gather_barrier, final_barrier = (threading.Barrier(2) for _ in range(3))
    bcast_slot: list[str | None] = [None]
    gather_slots: list[str | None] = [None, None]
    broadcast_history: list[str] = []
    pop_calls: list[int] = []
    col_calls: list[int] = []
    orig_pop, orig_col = npu._populate_thp, npu._collapse_thp

    def tracked_pop(mm, off, sz):
        pop_calls.append(sz)
        orig_pop(mm, off, sz)

    def tracked_col(mm, off, sz):
        col_calls.append(sz)
        orig_col(mm, off, sz)

    monkeypatch.setattr(npu, "_try_create_hugetlb_memfd", lambda *a: None)
    monkeypatch.setattr(npu, "_prefer_shm_thp", lambda sz: False)
    monkeypatch.setattr(npu, "_populate_thp", tracked_pop)
    monkeypatch.setattr(npu, "_collapse_thp", tracked_col)
    if peer_error is not None:
        monkeypatch.setattr(npu, "_attach_shared_memfd_backing", Mock(side_effect=peer_error))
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
        gather_slots[group] = val
        gather_barrier.wait(timeout=10)
        out[:] = list(gather_slots)
        gather_barrier.wait(timeout=10)

    monkeypatch.setattr(npu.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(npu.dist, "all_gather_object", all_gather)

    def create(rank):
        group = SimpleNamespace(cpu_group=rank, rank_in_group=rank, world_size=2)
        return npu.SharedUvaBuffer((3 << 10, 1024), torch.int8, "cpu", group, "_codes_uva", torch.nn.Module())

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader, follower = list(pool.map(create, (0, 1)))

    memfd_path = broadcast_history[0].rsplit(":", 1)[1]
    if os.path.exists(memfd_path):
        assert "memfd:engram" not in os.readlink(memfd_path)
    assert pop_calls == [4 << 20] and col_calls == [4 << 20]
    assert host_lib.aclrtHostRegisterV2.call_count == 2
    assert leader.tensor is not None and follower.tensor is not None
    leader.tensor[0, 0], leader.tensor[-1, -1] = 99, 77
    assert int(follower.tensor[0, 0].item()) == 99 and int(follower.tensor[-1, -1].item()) == 77

    if peer_error is None:
        assert isinstance(leader.shm, npu._MemfdSharedBacking) and leader.shm._mm is not None
        assert [c.args[1] for c in host_lib.aclrtHostRegisterV2.call_args_list] == [4 << 20, 4 << 20]
        alias = leader.tensor
        mm_ref = weakref.ref(leader.shm._mm)
        ext_view = memoryview(leader.shm._mm)
        leader.close()
        leader.close()
        follower.close()
        assert mm_ref() is not None
        ext_view.release()
        del ext_view
        assert mm_ref() is not None and int(alias[0, 0].item()) == 99
        del alias
        assert mm_ref() is None
    else:
        assert len(broadcast_history) == 2
        assert leader.shm is not None and not leader.shm.name.startswith("memfd:")
        assert [c.args[1] for c in host_lib.aclrtHostRegisterV2.call_args_list] == [3 << 20, 3 << 20]
        leader.close()
        follower.close()


def test_memfd_identity_mismatch_and_cleanup_retry(host_lib, single_rank_group, require_procfs_memfd, monkeypatch):
    # Identity mismatch rejects cross-PID-namespace fd collisions.
    fd = os.memfd_create("id-check", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, 2 << 20)
        with pytest.raises(PermissionError, match="identity mismatch"):
            npu._attach_shared_memfd_backing(f"memfd:thp2m:{2 << 20}:0:0:/proc/{os.getpid()}/fd/{fd}")
    finally:
        os.close(fd)

    # Failed unregister keeps mapping alive for retry while unlinking creator fd immediately.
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
    assert owner.shm is None and not owner.pointer.value


@pytest.mark.parametrize(
    ("arch", "syscalls", "orig_mode", "orig_mask_bits", "restore_rc"),
    [("x86_64", (239, 238), 2, 0b01, 0), ("aarch64", (236, 237), 0, 0, -1)],
)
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


def test_prefer_shm_thp_and_smaps_coverage_warning(monkeypatch, caplog):
    # 1. /dev/shm huge=advise fallback only triggers when shmem_enabled=[never] and MADV_COLLAPSE is absent.
    files = {
        "/sys/kernel/mm/transparent_hugepage/shmem_enabled": "always [never]\n",
        "/proc/self/mounts": "tmpfs /dev/shm tmpfs rw,huge=advise 0 0\n",
    }
    monkeypatch.setattr(npu, "open", lambda path, *a, **kw: io.StringIO(files[path]), raising=False)
    monkeypatch.setattr(npu.shutil, "disk_usage", lambda path: SimpleNamespace(free=8 << 20))
    monkeypatch.setattr(npu, "_supports_madv_collapse", lambda: False)
    assert npu._prefer_shm_thp(4 << 20) is True
    assert npu._prefer_shm_thp(16 << 20) is False
    monkeypatch.setattr(npu, "_supports_madv_collapse", lambda: True)
    assert npu._prefer_shm_thp(4 << 20) is False

    # 2. _check_thp_coverage tolerates blank lines, warns on low coverage, and skips < PMD mappings.
    caplog.set_level(logging.WARNING, logger=npu.logger.name)
    monkeypatch.setattr(npu, "_thp_alignment", lambda: 2 << 20)
    files["/proc/self/smaps"] = "\n7f0000000000-7f0000400000 rw-s 0 0:1 1 /m\n  \nShmemPmdMapped: 0 kB\n"
    npu._check_thp_coverage(0x7F0000000000, 4 << 20, shared=True)
    assert [r.message for r in caplog.records if "THP host buffer" in r.message]

    caplog.clear()
    monkeypatch.setattr(npu, "_thp_alignment", lambda: 512 << 20)
    npu._check_thp_coverage(0x7F0000000000, 4 << 20, shared=True)
    assert not [r.message for r in caplog.records if "THP host buffer" in r.message]
