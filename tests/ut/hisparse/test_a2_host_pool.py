# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import mmap
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.device.device_config import AscendDeviceType
from vllm_ascend.hisparse import host_pool


def _make_fake_region(cls, size: int):
    base = torch.zeros(size, dtype=torch.int8)
    reg = NS(tensor=base, offload_manager=None)
    base._hisparse_registration = reg
    region = object.__new__(cls)
    region.base_tensor = base
    return region


class _ConcurrentTPGroup:
    def __init__(self, rank_local: threading.local, world_size: int = 2) -> None:
        self.world_size = world_size
        self._rank_local, self._sync = rank_local, threading.Barrier(world_size)
        self._flags, self._message = [0] * world_size, None

    @property
    def rank_in_group(self) -> int:
        return self._rank_local.value

    def broadcast_object(self, value, src: int):
        if self.rank_in_group == src:
            self._message = value
        self._sync.wait(timeout=5)
        result = self._message
        self._sync.wait(timeout=5)
        return result

    def cpu_all_reduce_(self, tensor):
        self._flags[self.rank_in_group] = int(tensor.item())
        self._sync.wait(timeout=5)
        tensor.fill_(sum(self._flags))
        self._sync.wait(timeout=5)
        return tensor

    def barrier(self) -> None:
        self._sync.wait(timeout=5)


def _run_a3_two_rank(monkeypatch, *, init_fn=None, empty_fn=None, get_dva_fn=None, uninit_fn=None, config_fn=None):
    rank, lock = threading.local(), threading.Lock()
    group, events, a2_calls, retained = _ConcurrentTPGroup(rank), [], [], []
    a2_region = _make_fake_region(host_pool.A2SharedHostRegion, 64)

    def record(ev: str) -> None:
        with lock:
            events.append(ev)

    def empty(shape, **kwargs):
        if empty_fn is not None:
            return empty_fn(shape, **kwargs)
        buf = torch.empty(shape[0] + mmap.PAGESIZE, dtype=kwargs["dtype"])
        retained.append(buf)
        off = -buf.data_ptr() % mmap.PAGESIZE
        return buf[off : off + shape[0]]

    def fake_a2(size: int, *, group=None, transport_alias: bool = True):
        record(f"a2:{rank.value}")
        with lock:
            a2_calls.append((rank.value, size, transport_alias))
        group.barrier()
        return a2_region

    def initialize(cfg):
        record(f"init:{cfg.rank_id}")
        return init_fn(cfg) if init_fn else 0

    def uninitialize():
        record(f"uninit:{rank.value}")
        return uninit_fn(rank.value) if uninit_fn else None

    sdk = NS(
        OffloadConfig=lambda: config_fn(rank.value) if config_fn else NS(),
        Scene=NS(SHARED="shared"),
        OFFLOAD_FLAG_HOST_SHM=1,
        initialize=initialize,
        empty=empty,
        get_dva=lambda ptr: get_dva_fn(rank.value, ptr) if get_dva_fn else ptr + (rank.value + 1) * mmap.PAGESIZE,
        uninitialize=uninitialize,
    )
    fake_torch = NS(
        npu=NS(current_device=lambda: rank.value),
        int8=torch.int8,
        int32=torch.int32,
        tensor=torch.tensor,
        frombuffer=torch.frombuffer,
        device=lambda *_: NS(type="npu"),
    )
    monkeypatch.setattr(host_pool, "torch", fake_torch)
    monkeypatch.setattr(host_pool, "triton", NS(cdiv=lambda x, y: (x + y - 1) // y))
    monkeypatch.setattr(host_pool, "_shared_owners", [])
    monkeypatch.setattr(host_pool, "A2SharedHostRegion", fake_a2)
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=sdk))
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_MEMFD_HOST_POOL", "0")
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
    monkeypatch.setattr("vllm.utils.network_utils.get_open_port", lambda: 19200)
    monkeypatch.setattr("vllm.v1.hisparse.runtime.check_hisparse_host_memory", lambda _size: None)
    monkeypatch.setattr("vllm_ascend.device.device_config.get_ascend_device_type", lambda: AscendDeviceType.A3)

    def run_rank(rank_id: int):
        rank.value = rank_id
        try:
            return ("ok", host_pool.AscendHiSparseOffloadManager(64, shared=True))
        except Exception as exc:
            return ("err", exc)

    with ThreadPoolExecutor(max_workers=2) as executor:
        return list(executor.map(run_rank, (0, 1))), events, a2_calls, a2_region


@pytest.mark.parametrize(
    "device_type, env_val, mf_exc, expect_a2, expect_alias",
    [
        (AscendDeviceType.A2, None, None, True, None),
        (AscendDeviceType.A3, "0", None, False, None),
        (AscendDeviceType.A3, "1", None, True, False),
        (AscendDeviceType.A3, "0", RuntimeError("old HDK"), True, False),
        (AscendDeviceType.A5, "1", None, False, None),
    ],
)
def test_offload_manager_host_pool_selection(monkeypatch, device_type, env_val, mf_exc, expect_a2, expect_alias):
    tp = NS(rank_in_group=0, world_size=8)
    a2_region = _make_fake_region(host_pool.A2SharedHostRegion, 64)
    mf_region = _make_fake_region(host_pool.MemFabricSharedHostRegion, 64)
    if env_val is None:
        monkeypatch.delenv("VLLM_ASCEND_HISPARSE_MEMFD_HOST_POOL", raising=False)
    else:
        monkeypatch.setenv("VLLM_ASCEND_HISPARSE_MEMFD_HOST_POOL", env_val)

    with (
        patch("vllm.distributed.get_tp_group", return_value=tp),
        patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=device_type),
        patch.object(host_pool, "A2SharedHostRegion", return_value=a2_region) as a2_cls,
        patch.object(host_pool, "MemFabricSharedHostRegion", return_value=mf_region, side_effect=mf_exc) as mf_cls,
    ):
        mgr = host_pool.AscendHiSparseOffloadManager(64, shared=True)

    assert mgr.is_host_writer is True
    assert mgr.source._hisparse_registration.offload_manager is mgr
    if expect_a2:
        expected_kwargs = {"group": tp} if expect_alias is None else {"group": tp, "transport_alias": expect_alias}
        a2_cls.assert_called_once_with(64, **expected_kwargs)
        assert mgr.shared_region is a2_region
    else:
        a2_cls.assert_not_called()
        assert mgr.shared_region is mf_region
    if mf_exc is not None or not expect_a2:
        mf_cls.assert_called_once_with([64], group=tp)
    else:
        mf_cls.assert_not_called()


def test_restore_pages_uses_direct_dma_on_a2_and_mapped_restore_on_memfabric():
    pytest.importorskip("vllm.v1.hisparse.backend")
    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    a2_region = _make_fake_region(host_pool.A2SharedHostRegion, 16)
    mf_region = _make_fake_region(host_pool.MemFabricSharedHostRegion, 16)
    duck_mapping = NS(host_address=4096, device_ptr=8192)
    duck_region = NS(base_tensor=NS(_hisparse_registration=duck_mapping))

    for region, expected_mapping in (
        (a2_region, None),
        (mf_region, mf_region.base_tensor._hisparse_registration),
        (duck_region, duck_mapping),
    ):
        worker = object.__new__(AscendHiSparseConnectorWorker)
        worker.shared_host_region = region
        worker.is_host_writer = False
        seen: list[Any] = []
        worker.backend = NS(host_to_device_dma=lambda m=None, _seen=seen: (_seen.append(m) or nullcontext()))
        with patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.HiSparseConnectorWorker._restore_pages"
        ):
            worker._restore_pages([])
        assert seen == [expected_mapping]


@pytest.mark.parametrize(
    "case, expected_uninits",
    [
        ("follower_dva_error", ["uninit:0", "uninit:1"]),
        ("follower_dva_zero", ["uninit:0", "uninit:1"]),
        ("leader_empty_error", ["uninit:0", "uninit:1"]),
        ("leader_dva_zero", ["uninit:0", "uninit:1"]),
        ("partial_init_status", ["uninit:0"]),
        ("partial_init_error", ["uninit:0"]),
        ("single_rank_config_error", []),
    ],
)
def test_a3_memfabric_failure_releases_and_falls_back_collectively(monkeypatch, case, expected_uninits):
    def raise_err(msg: str):
        raise RuntimeError(msg)

    init_mock = Mock(return_value=0)
    hooks_by_case: dict[str, dict[str, Any]] = {
        "follower_dva_error": {
            "get_dva_fn": lambda r, p: p + mmap.PAGESIZE if r == 0 else raise_err("follower DVA failed")
        },
        "follower_dva_zero": {"get_dva_fn": lambda r, p: p + mmap.PAGESIZE if r == 0 else 0},
        "leader_empty_error": {"empty_fn": lambda _shape, **_kw: raise_err("leader allocation failed")},
        "leader_dva_zero": {"get_dva_fn": lambda _r, _p: 0},
        "partial_init_status": {"init_fn": lambda cfg: -1 if cfg.rank_id == 1 else 0},
        "partial_init_error": {"init_fn": lambda cfg: raise_err("follower init failed") if cfg.rank_id == 1 else 0},
        "single_rank_config_error": {
            "config_fn": lambda r: raise_err("missing OFFLOAD_FLAG_HOST_SHM") if r == 1 else NS(),
            "init_fn": init_mock,
        },
    }

    results, events, a2_calls, a2_region = _run_a3_two_rank(monkeypatch, **hooks_by_case[case])

    assert all(status == "ok" and mgr.shared_region is a2_region for status, mgr in results)
    assert sorted(a2_calls) == [(0, 64, False), (1, 64, False)]
    assert sorted(ev for ev in events if ev.startswith("uninit:")) == expected_uninits
    if expected_uninits:
        assert max(i for i, ev in enumerate(events) if ev.startswith("uninit:")) < min(
            i for i, ev in enumerate(events) if ev.startswith("a2:")
        )
    if case == "single_rank_config_error":
        init_mock.assert_not_called()
    assert host_pool._shared_owners == []


@pytest.mark.parametrize("cleanup_failure", ["exception", "nonzero_status"])
def test_a3_memfabric_cleanup_failure_aborts_fallback_collectively(monkeypatch, cleanup_failure):
    def failing_uninit(rank_id: int):
        if rank_id == 0:
            if cleanup_failure == "exception":
                raise RuntimeError("uninit failed")
            return -1
        return None

    results, events, a2_calls, _ = _run_a3_two_rank(monkeypatch, get_dva_fn=lambda _r, _p: 0, uninit_fn=failing_uninit)

    assert sorted(ev for ev in events if ev.startswith("uninit:")) == ["uninit:0", "uninit:1"]
    assert a2_calls == []
    assert all(
        status == "err" and isinstance(exc, RuntimeError) and "cleanup failed" in str(exc) for status, exc in results
    )
