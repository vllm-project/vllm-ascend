# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import ctypes
import os
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.device.device_config import AscendDeviceType
from vllm_ascend.hisparse import host_pool
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker


def _make_fake_region(cls, size: int):
    reg = NS(offload_manager=None)
    base = torch.zeros(size, dtype=torch.int8)
    base._hisparse_registration = reg
    region = object.__new__(cls)
    region.base_tensor = base
    return region


def test_offload_manager_selects_a2_region_on_a2_and_memfabric_on_a3():
    tp = NS(rank_in_group=0, world_size=8)
    a2_region = _make_fake_region(host_pool.A2SharedHostRegion, 64)
    a3_region = _make_fake_region(host_pool.MemFabricSharedHostRegion, 64)

    with (
        patch("vllm.distributed.get_tp_group", return_value=tp),
        patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A2),
        patch.object(host_pool, "A2SharedHostRegion", return_value=a2_region) as a2_cls,
        patch.object(host_pool, "MemFabricSharedHostRegion") as mf_cls,
    ):
        mgr = host_pool.AscendHiSparseOffloadManager(64, shared=True)
    a2_cls.assert_called_once_with(64, group=tp)
    mf_cls.assert_not_called()
    assert mgr.shared_region is a2_region
    assert mgr.is_host_writer is True
    assert mgr.source._hisparse_registration.offload_manager is mgr

    with (
        patch("vllm.distributed.get_tp_group", return_value=tp),
        patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(host_pool, "A2SharedHostRegion") as a2_cls,
        patch.object(host_pool, "MemFabricSharedHostRegion", return_value=a3_region) as mf_cls,
    ):
        mgr = host_pool.AscendHiSparseOffloadManager(64, shared=True)
    mf_cls.assert_called_once_with([64], group=tp)
    a2_cls.assert_not_called()
    assert mgr.shared_region is a3_region


def test_offload_manager_supports_a3_memfd_opt_in_and_fallback():
    tp = NS(rank_in_group=0, world_size=8)
    memfd_region = _make_fake_region(host_pool.A2SharedHostRegion, 64)

    with (
        patch("vllm.distributed.get_tp_group", return_value=tp),
        patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(host_pool, "A2SharedHostRegion", return_value=memfd_region) as a2_cls,
        patch.object(host_pool, "MemFabricSharedHostRegion") as mf_cls,
    ):
        mgr = host_pool.AscendHiSparseOffloadManager(64, shared=True, prefer_memfd=True)
    a2_cls.assert_called_once_with(64, group=tp, transport_alias=False)
    mf_cls.assert_not_called()
    assert mgr.shared_region is memfd_region

    with (
        patch("vllm.distributed.get_tp_group", return_value=tp),
        patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(host_pool, "A2SharedHostRegion", return_value=memfd_region) as a2_cls,
        patch.object(host_pool, "MemFabricSharedHostRegion", side_effect=RuntimeError("old HDK")) as mf_cls,
    ):
        mgr = host_pool.AscendHiSparseOffloadManager(64, shared=True)
    mf_cls.assert_called_once_with([64], group=tp)
    a2_cls.assert_called_once_with(64, group=tp, transport_alias=False)
    assert mgr.shared_region is memfd_region


def test_restore_pages_uses_direct_dma_on_a2_and_mapped_restore_on_memfabric():
    a2_region = _make_fake_region(host_pool.A2SharedHostRegion, 16)
    mf_region = _make_fake_region(host_pool.MemFabricSharedHostRegion, 16)

    for region, expected_mapping in (
        (a2_region, None),
        (mf_region, mf_region.base_tensor._hisparse_registration),
    ):
        worker = object.__new__(AscendHiSparseConnectorWorker)
        worker.shared_host_region = region
        worker.is_host_writer = False
        seen = []
        worker.backend = NS(
            host_to_device_dma=lambda m=None, _seen=seen: (_seen.append(m) or nullcontext()),
        )
        with patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.HiSparseConnectorWorker._restore_pages"
        ):
            worker._restore_pages([])
        assert seen == [expected_mapping]


def test_reject_peer_failure_and_release_mapping_before_retry():
    acl = Mock()
    acl.aclrtHostRegisterV2.return_value = 0
    acl.aclrtHostUnregister.return_value = 0

    def lookup(address, pointer, flags):
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0] = address
        return 0

    acl.aclrtHostGetDevicePointer.side_effect = lookup

    def collective(flag):
        if tp.failures.pop(0):
            flag.fill_(1)

    tp = NS(
        rank_in_group=0,
        world_size=2,
        broadcast_object=lambda x, src: x,
        failures=[0, 1, 0, 0],
        cpu_all_reduce_=collective,
    )
    memfd = os.memfd_create
    with (
        patch.object(host_pool.ctypes, "CDLL", return_value=acl),
        patch.object(host_pool.os, "memfd_create", side_effect=lambda name, flags: memfd(name, os.MFD_CLOEXEC)),
        patch.object(host_pool, "_fault_tp_host_pages"),
        patch.object(host_pool, "_shared_owners", []),
        patch.object(host_pool.torch.npu, "current_device", return_value=0),
        patch("vllm.v1.hisparse.runtime.check_hisparse_host_memory"),
    ):
        with pytest.raises(RuntimeError, match="mapping failed"):
            host_pool.A2SharedHostRegion(4096, group=tp)
        assert acl.aclrtHostUnregister.call_count == 1 and not host_pool._shared_owners
        region = host_pool.A2SharedHostRegion(4096, group=tp)
        registration = region.base_tensor._hisparse_registration
        assert registration.address_of(region.base_tensor[1:5]) == registration.device_ptr + 1
        assert region.base_tensor.data_ptr() != registration.device_ptr
        acl.aclrtHostUnregister.side_effect = [1, 0]
        with pytest.raises(RuntimeError, match="aclrtHostUnregister"):
            registration.close()
        assert not registration.closed
        registration.close()
        registration.close()
        assert acl.aclrtHostUnregister.call_count == 3
        assert acl.aclrtHostUnregister.call_args_list[-1] == acl.aclrtHostUnregister.call_args_list[-2]
        assert acl.aclrtHostUnregister.call_args.args[0].value == registration.device_ptr
