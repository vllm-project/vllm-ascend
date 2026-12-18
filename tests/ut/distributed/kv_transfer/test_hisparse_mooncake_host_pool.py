# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests of the SDK adapter; these do not claim NPU DMA/RD2H coverage."""

import mmap
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm_ascend.hisparse import host_pool, mooncake_host_pool


def transfer_config(backend="mooncake", role="kv_consumer"):
    return NS(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector"},
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": role,
                    "kv_connector_extra_config": {"transfer_backend": backend},
                },
            ]
        },
    )


@pytest.mark.parametrize("backend", ["mooncake", "memfabric"])
def test_pd_backend_selects_shared_planning(backend):
    transfer = transfer_config(backend)
    assert host_pool.shared_host_pd_backend(transfer) == backend
    with host_pool.plan_shared_host_pool(transfer):
        assert host_pool.share_host_pool_for_planning.get()
    assert not host_pool.share_host_pool_for_planning.get()
    assert host_pool.shared_host_pd_backend(transfer_config(backend, "kv_producer")) is None


def test_ordinary_mooncake_does_not_enable_shared_hisparse():
    transfer = transfer_config()
    transfer.kv_connector_extra_config["connectors"].pop(0)
    assert host_pool.shared_host_pd_backend(transfer) is None


def test_existing_mapping_does_not_register_or_unregister(monkeypatch):
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    register = MagicMock(side_effect=AssertionError("must not load ACL"))
    monkeypatch.setattr(host_pool.ctypes, "CDLL", register)
    tensor = torch.empty(32, dtype=torch.int8)
    mapping = host_pool.MappedHostTensor(tensor, device_ptr=8192)
    assert mapping.address_of(tensor[8:16]) == 8200
    mapping.close()
    register.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
def test_mooncake_region_preserves_cpu_owner_and_local_device_mapping(monkeypatch, rank):
    runtime = pytest.importorskip("vllm.v1.hisparse.runtime")
    # A real CPU mapping makes accidental ctypes dereferences safe in this UT.
    backing = mmap.mmap(-1, mmap.PAGESIZE)
    cpu = torch.frombuffer(backing, dtype=torch.int8)
    device_address = 1 << 40
    segment = NS(
        base_addr=lambda: cpu.data_ptr(),
        total_size=lambda: mmap.PAGESIZE,
        tensors=lambda _: [
            NS(device=NS(type="npu"), nbytes=mmap.PAGESIZE, is_contiguous=lambda: True, data_ptr=lambda: device_address)
        ],
    )
    create = MagicMock(return_value=segment)
    sdk = NS(shared_segment_supported=MagicMock(return_value=True), create_shared_segment=create)
    monkeypatch.setitem(sys.modules, "mooncake.shared_segment", sdk)
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", lambda _: None)
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: rank), raising=False)
    monkeypatch.setattr(mooncake_host_pool, "_shared_owners", [])
    group = NS(rank_in_group=rank, world_size=2, broadcast_object=lambda value, src: value)
    region = mooncake_host_pool.MooncakeSharedHostRegion([64], group=group)
    owner = region.base_tensor
    owner[:64].fill_(7)
    assert torch.equal(cpu[:64], torch.full((64,), 7, dtype=torch.int8))
    assert owner.device.type == "cpu" and owner._mooncake_segment is segment
    assert owner._hisparse_registration.device_ptr == device_address
    options = create.call_args.kwargs
    assert options["mmap"] and options["host_register"]
    assert options["rank_id"] == rank and options["comm_group"] is group
    assert options["blocks"]["source"]["shape"] == (mmap.PAGESIZE,)


def test_mooncake_region_does_not_fall_back_to_vmm(monkeypatch):
    pytest.importorskip("vllm.v1.hisparse.runtime")
    create = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "mooncake.shared_segment",
        NS(shared_segment_supported=lambda **_: False, create_shared_segment=create),
    )
    with pytest.raises(RuntimeError, match="CPU-accessible"):
        mooncake_host_pool.MooncakeSharedHostRegion([64])
    create.assert_not_called()


@pytest.mark.parametrize("offset", [0, 7])
def test_mapped_descriptors_share_one_checked_address_translation(monkeypatch, offset):
    backing = torch.zeros(128, dtype=torch.uint8)
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    mapping = host_pool.MappedHostTensor(backing, device_ptr=10000)
    backing.untyped_storage()._hisparse_registration = mapping
    view = backing[offset : offset + 32]
    assert host_pool.MappedHostTensor.from_tensor(view) is mapping
    addresses = np.array([view.data_ptr(), view.data_ptr() + 8], dtype=np.uint64)
    sizes = np.array([8, 24], dtype=np.uint64)
    expected = [10000 + offset, 10008 + offset]
    assert mapping.address_of(view) == expected[0]
    assert mapping.device_addresses(addresses, sizes).tolist() == expected
    assert (
        mapping.device_address_tensor(torch.from_numpy(addresses.view(np.int64)), torch.tensor([8, 24])).tolist()
        == expected
    )
    with pytest.raises(ValueError, match="outside"):
        mapping.device_address(backing.data_ptr() + 127, 2)
    with pytest.raises(ValueError, match="outside|exceeds"):
        mapping.device_addresses(addresses, np.array([8, 128], dtype=np.uint64))
    mapping.closed = True
    with pytest.raises(RuntimeError, match="closed"):
        mapping.device_addresses(addresses, sizes)


def test_memfabric_predicate_keeps_legacy_non_hisparse_selection():
    transfer = transfer_config("memfabric")
    transfer.kv_connector_extra_config["connectors"].pop(0)
    assert host_pool.uses_memfabric_pd(transfer)
    assert host_pool.shared_host_pd_backend(transfer) == "memfabric"
