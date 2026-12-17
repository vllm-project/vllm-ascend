# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hisparse_pd import (
    MooncakeHiSparsePushSourceWorker,
    MooncakeHiSparsePushWorker,
)
from vllm_ascend.hisparse.host_pool import MappedHostTensor


def mapped_region(address, size, device_address=10000):
    # No driver is needed to exercise the real mapping/address validation.
    mapping = MappedHostTensor.__new__(MappedHostTensor)
    mapping.host_address, mapping.nbytes = address, size
    mapping.device_ptr, mapping.closed, mapping.device = device_address, False, NS(index=3)
    return mapping


def registration_worker(monkeypatch):
    monkeypatch.setattr(torch.npu, "current_device", lambda: 3)
    worker = MooncakeHiSparsePushWorker.__new__(MooncakeHiSparsePushWorker)
    worker.kv_transfer_config = NS(is_kv_consumer=True)
    worker._host_pool_regions = {100: 64}
    worker._host_mappings = {100: mapped_region(100, 64)}
    return worker


@pytest.mark.parametrize(
    "ptrs,lengths,expected,locations,accessible",
    [
        ([100, 120, 1000], [64, 16, 32], ([10000, 1000], [64, 32]), ["npu:3", "npu:3"], [True, True]),
        ([100], [64], ([10000], [64]), ["npu:3"], [True]),
        ([1000], [32], ([1000], [32]), ["npu:3"], [True]),
        ([], [], ([], []), [], []),
    ],
)
def test_register_main_device_alias_once_and_preserve_indexer(
    ptrs, lengths, expected, locations, accessible, monkeypatch
):
    worker = registration_worker(monkeypatch)
    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport.global_te.register_buffer") as register:
        worker._register_transfer_buffers(ptrs, lengths)
    assert register.call_args.args == expected
    assert register.call_args.kwargs == {"locations": locations, "remote_accessible": accessible}


def test_partial_host_registration_is_not_silently_accepted(monkeypatch):
    worker = registration_worker(monkeypatch)
    with pytest.raises(ValueError, match="overlaps|exceeds"):
        worker._register_transfer_buffers([120], [64])


def test_closed_host_mapping_is_not_registered(monkeypatch):
    worker = registration_worker(monkeypatch)
    worker._host_mappings[100].closed = True
    with pytest.raises(RuntimeError, match="closed"):
        worker._register_transfer_buffers([100], [64])


def test_host_region_must_fit_its_mapping(monkeypatch):
    worker = registration_worker(monkeypatch)
    worker._host_mappings[100].nbytes = 32
    with pytest.raises(ValueError, match="outside"):
        worker._register_transfer_buffers([100], [64])


def test_push_registers_prefill_sources_local(monkeypatch):
    worker = MooncakeHiSparsePushSourceWorker.__new__(MooncakeHiSparsePushSourceWorker)
    worker.kv_transfer_config = NS(is_kv_consumer=False)
    worker._host_pool_regions = {}
    worker._host_mappings = {}
    monkeypatch.setattr(torch.npu, "current_device", lambda: 3)
    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport.global_te.register_buffer") as register:
        worker._register_transfer_buffers([1000, 2000], [64, 32])
    assert register.call_args.args == ([1000, 2000], [64, 32])
    assert register.call_args.kwargs == {
        "locations": ["npu:3", "npu:3"],
        "remote_accessible": [False, False],
    }


@pytest.mark.parametrize("offset", [0, 7])
def test_push_handshake_changes_only_main_address_not_cpu_metadata(offset):
    from .helpers import make_transfer_metadata

    backing = torch.zeros(128, dtype=torch.uint8)
    source = backing[offset : offset + 64].view(4, 16)
    indexer = torch.zeros(4, 16, dtype=torch.uint8)
    mapping = mapped_region(backing.data_ptr(), backing.nbytes)
    backing.untyped_storage()._hisparse_registration = mapping
    worker = MooncakeHiSparsePushWorker.__new__(MooncakeHiSparsePushWorker)
    worker.kv_caches = {"main": source, "indexer": indexer}
    worker.kv_cache_config = NS(
        host_group_ids=[0],
        hisparse_host_num_blocks=4,
        hisparse_shared_host_pool=True,
        kv_cache_groups=[NS(layer_names=["main"]), NS(layer_names=["indexer"])],
    )
    metadata = make_transfer_metadata(
        layer_names=["main", "indexer"],
        group_indices=[0, 1],
        base_addrs=[[source.data_ptr()], [indexer.data_ptr()]],
    )
    worker.transfer_metadata = worker.xfer_handshake_metadata = metadata
    worker._set_host_handshake_layout()
    assert worker.transfer_metadata is metadata
    assert metadata.kv_caches_base_addr == [[source.data_ptr()], [indexer.data_ptr()]]
    assert worker.xfer_handshake_metadata.kv_caches_base_addr == [[10000 + offset], [indexer.data_ptr()]]
    assert worker.xfer_handshake_metadata.hisparse_shared_host
    assert worker.xfer_handshake_metadata.hisparse_host_layers == ("main",)


@pytest.mark.parametrize("consumer", [False, True])
def test_push_facade_selects_mooncake_source_or_hisparse_destination(consumer):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePushConnector

    connector = MooncakePushConnector.__new__(MooncakePushConnector)
    connector.engine_id = "engine"
    config = NS(
        kv_transfer_config=NS(
            is_kv_consumer=consumer,
            kv_connector_extra_config={"transfer_backend": "mooncake", "use_layerwise": True},
        )
    )
    cache = NS(hisparse_host_num_blocks=4 if consumer else None)
    expected = MooncakeHiSparsePushWorker if consumer else MooncakeHiSparsePushSourceWorker
    with patch.object(expected, "__init__", return_value=None) as initialize:
        result = connector._create_worker(config, cache)
    assert type(result) is expected
    initialize.assert_called_once_with(config, "engine", cache)


def test_push_requires_an_explicit_host_transport():
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePushConnector

    connector = MooncakePushConnector.__new__(MooncakePushConnector)
    config = NS(
        kv_transfer_config=NS(
            is_kv_consumer=True,
            kv_connector="MooncakeConnectorV2",
            kv_connector_extra_config={"use_layerwise": True},
        )
    )
    with pytest.raises(ValueError, match="explicit transfer_backend"):
        connector._create_worker(config, NS(hisparse_host_num_blocks=4))
