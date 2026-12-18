# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import get_backend_class
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_memfabric import MooncakeMemFabricBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    DEVICE_BUFFER_ALIGNMENT,
    BufferDescriptor,
    MemoryLocation,
)

PAGE = DEVICE_BUFFER_ALIGNMENT


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    config_path = tmp_path / "store.json"
    config_path.write_text(
        json.dumps({"protocol": "ascend", "global_segment_size": 0, "master_server_address": "host:1"})
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))
    store = MagicMock()
    store.setup.return_value = store.register_buffer.return_value = store.unregister_buffer.return_value = 0
    store.close.return_value = 0
    monkeypatch.setattr(sys.modules["mooncake.store"], "MooncakeDistributedStore", lambda: store, raising=False)
    return store


def buffers():
    return [
        BufferDescriptor(address=PAGE, size_bytes=PAGE, memory_location=MemoryLocation.HOST, alignment_bytes=PAGE),
        BufferDescriptor(
            address=4 * PAGE, size_bytes=PAGE, memory_location=MemoryLocation.DEVICE, alignment_bytes=PAGE
        ),
    ]


def test_direct_transfer_and_release(sdk, monkeypatch):
    monkeypatch.delenv("MC_TENT_CONF", raising=False)
    assert get_backend_class("mooncake_memfabric") is MooncakeMemFabricBackend
    backend = MooncakeMemFabricBackend(MagicMock())
    assert sdk.setup.call_args.kwargs["protocol"] == "ascend"
    assert "engine" not in sdk.setup.call_args.kwargs
    regions = buffers()
    backend.register_buffer(regions)
    assert sdk.register_buffer.call_args_list == [call(region.address, PAGE) for region in regions]
    for region in regions:
        addresses = [[region.address + 8, region.address + 64], [region.address + 256]]
        sizes, keys = [[8, 32], [64]], ["a", "b"]
        sdk.batch_put_from_multi_buffers.return_value = [0, 0]
        assert backend.put(keys, addresses, sizes, memory_location=region.memory_location) == [True, True]
        sdk.batch_put_from_multi_buffers.assert_called_with(keys, addresses, sizes, ANY)
        sdk.batch_get_into_multi_buffers.return_value = [40, 63]
        results = backend.get(keys, addresses, sizes, memory_location=region.memory_location)
        assert results[0] == 0 and results[1] < 0
        sdk.batch_get_into_multi_buffers.assert_called_with(keys, addresses, sizes)
    backend.close()
    assert sdk.unregister_buffer.call_args_list == [call(region.address) for region in reversed(regions)]
    sdk.close.assert_called_once()


def test_rejects_device_only_layout_before_registration(sdk):
    backend = MooncakeMemFabricBackend(MagicMock())
    with pytest.raises(ValueError, match="Host Source"):
        backend.register_buffer([buffers()[1]])
    sdk.register_buffer.assert_not_called()


def test_registration_checks_entire_batch_before_sdk(sdk):
    backend = MooncakeMemFabricBackend(MagicMock())
    invalid = BufferDescriptor(address=4 * PAGE, size_bytes=PAGE - 1, memory_location=MemoryLocation.DEVICE)
    with pytest.raises(ValueError):
        backend.register_buffer([buffers()[0], invalid])
    sdk.register_buffer.assert_not_called()


def test_partial_registration_releases_only_owned_ranges(sdk):
    backend = MooncakeMemFabricBackend(MagicMock())
    sdk.register_buffer.side_effect = [0, -1]
    with pytest.raises(RuntimeError):
        backend.register_buffer(buffers())
    sdk.unregister_buffer.assert_called_once_with(PAGE)
    sdk.close.assert_called_once()


def test_empty_batch_skips_store_transfer(sdk):
    backend = MooncakeMemFabricBackend(MagicMock())
    assert backend.get([], [], [], memory_location=MemoryLocation.HOST) == []
    assert backend.put([], [], [], memory_location=MemoryLocation.DEVICE) == []
    sdk.batch_get_into_multi_buffers.assert_not_called()
    sdk.batch_put_from_multi_buffers.assert_not_called()


@pytest.mark.parametrize("operation,reply", [("put", [-800]), ("get", [-1]), ("get", []), ("put", OSError())])
def test_unconfirmed_transfer_stops_without_releasing_buffers(sdk, monkeypatch, operation, reply):
    backend = MooncakeMemFabricBackend(MagicMock())
    backend.register_buffer(buffers())
    method = sdk.batch_put_from_multi_buffers if operation == "put" else sdk.batch_get_into_multi_buffers
    if isinstance(reply, Exception):
        method.side_effect = reply
    else:
        method.return_value = reply

    def terminate(code):
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", terminate)
    with pytest.raises(SystemExit):
        getattr(backend, operation)(["a"], [[PAGE + 8]], [[32]], memory_location=MemoryLocation.HOST)
    sdk.unregister_buffer.assert_not_called()


@pytest.mark.parametrize("count", [124819, 63725, 122880, 61440])
def test_memfabric_device_block_alignment(count):
    from vllm_ascend.hisparse.host_pool import aligned_device_blocks

    block_bytes = 419840
    device = SimpleNamespace(host_resident=False, size=count * block_bytes)
    host = SimpleNamespace(host_resident=True, size=123)
    config = SimpleNamespace(num_blocks=count, kv_cache_tensors=[device, device, host])
    blocks = aligned_device_blocks(config, PAGE, explicit=False)
    assert 0 < blocks <= count
    assert blocks * block_bytes % PAGE == 0
    assert config.num_blocks == count
    assert host.size == 123
    if count == blocks:
        assert aligned_device_blocks(config, PAGE, explicit=True) == count
    else:
        with pytest.raises(ValueError, match="positive multiple"):
            aligned_device_blocks(config, PAGE, explicit=True)


def test_memfabric_rejects_too_small_device_slab():
    from vllm_ascend.hisparse.host_pool import aligned_device_blocks

    device = SimpleNamespace(host_resident=False, size=PAGE - 1)
    config = SimpleNamespace(num_blocks=1, kv_cache_tensors=[device])
    with pytest.raises(ValueError, match="positive multiple"):
        aligned_device_blocks(config, PAGE, explicit=False)


def test_memfabric_decode_private_plan_restores_pull_default():
    from vllm_ascend.hisparse.host_pool import plan_shared_host_pool, share_host_pool_for_planning

    children = [
        {"kv_connector": "HiSparseConnector", "kv_role": "kv_consumer"},
        {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {"transfer_backend": "memfabric"},
        },
    ]
    transfer = SimpleNamespace(kv_connector="MultiConnector", kv_connector_extra_config={"connectors": children})
    with plan_shared_host_pool(transfer):
        assert share_host_pool_for_planning.get()
        children.append(
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": {"backend": "mooncake_memfabric", "save_decode_cache": True},
            }
        )
        with plan_shared_host_pool(transfer):
            assert not share_host_pool_for_planning.get()
        assert share_host_pool_for_planning.get()
