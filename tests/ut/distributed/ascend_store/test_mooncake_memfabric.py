# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import os
import sys
from pathlib import Path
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
MEMORY_RULE = {"name": "default_memory", "segment_type": "memory", "transports": ["memfabric"]}
CPU_RULE = {**MEMORY_RULE, "name": "cpu_memory", "local_memory": "cpu"}
TCP_RULE = {"name": "tcp_memory", "segment_type": "memory", "transports": ["tcp"]}


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    config_path = tmp_path / "store.json"
    config_path.write_text(
        json.dumps({"protocol": "ascend", "global_segment_size": 0, "master_server_address": "host:1"})
    )
    tent = tmp_path / "tent.json"
    tent.write_text(
        json.dumps(
            {
                "transports": {"memfabric": {"enable": True}},
                "policy": [MEMORY_RULE],
            }
        )
    )
    for name, value in {
        "MOONCAKE_CONFIG_PATH": str(config_path),
        "MC_TENT_CONF": str(tent),
        "MC_USE_TENT": "1",
        "MF_STORE_PROTOCOL": "device_urma",
        "MC_STORE_MEMCPY": "0",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    engine = sys.modules["mooncake.engine"]
    monkeypatch.setattr(engine, "SUPPORT_TENT", True, raising=False)
    monkeypatch.setattr(sys.modules["mooncake"], "engine", engine, raising=False)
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


def test_direct_transfer_and_release(sdk):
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


def set_policy(rules):
    path = Path(os.environ["MC_TENT_CONF"])
    config = json.loads(path.read_text())
    if rules is None:
        del config["policy"]
    else:
        config["policy"] = rules
    path.write_text(json.dumps(config))


def test_transport_policy_allows_file_rules_and_respects_first_memory_match(sdk):
    file_rule = {"name": "file_io", "segment_type": "file", "transports": ["io_uring"]}
    set_policy([file_rule, CPU_RULE, MEMORY_RULE, TCP_RULE])
    MooncakeMemFabricBackend(MagicMock())
    sdk.setup.assert_called_once()


@pytest.mark.parametrize(
    "rules",
    [
        None,
        [{**MEMORY_RULE, "transports": ["memfabric", "tcp"]}],
        [{**TCP_RULE, "local_memory": "cpu"}, MEMORY_RULE],
        [CPU_RULE],
    ],
    ids=["no-policy", "tcp-fallback", "earlier-cpu-tcp", "cpu-only"],
)
def test_transport_policy_rejects_incomplete_memory_routing_before_setup(sdk, rules):
    set_policy(rules)
    with pytest.raises(ValueError):
        MooncakeMemFabricBackend(MagicMock())
    sdk.setup.assert_not_called()


@pytest.mark.parametrize(
    "settings,message",
    [({"enable": False}, "memfabric.enable=true"), ({"enable": True, "gva": {"enabled": True}}, "GVA")],
)
def test_external_buffers_require_memfabric_trans(sdk, monkeypatch, settings, message):
    config = {"transports": {"memfabric": settings}, "policy": [MEMORY_RULE]}
    monkeypatch.setenv("MC_TENT_CONF", json.dumps(config))
    with pytest.raises(ValueError, match=message):
        MooncakeMemFabricBackend(MagicMock())
    sdk.setup.assert_not_called()


def test_transfers_require_a_registered_range(sdk):
    backend = MooncakeMemFabricBackend(MagicMock())
    assert backend.get([], [], [], memory_location=MemoryLocation.HOST) == []
    with pytest.raises(ValueError, match="outside registered memory"):
        backend.get(["a"], [[PAGE]], [[8]], memory_location=MemoryLocation.HOST)
    backend.register_buffer(buffers())
    with pytest.raises(ValueError, match="exceeds the registered range"):
        backend.get(["a"], [[2 * PAGE - 4]], [[8]], memory_location=MemoryLocation.HOST)
    backend.close()
    with pytest.raises(ValueError, match="outside registered memory"):
        backend.get(["a"], [[PAGE]], [[8]], memory_location=MemoryLocation.HOST)
    sdk.batch_get_into_multi_buffers.assert_not_called()


@pytest.mark.parametrize("location", [MemoryLocation.HOST, None])
def test_rejects_mismatched_or_missing_memory_location(sdk, location):
    backend = MooncakeMemFabricBackend(MagicMock())
    backend.register_buffer(buffers())
    with pytest.raises(ValueError):
        backend.get(["a"], [[4 * PAGE + 8]], [[32]], memory_location=location)
    sdk.batch_get_into_multi_buffers.assert_not_called()


@pytest.mark.parametrize(
    "keys,addrs,sizes",
    [
        (["a", "b"], [[PAGE]], [[8]]),
        (["a"], [[PAGE], [PAGE]], [[8], [8]]),
        (["a"], [], [[8]]),
        (["a"], [[PAGE]], []),
        (["a"], [[PAGE, PAGE + 8]], [[8]]),
        (["a"], [[PAGE]], [[8, 8]]),
        (["a"], [[]], [[]]),
    ],
    ids=["extra-key", "extra-vectors", "missing-addrs", "missing-sizes", "extra-addr", "extra-size", "empty-range"],
)
def test_transfer_rejects_malformed_vectors_before_sdk(sdk, keys, addrs, sizes):
    backend = MooncakeMemFabricBackend(MagicMock())
    backend.register_buffer(buffers())
    sdk.batch_get_into_multi_buffers.return_value = [8] * len(keys)
    with pytest.raises(ValueError):
        backend.get(keys, addrs, sizes, memory_location=MemoryLocation.HOST)
    sdk.batch_get_into_multi_buffers.assert_not_called()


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
