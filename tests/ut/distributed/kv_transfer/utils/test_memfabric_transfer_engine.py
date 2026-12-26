"""Unit tests for the isolated MemFabric transfer-engine singleton."""

import sys
from enum import Enum
from types import ModuleType
from unittest.mock import MagicMock, call, patch

import pytest

pytest.importorskip("vllm")

from vllm_ascend.distributed.kv_transfer.utils.memfabric_transfer_engine import (  # noqa: E402
    MEMFABRIC_ROLE_BOTH,
    MEMFABRIC_ROLE_DECODE,
    MEMFABRIC_ROLE_PREFILL,
    DualRoleMemfabricBackend,
    GlobalMemfabricTE,
)


class _FakeTransDataOpType(Enum):
    SDMA = 1
    DEVICE_RDMA = 2
    DEVICE_URMA = 3


def _fake_memfabric(raw_engine: MagicMock) -> ModuleType:
    module = ModuleType("memfabric_hybrid")
    module.TransferEngine = MagicMock(return_value=raw_engine)  # type: ignore[attr-defined]
    module.set_conf_store_tls = MagicMock()  # type: ignore[attr-defined]
    module.set_log_level = MagicMock()  # type: ignore[attr-defined]
    module.TransDataOpType = _FakeTransDataOpType  # type: ignore[attr-defined]
    return module


def test_memfabric_initialization_publishes_session_from_engine_port():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    module = _fake_memfabric(raw_engine)
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=3)

    with patch.dict(sys.modules, {"memfabric_hybrid": module}):
        engine = manager.get_transfer_engine("192.168.1.10")

    assert manager.unique_id == "192.168.1.10:23456"
    assert engine.get_rpc_port() == 23456
    module.set_log_level.assert_called_once_with(2)
    module.set_conf_store_tls.assert_called_once_with(False, "")
    raw_engine.initialize.assert_called_once_with(
        "tcp://192.168.1.10",
        "192.168.1.10",
        MEMFABRIC_ROLE_PREFILL,
        3,
        store_server_role=MEMFABRIC_ROLE_PREFILL,
        data_op_type=_FakeTransDataOpType.SDMA,
    )
    assert raw_engine.method_calls[:2] == [
        call.initialize(
            "tcp://192.168.1.10",
            "192.168.1.10",
            MEMFABRIC_ROLE_PREFILL,
            3,
            store_server_role=MEMFABRIC_ROLE_PREFILL,
            data_op_type=_FakeTransDataOpType.SDMA,
        ),
        call.get_rpc_port(),
    ]


def test_memfabric_configuration_is_idempotent_but_role_bound():
    manager = GlobalMemfabricTE()

    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="device_urma")
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="device_urma")

    with pytest.raises(RuntimeError, match="already configured"):
        manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=0, transfer_protocol="device_urma")
    with pytest.raises(RuntimeError, match="already configured"):
        manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=1, transfer_protocol="device_urma")
    with pytest.raises(RuntimeError, match="already configured"):
        manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="sdma")
    with pytest.raises(RuntimeError, match="already configured"):
        manager.configure(
            role=MEMFABRIC_ROLE_DECODE,
            device_id=0,
            transfer_protocol="device_urma",
            store_server_role=MEMFABRIC_ROLE_DECODE,
        )


def test_push_initializes_decode_as_session_server():
    raw_engine = MagicMock()
    raw_engine.initialize.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=0, store_server_role=MEMFABRIC_ROLE_DECODE)
    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")
    assert raw_engine.initialize.call_args.kwargs["store_server_role"] == MEMFABRIC_ROLE_DECODE


def test_memfabric_engine_is_bound_to_initial_hostname():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")
        with pytest.raises(RuntimeError, match="initialized for hostname"):
            manager.get_transfer_engine("127.0.0.2")


def test_memfabric_registers_each_region_only_once():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    raw_engine.register_memory.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=0)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")
    manager.register_buffer([100, 200], [10, 20])
    manager.register_buffer([300], [30])

    assert raw_engine.register_memory.call_args_list == [
        call(100, 10),
        call(200, 20),
    ]


def test_memfabric_rejects_registration_shape_mismatch():
    manager = GlobalMemfabricTE()

    with pytest.raises(ValueError, match="counts differ"):
        manager.register_buffer([100], [10, 20])


def test_memfabric_initialization_failure_does_not_publish_session():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 1
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0)

    with (
        patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}),
        pytest.raises(RuntimeError, match="initialization failed"),
    ):
        manager.get_transfer_engine("127.0.0.1")
    with pytest.raises(RuntimeError, match="has not been initialized"):
        _ = manager.unique_id


def test_memfabric_transfer_protocol_defaults_to_sdma():
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")

    assert raw_engine.initialize.call_args.kwargs["data_op_type"] == _FakeTransDataOpType.SDMA
    assert raw_engine.initialize.call_args.kwargs["store_server_role"] == MEMFABRIC_ROLE_PREFILL


@pytest.mark.parametrize(
    "protocol,expected",
    [
        ("sdma", _FakeTransDataOpType.SDMA),
        ("device_rdma", _FakeTransDataOpType.DEVICE_RDMA),
        ("device_urma", _FakeTransDataOpType.DEVICE_URMA),
        (" DEVICE_URMA ", _FakeTransDataOpType.DEVICE_URMA),
    ],
)
def test_memfabric_transfer_protocol_from_configure(protocol, expected):
    raw_engine = MagicMock()
    raw_engine.get_rpc_port.return_value = 23456
    raw_engine.initialize.return_value = 0
    manager = GlobalMemfabricTE()
    manager.configure(role=MEMFABRIC_ROLE_PREFILL, device_id=1, transfer_protocol=protocol)

    with patch.dict(sys.modules, {"memfabric_hybrid": _fake_memfabric(raw_engine)}):
        manager.get_transfer_engine("127.0.0.1")

    assert raw_engine.initialize.call_args.kwargs["data_op_type"] == expected


def test_memfabric_transfer_protocol_rejects_unknown_value():
    manager = GlobalMemfabricTE()

    with pytest.raises(ValueError, match="Invalid MemFabric transfer_protocol"):
        manager.configure(role=MEMFABRIC_ROLE_DECODE, device_id=0, transfer_protocol="rocev2")


def test_memfabric_dual_role_kv_both_pull_mode():
    prefill_engine = MagicMock()
    prefill_engine.initialize.return_value = 0
    prefill_engine.get_rpc_port.return_value = 31001
    prefill_engine.register_memory.return_value = 0
    prefill_engine.batch_transfer_sync_write.return_value = 0

    decode_engine = MagicMock()
    decode_engine.initialize.return_value = 0
    decode_engine.get_rpc_port.return_value = 31002
    decode_engine.register_memory.return_value = 0
    decode_engine.batch_transfer_sync_read.return_value = 0

    module = ModuleType("memfabric_hybrid")
    module.TransferEngine = MagicMock(side_effect=[prefill_engine, decode_engine])  # type: ignore[attr-defined]
    module.set_conf_store_tls = MagicMock()  # type: ignore[attr-defined]
    module.set_log_level = MagicMock()  # type: ignore[attr-defined]
    module.TransDataOpType = _FakeTransDataOpType  # type: ignore[attr-defined]

    manager = GlobalMemfabricTE()
    manager.configure(
        role=MEMFABRIC_ROLE_BOTH,
        device_id=2,
        transfer_protocol="device_urma",
        store_server_role=MEMFABRIC_ROLE_PREFILL,
    )

    with patch.dict(sys.modules, {"memfabric_hybrid": module}):
        backend = manager.get_transfer_engine("10.0.0.5")

    assert isinstance(backend, DualRoleMemfabricBackend)
    assert manager.unique_id == "10.0.0.5:31001"
    assert backend.get_rpc_port() == 31001
    prefill_engine.initialize.assert_called_once_with(
        "tcp://10.0.0.5",
        "10.0.0.5",
        MEMFABRIC_ROLE_PREFILL,
        2,
        store_server_role=MEMFABRIC_ROLE_PREFILL,
        data_op_type=_FakeTransDataOpType.DEVICE_URMA,
    )
    decode_engine.initialize.assert_called_once_with(
        "tcp://10.0.0.5",
        "10.0.0.5",
        MEMFABRIC_ROLE_DECODE,
        2,
        store_server_role=MEMFABRIC_ROLE_PREFILL,
        data_op_type=_FakeTransDataOpType.DEVICE_URMA,
    )

    manager.register_buffer([1000, 2000], [64, 128])
    assert prefill_engine.register_memory.call_args_list == [call(1000, 64), call(2000, 128)]
    assert decode_engine.register_memory.call_args_list == [call(1000, 64), call(2000, 128)]

    assert backend.batch_transfer_sync_read("peer:31001", [1000], [5000], [64]) == 0
    decode_engine.batch_transfer_sync_read.assert_called_once_with("peer:31001", [1000], [5000], [64])
    prefill_engine.batch_transfer_sync_read.assert_not_called()

    assert backend.batch_transfer_sync_write("peer:31002", [1000], [5000], [64]) == 0
    prefill_engine.batch_transfer_sync_write.assert_called_once_with("peer:31002", [1000], [5000], [64])
    decode_engine.batch_transfer_sync_write.assert_not_called()


def test_memfabric_dual_role_push_mode_advertises_decode_port():
    prefill_engine = MagicMock()
    prefill_engine.initialize.return_value = 0
    prefill_engine.get_rpc_port.return_value = 32001

    decode_engine = MagicMock()
    decode_engine.initialize.return_value = 0
    decode_engine.get_rpc_port.return_value = 32002

    module = ModuleType("memfabric_hybrid")
    module.TransferEngine = MagicMock(side_effect=[prefill_engine, decode_engine])  # type: ignore[attr-defined]
    module.set_conf_store_tls = MagicMock()  # type: ignore[attr-defined]
    module.set_log_level = MagicMock()  # type: ignore[attr-defined]
    module.TransDataOpType = _FakeTransDataOpType  # type: ignore[attr-defined]

    manager = GlobalMemfabricTE()
    manager.configure(
        role=MEMFABRIC_ROLE_BOTH,
        device_id=0,
        transfer_protocol="device_urma",
        store_server_role=MEMFABRIC_ROLE_DECODE,
    )

    with patch.dict(sys.modules, {"memfabric_hybrid": module}):
        backend = manager.get_transfer_engine("10.0.0.6")

    assert manager.unique_id == "10.0.0.6:32002"
    assert backend.get_rpc_port() == 32002


def test_memfabric_dual_role_validation_and_partial_failure():
    manager = GlobalMemfabricTE()
    with pytest.raises(ValueError, match="Invalid MemFabric store_server_role"):
        manager.configure(role=MEMFABRIC_ROLE_BOTH, device_id=0, store_server_role=MEMFABRIC_ROLE_BOTH)

    prefill_engine = MagicMock()
    prefill_engine.initialize.return_value = 0
    decode_engine = MagicMock()
    decode_engine.initialize.return_value = -2000

    module = ModuleType("memfabric_hybrid")
    module.TransferEngine = MagicMock(side_effect=[prefill_engine, decode_engine])  # type: ignore[attr-defined]
    module.set_conf_store_tls = MagicMock()  # type: ignore[attr-defined]
    module.set_log_level = MagicMock()  # type: ignore[attr-defined]
    module.TransDataOpType = _FakeTransDataOpType  # type: ignore[attr-defined]

    manager.configure(role=MEMFABRIC_ROLE_BOTH, device_id=0, transfer_protocol="device_urma")
    with (
        patch.dict(sys.modules, {"memfabric_hybrid": module}),
        pytest.raises(RuntimeError, match="DualRole Decode TransferEngine initialization failed"),
    ):
        manager.get_transfer_engine("127.0.0.1")
    with pytest.raises(RuntimeError, match="has not been initialized"):
        _ = manager.unique_id


def test_memfabric_dual_role_register_memory_logs_and_returns_error_code(caplog):
    prefill_engine = MagicMock()
    prefill_engine.register_memory.return_value = -2001
    decode_engine = MagicMock()
    decode_engine.register_memory.return_value = 0
    backend = DualRoleMemfabricBackend(prefill_engine, decode_engine, 31001)

    with caplog.at_level("ERROR"):
        assert backend.register_memory(4096, 128) == -2001
    assert "Prefill register_memory failed (ret=-2001)" in caplog.text

    caplog.clear()
    prefill_engine.register_memory.return_value = 0
    decode_engine.register_memory.return_value = -2002
    with caplog.at_level("ERROR"):
        assert backend.register_memory(8192, 256) == -2002
    assert "Decode register_memory failed (ret=-2002)" in caplog.text
