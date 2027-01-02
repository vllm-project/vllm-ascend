# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport import _MemFabricTransport
from vllm_ascend.distributed.kv_transfer.utils.memfabric_transfer_engine import (
    MEMFABRIC_ROLE_DECODE,
    MEMFABRIC_ROLE_PREFILL,
)


def _make_transport(*, is_kv_consumer: bool, extra_config: dict | None) -> _MemFabricTransport:
    instance = _MemFabricTransport.__new__(_MemFabricTransport)
    instance.kv_transfer_config = SimpleNamespace(
        is_kv_consumer=is_kv_consumer,
        kv_connector_extra_config=extra_config,
    )
    instance.side_channel_host = "10.1.2.3"
    return instance


@pytest.mark.parametrize(
    ("is_kv_consumer", "extra_config", "expected_role", "expected_store_role", "expected_protocol"),
    [
        (False, None, MEMFABRIC_ROLE_PREFILL, MEMFABRIC_ROLE_PREFILL, "device_urma"),
        (True, {}, MEMFABRIC_ROLE_DECODE, MEMFABRIC_ROLE_PREFILL, "device_urma"),
        (
            False,
            {"use_layerwise": True, "memfabric_transfer_protocol": "device_sdma"},
            MEMFABRIC_ROLE_PREFILL,
            MEMFABRIC_ROLE_DECODE,
            "device_sdma",
        ),
        (
            True,
            {"use_layerwise": True, "memfabric_transfer_protocol": "host_rdma"},
            MEMFABRIC_ROLE_DECODE,
            MEMFABRIC_ROLE_DECODE,
            "host_rdma",
        ),
    ],
)
def test_get_transfer_engine_configures_roles_and_protocol(
    is_kv_consumer: bool,
    extra_config: dict | None,
    expected_role: str,
    expected_store_role: str,
    expected_protocol: str,
) -> None:
    transport = _make_transport(is_kv_consumer=is_kv_consumer, extra_config=extra_config)
    fake_backend = MagicMock()
    fake_te = MagicMock()
    fake_te.get_transfer_engine.return_value = fake_backend

    with (
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport.global_memfabric_te", fake_te),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport.torch.npu.current_device", return_value=3),
    ):
        backend = transport._get_transfer_engine(device_name="npu:3")

    assert backend is fake_backend
    fake_te.configure.assert_called_once_with(
        role=expected_role,
        device_id=3,
        transfer_protocol=expected_protocol,
        store_server_role=expected_store_role,
    )
    fake_te.get_transfer_engine.assert_called_once_with("10.1.2.3")


def test_register_transfer_buffers_delegates_to_global_memfabric_te() -> None:
    transport = _make_transport(is_kv_consumer=False, extra_config={})
    fake_te = MagicMock()

    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transport.global_memfabric_te", fake_te):
        transport._register_transfer_buffers([0x1000, 0x2000], [4096, 8192])

    fake_te.register_buffer.assert_called_once_with([0x1000, 0x2000], [4096, 8192])
