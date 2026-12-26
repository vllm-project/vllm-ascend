# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Transport configuration for the heterogeneous PD connector.

Every knob lives in ``kv_connector_extra_config``, the channel upstream
``MooncakeConnector`` already uses for ``rdma_host`` / ``advertise_host`` /
``device_name``, so one KV-transfer config describes both ends and no
environment variable or additional-config key is added.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig


RDMA_HOST_KEY = "rdma_host"
ADVERTISE_HOST_KEY = "advertise_host"
DEVICE_NAME_KEY = "device_name"
BIND_HOST_KEY = "bind_host"
PORT_OFFSET_KEY = "port_offset"
METADATA_TIMEOUT_KEY = "metadata_timeout_s"
METADATA_POLL_INTERVAL_KEY = "metadata_poll_interval_s"
VERIFY_BUILD_KEY = "verify_mooncake_build"
BIND_ANY = "0.0.0.0"
DEFAULT_METADATA_TIMEOUT_S = 5.0
DEFAULT_METADATA_POLL_INTERVAL_S = 0.1


def extra_config_of(vllm_config: VllmConfig) -> dict[str, Any]:
    transfer_config = vllm_config.kv_transfer_config
    if transfer_config is None:
        raise ValueError("MooncakeHeterogeneousConnector requires a kv_transfer_config.")
    extra_config = transfer_config.kv_connector_extra_config or {}
    if not isinstance(extra_config, dict):
        raise ValueError(f"kv_connector_extra_config must be a dict, got {type(extra_config).__name__}.")
    return extra_config


def read_str(extra_config: dict[str, Any], key: str) -> str | None:
    value = extra_config.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"kv_connector_extra_config.{key} must be a string, got {type(value).__name__}.")
    return value.strip() or None


def read_number(extra_config: dict[str, Any], key: str, default: float) -> float:
    value = extra_config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"kv_connector_extra_config.{key} must be a number, got {value!r}.")
    return float(value)


def read_flag(extra_config: dict[str, Any], key: str, default: bool) -> bool:
    value = extra_config.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"kv_connector_extra_config.{key} must be a boolean, got {value!r}.")
    return value
