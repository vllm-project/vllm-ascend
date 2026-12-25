# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Connector topology checks shared by platform validation and HiSparse workers.

Platform validation runs before importing worker or operator modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig


def memfabric_pd_options(transfer: KVTransferConfig | None) -> tuple[bool, dict | None]:
    """Return whether this is MemFabric PD and the Decode options, if any."""
    if transfer is None or transfer.kv_connector != "MultiConnector":
        return False, None
    producer = False
    for child in (transfer.kv_connector_extra_config or {}).get("connectors", []):
        if child.get("kv_connector") != "MooncakeConnectorV2":
            continue
        extra = child.get("kv_connector_extra_config") or {}
        role = child.get("kv_role")
        if role in ("kv_consumer", "kv_both"):
            if extra.get("transfer_backend") == "memfabric":
                return True, extra
            if extra.get("hisparse_shared_urma") is True:
                raise ValueError("hisparse_shared_urma=true requires transfer_backend=memfabric")
        elif role == "kv_producer" and extra.get("transfer_backend") == "memfabric":
            producer = True
    return producer, None


def uses_memfabric_pd(transfer: KVTransferConfig | None, *, protocol: str | None = None) -> bool:
    _, consumer = memfabric_pd_options(transfer)
    if consumer is None:
        return False
    if protocol is None:
        return True
    configured = consumer.get("memfabric_transfer_protocol", "device_urma") or "sdma"
    return configured.strip().lower() == protocol
