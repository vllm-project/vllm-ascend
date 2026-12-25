# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Connector topology checks shared by platform validation and HiSparse workers.

Platform validation runs before importing worker or operator modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig


def uses_memfabric_pd(transfer: KVTransferConfig | None, *, protocol: str | None = None) -> bool:
    if transfer is None or transfer.kv_connector != "MultiConnector":
        return False
    for child in (transfer.kv_connector_extra_config or {}).get("connectors", []):
        if child.get("kv_connector") != "MooncakeConnectorV2" or child.get("kv_role") not in ("kv_consumer", "kv_both"):
            continue
        extra = child.get("kv_connector_extra_config") or {}
        if extra.get("transfer_backend") != "memfabric":
            continue
        configured = extra.get("memfabric_transfer_protocol", "device_urma") or "sdma"
        if protocol is None or configured.strip().lower() == protocol:
            return True
    return False
