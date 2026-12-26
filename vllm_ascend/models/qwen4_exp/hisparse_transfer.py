# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""QSA connector topology and native page options.

Platform validation runs before importing worker or operator modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_ascend.hisparse.transfer import uses_memfabric_pd

from .model_family import is_qwen4_target

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig


def is_qsa_pull(transfer: KVTransferConfig | None, *, native: bool) -> bool:
    """Native pages require ordered source binding and direct URMA access.

    Packed rows are reordered on the consumer and can use the other MemFabric protocols.
    """
    if transfer is None or transfer.kv_connector != "MultiConnector" or transfer.kv_role != "kv_consumer":
        return False
    children = (transfer.kv_connector_extra_config or {}).get("connectors", ())
    consumers = {
        child["kv_connector"]: child.get("kv_connector_extra_config") or {}
        for child in children
        if child.get("kv_role") == "kv_consumer" and child.get("kv_connector")
    }
    pull = consumers.get("MooncakeConnectorV2")
    if "HiSparseConnector" not in consumers or pull is None or pull.get("use_layerwise", False):
        return False
    if not native:
        return pull.get("transfer_backend") == "memfabric"
    return (
        [child.get("kv_connector") for child in children] == ["HiSparseConnector", "MooncakeConnectorV2"]
        and consumers["HiSparseConnector"].get("qsa_resident_max_len") is not None
        and uses_memfabric_pd(transfer, protocol="device_urma")
    )


QSA_OPTIONS = frozenset({"qsa_resident_max_len", "qsa_cold_start", "qsa_cold_pages", "qsa_lru_groups"})


def qsa_options(vllm_config: VllmConfig) -> dict:
    """Resolve the same options in the model, cache planner and HiSparse child."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    if getattr(transfer, "kv_connector", None) != "MultiConnector":
        if QSA_OPTIONS.intersection(extra) and (
            transfer.kv_connector != "HiSparseConnector" or transfer.kv_role != "kv_consumer"
        ):
            raise ValueError("Resident QSA requires a kv_consumer HiSparseConnector")
        return extra

    children = extra.get("connectors", ())
    if QSA_OPTIONS.intersection(extra) or any(
        child.get("kv_connector") != "HiSparseConnector"
        and QSA_OPTIONS.intersection(child.get("kv_connector_extra_config") or {})
        for child in children
    ):
        raise ValueError("Set QSA options inside the HiSparseConnector child of MultiConnector")
    options = [
        child.get("kv_connector_extra_config") or {}
        for child in children
        if child.get("kv_connector") == "HiSparseConnector"
    ]
    if not any(QSA_OPTIONS.intersection(opt) for opt in options):
        return {}

    if not is_qsa_pull(transfer, native=True):
        raise ValueError(
            "Native QSA P/D requires kv_consumer HiSparseConnector followed by MooncakeConnectorV2 "
            "with MemFabric Pull (device_urma, use_layerwise=false)"
        )
    return options[0]


def uses_native_qsa(vllm_config: VllmConfig) -> bool:
    """Only the native QSA child replaces the standard HiSparse scheduler and worker."""
    if not is_qwen4_target(getattr(vllm_config, "model_config", None)):
        return False
    attention = getattr(vllm_config, "attention_config", None)
    return (
        getattr(attention, "hisparse_config", None) is not None
        and qsa_options(vllm_config).get("qsa_resident_max_len") is not None
    )
