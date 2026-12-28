# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""QSA connector topology and native page options.

Platform validation runs before importing worker or operator modules.
"""

from __future__ import annotations

from copy import copy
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


def configure_qsa_hisparse_connector(vllm_config: VllmConfig) -> None:
    """Select the same native connector for the scheduler and workers, without changing global registration."""
    if not is_qwen4_target(getattr(vllm_config, "model_config", None)):
        return
    attention = getattr(vllm_config, "attention_config", None)
    if (
        getattr(attention, "hisparse_config", None) is None
        or qsa_options(vllm_config).get("qsa_resident_max_len") is None
    ):
        return

    # Core identifies the host pool by connector name. Override only its factory
    # module on a private config, leaving other engines and explicit plugins alone.
    transfer = copy(vllm_config.kv_transfer_config)
    assert transfer is not None
    module = f"{__package__}.hisparse_connector"
    if transfer.kv_connector == "MultiConnector":
        extra = transfer.kv_connector_extra_config
        children = list(extra["connectors"])
        # qsa_options validated the ordered HiSparse / MemFabric Pull pair.
        if children[0].get("kv_connector_module_path") is not None:
            return
        children[0] = dict(children[0], kv_connector_module_path=module)
        transfer.kv_connector_extra_config = dict(extra, connectors=children)
    elif transfer.kv_connector_module_path is None:
        transfer.kv_connector_module_path = module
    vllm_config.kv_transfer_config = transfer
