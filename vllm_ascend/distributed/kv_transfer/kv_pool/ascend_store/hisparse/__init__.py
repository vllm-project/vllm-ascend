# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""AscendStore integration for HiSparse KV caches."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig


def is_passive_hisparse_pd_store(transfer: "KVTransferConfig | None") -> bool:
    """Recognize a Decode store that contributes MemCache capacity only."""
    if (
        transfer is None
        or transfer.kv_connector != "MultiConnector"
        or transfer.kv_connector_module_path is not None
        or transfer.kv_role != "kv_consumer"
    ):
        return False
    children = transfer.kv_connector_extra_config.get("connectors", ())
    if len(children) != 3 or any(
        child.get("kv_role") != "kv_consumer" or child.get("kv_connector_module_path") for child in children
    ):
        return False
    extras = {child.get("kv_connector"): child.get("kv_connector_extra_config") or {} for child in children}
    if extras.keys() != {"HiSparseConnector", "MooncakeConnectorV2", "AscendStoreConnector"}:
        return False

    mooncake = extras["MooncakeConnectorV2"]
    store = extras["AscendStoreConnector"]
    return (
        extras["HiSparseConnector"].get("transfer_backend") == "memfabric"
        and mooncake.get("transfer_backend") == "memfabric"
        and mooncake.get("use_layerwise", False) is False
        and str(store.get("backend", "")).lower() == "memcache"
        and store.get("enable_lookup") is False
        and store.get("save_decode_cache", False) is False
        and store.get("use_layerwise", False) is False
        and store.get("load_async", False) is False
        and not {"consumer_is_to_load", "consumer_is_to_put"}.intersection(store)
    )
