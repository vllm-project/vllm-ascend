# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Validate capacity-only AscendStore for disaggregated HiSparse Decode."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig


def is_hisparse_decode_store(transfer: "KVTransferConfig") -> bool:
    """Identify a Decode candidate before validating its PD transport."""
    return (
        transfer.kv_role == "kv_consumer"
        and transfer.has_connector("HiSparseConnector")
        and transfer.has_connector("AscendStoreConnector")
    )


def validate_hisparse_decode_topology(config: "VllmConfig") -> None:
    """Validate the parent before MultiConnector replaces it with child configs."""
    from vllm_ascend.hisparse.host_pool import uses_memfabric_pd

    transfer = config.kv_transfer_config
    if transfer is None:
        raise ValueError("HiSparse Decode capacity requires kv_transfer_config")
    children = transfer.kv_connector_extra_config["connectors"]
    if (
        len(children) != 3
        or children[0].get("kv_connector") != "HiSparseConnector"
        or children[2].get("kv_connector") != "AscendStoreConnector"
    ):
        raise ValueError(
            "HiSparse Decode capacity requires HiSparseConnector, one PD transport and AscendStoreConnector in order"
        )
    if transfer.kv_connector_module_path or any(
        child.get("kv_role") != "kv_consumer" or child.get("kv_connector_module_path") for child in children
    ):
        raise ValueError("HiSparse Decode capacity requires built-in kv_consumer children")
    if not uses_memfabric_pd(transfer):
        raise ValueError("HiSparse Decode requires a supported PD transport with transfer_backend=memfabric")
    hisparse = config.attention_config.hisparse_config
    if hisparse is None or not hisparse.eager_host_mirror:
        raise ValueError("HiSparse Decode capacity requires eager_host_mirror=true")


def validate_hisparse_decode_store(config: "VllmConfig") -> None:
    """Check the expanded AscendStore config before constructing any connector."""
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import is_capacity_only

    if not is_capacity_only(config):
        raise ValueError(
            "HiSparse Decode requires capacity-only AscendStore: set enable_lookup=false, "
            "save_decode_cache=false, omit store_tp_size and use --no-enable-prefix-caching on Decode"
        )
    transfer = config.kv_transfer_config
    assert transfer is not None
    store = transfer.kv_connector_extra_config
    if (
        str(store.get("backend", "mooncake")).lower() not in ("memcache", "mooncake")
        or store.get("use_layerwise", False) is not False
        or store.get("load_async", False) is not False
        or "consumer_is_to_put" in store
        or "consumer_is_to_load" in store
    ):
        raise ValueError(
            "HiSparse Decode requires backend=memcache or mooncake, "
            "use_layerwise=false, load_async=false without legacy options"
        )
