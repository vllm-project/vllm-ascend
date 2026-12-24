# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Validate capacity-only AscendStore for disaggregated HiSparse Decode."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def validate_hisparse_decode_store(config: "VllmConfig") -> None:
    """Validate the parent before MultiConnector replaces it with child configs."""
    transfer = config.kv_transfer_config
    if transfer is None:
        raise ValueError("HiSparse Decode capacity requires kv_transfer_config")
    children = transfer.kv_connector_extra_config["connectors"]
    expected = ["HiSparseConnector", "MooncakeConnectorV2", "AscendStoreConnector"]
    if [child.get("kv_connector") for child in children] != expected:
        raise ValueError(f"HiSparse Decode capacity requires exactly these children in order: {expected}")
    if transfer.kv_connector_module_path or any(
        child.get("kv_role") != "kv_consumer" or child.get("kv_connector_module_path") for child in children
    ):
        raise ValueError("HiSparse Decode capacity requires built-in kv_consumer children")
    source = children[0].get("kv_connector_extra_config") or {}
    if source.get("transfer_backend", "memfabric") != "memfabric":
        raise ValueError("HiSparse Decode capacity requires a MemFabric Host pool")
    pd = children[1].get("kv_connector_extra_config") or {}
    if (
        pd.get("transfer_backend") != "memfabric"
        or pd.get("use_layerwise", False) is not False
        or pd.get("local_decode_benchmark", False) is not False
    ):
        raise ValueError("HiSparse Decode capacity requires MemFabric Pull (use_layerwise=false)")
    store = children[2].get("kv_connector_extra_config") or {}
    if (
        str(store.get("backend", "")).lower() != "memcache"
        or any(
            store.get(key, False) is not False
            for key in ("enable_lookup", "save_decode_cache", "use_layerwise", "load_async")
        )
        or any(key in store for key in ("store_tp_size", "consumer_is_to_put", "consumer_is_to_load"))
    ):
        raise ValueError(
            "HiSparse Decode requires capacity-only MemCache: backend=memcache, enable_lookup=false, "
            "save_decode_cache=false, use_layerwise=false, load_async=false without store_tp_size or legacy options"
        )
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.speculative_config is not None
    ):
        raise ValueError("HiSparse Decode capacity requires PP=PCP=DCP=1 and no speculative decoding")
    hisparse = config.attention_config.hisparse_config
    if hisparse is None or not hisparse.eager_host_mirror:
        raise ValueError("HiSparse Decode capacity requires eager_host_mirror=true")
