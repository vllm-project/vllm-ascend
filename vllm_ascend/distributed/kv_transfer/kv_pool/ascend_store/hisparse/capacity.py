# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Capacity-only AscendStore child for disaggregated HiSparse Decode."""

from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend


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


class _CapacityMetadata(KVConnectorMetadata):
    """Preserve MultiConnector's child index without retaining request state."""


class HiSparseDecodeStore(KVConnectorBase_V1, SupportsHMA):
    """Join MemCache on workers without exposing HiSparse pages to the pool."""

    _backend: "MemcacheBackend | None" = None
    supports_transfer_polling = True
    supports_divergent_local_hybrid_hits = True

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole, kv_cache_config: "KVCacheConfig"):
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER:
            from vllm_ascend.device.hardware_profile import get_current_hardware_profile
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
                MemcacheBackend,
                validate_standalone_memcache_worker_config,
            )
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import (
                supports_eager_pool_init,
            )

            if not supports_eager_pool_init("kv_consumer"):
                raise ValueError("Cannot verify driver support for a capacity-only Decode pool")
            if get_current_hardware_profile().memcache_requires_standalone:
                validate_standalone_memcache_worker_config()
            self._backend = MemcacheBackend(
                vllm_config.parallel_config, extra_config=self._kv_transfer_config.kv_connector_extra_config
            )
            logger.info("HiSparse Decode joined MemCache in capacity-only mode (lookup and save disabled).")

    def shutdown(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int) -> tuple[int, bool]:
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int) -> None:
        pass

    def build_connector_meta(self, scheduler_output) -> KVConnectorMetadata:
        return _CapacityMetadata()

    def request_finished_all_groups(self, request, block_ids) -> tuple[bool, None]:
        return False, None

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs: Any) -> None:
        pass

    def wait_for_save(self) -> None:
        pass
