# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store engine setup, deferred publication and asynchronous ownership."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.backend import (
    MooncakeEmbeddingStoreBackend,
    _StoreSave,
)
from vllm.distributed.mooncake_store import DEFAULT_TENANT_ID, MooncakeStoreConfig
from vllm.logger import logger
from vllm.utils.network_utils import get_ip

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.memory import AscendProducerMemoryPool
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_client import AscendMooncakeEmbeddingStoreClient
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.transfer import AscendMooncakeTransfer


def use_store_independent_te() -> bool:
    """Select the KV-Pool-compatible independent Store topology."""
    if os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1":
        return False
    raw = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG")
    if not raw:
        return False
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object") from error
    if not isinstance(config, dict):
        raise ValueError("ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object")
    return True


def ensure_mooncake_store_imported() -> None:
    """Load Store bindings before the TransferEngine bindings.

    Mooncake's Python extensions share TransferEngine type registration. The
    Store extension must be loaded before ``mooncake.engine`` creates the
    process-wide engine that is later passed to ``MooncakeDistributedStore``.
    """
    try:
        import mooncake.store  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as error:
        raise ImportError("Install mooncake with Store support to enable cross_encoder_cache.") from error


def _setup_store_engine(
    store: Any,
    config: MooncakeStoreConfig,
    local_hostname: str,
    topology: str,
    transfer_engine: Any | None = None,
) -> None:
    """Attach an EC engine or let Store create an engine with no local buffer."""
    setup_kwargs: dict[str, Any] = {}
    local_buffer_size = 0
    if config.mode == "embedded" and config.enable_offload:
        setup_kwargs["enable_ssd_offload"] = True
    if transfer_engine is not None:
        setup_kwargs["engine"] = transfer_engine.get_engine()
        local_hostname = f"{local_hostname}:{transfer_engine.get_rpc_port()}"
        local_buffer_size = config.local_buffer_size
    if config.tenant_id != DEFAULT_TENANT_ID:
        setup_kwargs["tenant_id"] = config.tenant_id
    ret = store.setup(
        local_hostname,
        config.metadata_server,
        config.global_segment_size,
        local_buffer_size,
        config.protocol,
        config.device_name,
        config.master_server_address,
        **setup_kwargs,
    )
    if ret != 0:
        if transfer_engine is not None:
            raise RuntimeError("Initialize MooncakeDistributedStore failed.")
        raise RuntimeError(f"Initialize {topology} MooncakeDistributedStore failed: {ret}")


def create_ascend_mooncake_embedding_store_client(
    staging_pool: AscendProducerMemoryPool,
    registration_transfer: AscendMooncakeTransfer,
    read_buffer_bytes: int = 128 * 1024**2,  # 128 MiB
    *,
    preferred_segment: str | None = None,
) -> AscendMooncakeEmbeddingStoreClient:
    """Create an embedding Store using the selected Ascend engine topology."""
    config = MooncakeStoreConfig.load_from_config()
    if config.protocol != "ascend":
        raise ValueError("Ascend cross_encoder_cache requires Mooncake Store protocol='ascend'")

    try:
        from mooncake.store import (  # type: ignore
            MooncakeDistributedStore,
            ObjectDataType,
            ReplicateConfig,
        )
    except ImportError as error:
        raise ImportError("Install mooncake with Store support to enable cross_encoder_cache.") from error

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import rdma_utils

    store = MooncakeDistributedStore()
    local_hostname = rdma_utils.get_requester_local_hostname(get_ip())
    use_fabric_mem = os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1"
    use_store_independent = use_store_independent_te()
    if not use_fabric_mem and os.getenv("ASCEND_BUFFER_POOL"):
        raise ValueError("Ascend cross_encoder_cache does not support ASCEND_BUFFER_POOL")
    if use_fabric_mem:
        # Mooncake only tags a TransferEngine as Store-owned and reads the
        # FabricMem setting while Store initializes that engine. Passing the
        # already initialized EC P2P engine would keep store=false and
        # use_fabric_mem=false. As in Ascend's KV Store backend, the effective
        # local buffer is zero in this mode; Store owns only its FabricMem
        # global segment. The EC staging slab remains registered solely with
        # the worker-owned P2P engine and is not registered again here.
        _setup_store_engine(store, config, local_hostname, "FabricMem")
        engine_topology = "Store-owned FabricMem TransferEngine"
        effective_local_buffer_size = 0
    elif use_store_independent:
        _setup_store_engine(store, config, local_hostname, "independent")
        engine_topology = "Store-owned independently configured TransferEngine"
        effective_local_buffer_size = 0
    else:
        transfer_engine = registration_transfer._ensure_engine()
        _setup_store_engine(store, config, local_hostname, "shared", transfer_engine)
        engine_topology = "shared EC/Store RoCE TransferEngine"
        effective_local_buffer_size = config.local_buffer_size

    replicate_config = ReplicateConfig()
    replicate_config.data_type = ObjectDataType.TENSOR
    segment = rdma_utils.get_configured_preferred_segment({"preferred_segment": preferred_segment})
    if segment is not None:
        replicate_config.preferred_segment = segment
    logger.info(
        "Initialized embedding Mooncake store with %s mode=%s global_segment_size=%d local_buffer_size=%d",
        engine_topology,
        config.mode,
        config.global_segment_size,
        effective_local_buffer_size,
    )
    return AscendMooncakeEmbeddingStoreClient(
        store,
        staging_pool,
        replicate_config=replicate_config,
        read_buffer_bytes=read_buffer_bytes,
        use_fabric_mem=use_fabric_mem,
        use_store_independent_te=use_store_independent,
    )


class AscendDeferredStoreBackend(MooncakeEmbeddingStoreBackend):
    """Reuse core publication state and budgets, adapting only NPU readiness."""

    store_client: AscendMooncakeEmbeddingStoreClient

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Core admission takes this lock too. Keep the new entry invisible to
        # a concurrent publisher until its NPU readiness event is installed.
        self._pending_lock = threading.RLock()

    def _enqueue_save(self, identifier: str, tensor: torch.Tensor) -> bool:
        with self._pending_lock:
            admitted = super()._enqueue_save(identifier, tensor)
            if admitted and tensor.device.type == "npu":
                try:
                    event = torch.npu.Event()
                    event.record(torch.npu.current_stream(tensor.device))
                    self._pending[identifier][1].ready_event = event
                except BaseException:
                    self.store_client._poison([tensor])
                    raise
            return admitted

    def _save(self, pool_key: str, save: _StoreSave) -> None:
        if save.tensor is not None and save.tensor.device.type == "npu":
            torch.npu.set_device(save.tensor.device)
        super()._save(pool_key, save)
