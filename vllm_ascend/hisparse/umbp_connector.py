# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""HiSparse-scoped UMBP connector backed by the Ascend PD shared pool."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp import (
    UMBPStoreConnector,
    UMBPStoreKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    KVLayoutPlanner,
    RankTopology,
    UMBPNamespace,
    tp_replicated_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)

from vllm_ascend.hisparse.umbp_runtime import (
    AscendUMBRuntime,
    HiSparseUMBRuntimeConfig,
)
from vllm_ascend.hisparse.umbp_worker import HiSparseUMBPStoreConnectorWorker

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


class HiSparseUnifiedMemoryPoolConnector(UMBPStoreConnector):
    """Reuse the generic UMBP lifecycle with HiSparse-owned Ascend setup."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        topology = RankTopology.from_vllm_config(vllm_config)
        options = dict(vllm_config.kv_transfer_config.kv_connector_extra_config)
        runtime_config = HiSparseUMBRuntimeConfig(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            options=options,
            dp_index=int(getattr(vllm_config.parallel_config, "data_parallel_index", 0) or 0),
        ).resolve_for_rank_count(topology.rank_count)
        if topology.pp_size > 1:
            raise NotImplementedError("HiSparse unified memory pool does not support pipeline parallelism")
        runtime = AscendUMBRuntime.from_config(runtime_config)
        self._runtime = runtime
        self._topology = topology
        self._dedup_tp_replicated = bool(runtime_config.options.get("dedup_tp_replicated_kv", True))
        self._replicated_groups: frozenset[int] = frozenset()
        self._store_submitted = False
        self._kv_cache_events: UMBPStoreKVEvents | None = None
        self._namespace: UMBPNamespace | None = None
        self.connector_scheduler: UMBPStoreConnectorScheduler | None = None
        self.connector_worker: HiSparseUMBPStoreConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = UMBPStoreConnectorScheduler(vllm_config, kv_cache_config, None, None, topology)
            namespace = UMBPNamespace.configured(vllm_config)
            if namespace is not None:
                self._bind_scheduler_namespace(namespace)
            return
        if role != KVConnectorRole.WORKER:
            raise ValueError(f"Unsupported KV connector role: {role}")

        self._namespace = UMBPNamespace.from_vllm_config(vllm_config, kv_cache_config)
        layout = KVLayoutPlanner.from_kv_cache_config(kv_cache_config)
        if self._dedup_tp_replicated:
            self._replicated_groups = tp_replicated_group_ids(kv_cache_config, topology)
        self.connector_worker = HiSparseUMBPStoreConnectorWorker(
            runtime.create_worker_handle(self._namespace.value, topology, layout.describe(topology)),
            layout,
            codec=self._codec(self._namespace),
            report_failed_requests=len(kv_cache_config.kv_cache_groups) > 1,
            enable_kv_cache_events=bool(
                vllm_config.kv_events_config and vllm_config.kv_events_config.enable_kv_cache_events
            ),
        )
