# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker while reusing the Core HiSparse scheduler."""

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector

from vllm_ascend.hisparse import HISPARSE_GROUPED_QUERY_LEN, supports_hisparse_resident_decode_graph
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker
from vllm_ascend.utils import vllm_version_is


def _has_pending_restore(coordinator, state) -> bool:
    if vllm_version_is("0.35.0"):
        return any(coordinator.pending_spills[i].restore for i in state.pending_pages.values())
    return any(coordinator.pending_transfers[i].is_restore for i in state.in_flight_transfers.values())


class HiSparseConnector(CoreHiSparseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_scheduler = None
        self.connector_worker = AscendHiSparseConnectorWorker(vllm_config, kv_cache_config)

    _restoring: set[str] | None = None

    @property
    def has_unordered_loads(self) -> bool:
        # V2 caches this capability after cache registration. A standalone
        # restore is enqueued on the compute stream after the preceding draft.
        # Keep the Core fence for external loaders and host copy-on-write.
        worker = self.connector_worker
        cfg = self._vllm_config
        if (
            type(worker) is AscendHiSparseConnectorWorker
            and worker._initialized
            and not worker.async_restore
            and worker.shared_host_region is None
            and worker.is_host_writer
            and has_kv_transfer_group()
            and get_kv_transfer_group() is self
            and cfg.scheduler_config.async_scheduling is False
            and cfg.scheduler_config.max_num_seqs == 1
            and cfg.cache_config.enable_prefix_caching is False
            and cfg.num_speculative_tokens == HISPARSE_GROUPED_QUERY_LEN - 1
            and supports_hisparse_resident_decode_graph(cfg)
        ):
            return False
        return super().has_unordered_loads

    def enable_async_restore(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.async_restore = True
        else:
            self._restoring = set()

    def filter_restoring_requests(self, connector_output, metadata) -> None:
        waiting = self._restoring
        if waiting is None or not (waiting or connector_output.finished_recving):
            return
        if not connector_output.finished_recving and not (
            metadata and (metadata.completed_transfer_counts or metadata.enqueued_transfer_counts)
        ):
            return
        assert self.connector_scheduler is not None
        coordinator = self.connector_scheduler.coordinator
        waiting.update(connector_output.finished_recving or ())
        ready = set()
        for request_id in waiting:
            state = coordinator.request_states.get(request_id)
            # Ordinary spills do not block decode.
            if state is None or not _has_pending_restore(coordinator, state):
                ready.add(request_id)
        waiting.difference_update(ready)
        connector_output.finished_recving = ready or None
