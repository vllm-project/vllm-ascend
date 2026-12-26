# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker while reusing the Core HiSparse scheduler."""

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector

from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker
from vllm_ascend.utils import vllm_version_is


def _has_pending_restore(coordinator, state) -> bool:
    if vllm_version_is("0.35.0"):
        return any(coordinator.pending_spills[i].restore for i in state.pending_pages.values())
    return any(coordinator.pending_transfers[i].is_restore for i in state.in_flight_transfers.values())


class HiSparseConnector(CoreHiSparseConnector):
    worker_cls = AscendHiSparseConnectorWorker

    def __new__(cls, vllm_config=None, role=None, kv_cache_config=None):
        # The connector factory resolves this class by name, including inside MultiConnector.
        if cls is HiSparseConnector and vllm_config is not None:
            from vllm_ascend.models.qwen4_exp.hisparse_transfer import uses_native_qsa

            if uses_native_qsa(vllm_config):
                from vllm_ascend.models.qwen4_exp.hisparse_connector import QSAHiSparseConnector

                return super().__new__(QSAHiSparseConnector)
        return super().__new__(cls)

    def __init__(self, vllm_config, role, kv_cache_config):
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_scheduler = None
        self.connector_worker = self.worker_cls(vllm_config, kv_cache_config)

    _restoring: set[str] | None = None

    def configure_memfabric_pull(self, connectors, vllm_config, kv_cache_config):
        self.enable_async_restore()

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
