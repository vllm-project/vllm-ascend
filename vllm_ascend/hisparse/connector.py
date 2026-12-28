# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker and the role-tiered scheduler while reusing Core's HiSparse connector."""

from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorMetadata,
    HiSparseConnectorScheduler,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager

from vllm_ascend.hisparse.tiered.coordinator import AscendHiSparseCoordinator, get_ascend_hisparse_coordinator
from vllm_ascend.hisparse.tiered.layout import is_role_tiered
from vllm_ascend.hisparse.tiered.spec import HiSparseResidencyClass
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker


def _has_pending_restore(coordinator, state) -> bool:
    return any(coordinator.pending_transfers[i].is_restore for i in state.in_flight_transfers.values())


@dataclass
class AscendHiSparseConnectorMetadata(HiSparseConnectorMetadata):
    """Core's metadata with the device-only answer per residency class.

    Core's worker reads ``all_context_pages_on_device``; the Ascend worker
    marks each layer from its own class instead, so leader layers can take the
    device-only attention path while followers read host.
    """

    all_pages_on_device_by_class: dict[HiSparseResidencyClass, bool] = field(default_factory=dict)


class AscendHiSparseConnectorScheduler(HiSparseConnectorScheduler):
    """Core's scheduler with the per-class coordinator and metadata."""

    def build_connector_meta(self, scheduler_output) -> AscendHiSparseConnectorMetadata:
        metadata = super().build_connector_meta(scheduler_output)
        coordinator = self.coordinator
        assert isinstance(coordinator, AscendHiSparseCoordinator)
        return AscendHiSparseConnectorMetadata(
            **vars(metadata), all_pages_on_device_by_class=coordinator.last_pages_on_device_by_class
        )


class HiSparseConnector(CoreHiSparseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        # Core declares neither; the scheduler side swaps Core's scheduler.
        self.connector_scheduler: HiSparseConnectorScheduler | None = None
        self.connector_worker: AscendHiSparseConnectorWorker | None = None
        # Only the role-tiered layout needs the per-class coordinator and
        # metadata; without it Core's scheduler, coordinator and worker path
        # run as they are.
        self._role_tiered = is_role_tiered(vllm_config)
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            core = self.connector_scheduler if self._role_tiered else None
            if core is not None:
                self.connector_scheduler = AscendHiSparseConnectorScheduler(
                    async_speculative=core.async_speculative,
                    draft_kv_lookahead=core.draft_kv_lookahead,
                )
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_worker = AscendHiSparseConnectorWorker(vllm_config, kv_cache_config)

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        if not self._role_tiered:
            super().bind_kv_cache_manager(kv_cache_manager)
            return
        assert self.connector_scheduler is not None
        self.connector_scheduler.bind_coordinator(
            get_ascend_hisparse_coordinator(
                kv_cache_manager,
                num_reprefillable_tokens=self._vllm_config.num_reprefillable_tokens,
            )
        )

    def start_load_kv(self, forward_context, **kwargs) -> None:
        super().start_load_kv(forward_context, **kwargs)
        worker = self.connector_worker
        assert worker is not None
        metadata = self._get_connector_metadata()
        # Core's step flagged every layer from the all-classes answer; with the
        # role-tiered layout each class has its own (Core's metadata carries none).
        by_class = getattr(metadata, "all_pages_on_device_by_class", None)
        if by_class:
            worker.mark_pages_on_device_by_class(by_class)

    _restoring: set[str] | None = None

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
