# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Select the Ascend worker while reusing the Core HiSparse scheduler."""

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnectorMetadata
from vllm.utils.math_utils import cdiv

from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker
from vllm_ascend.utils import vllm_version_is


def _has_pending_restore(coordinator, state) -> bool:
    if vllm_version_is("0.35.0"):
        return any(coordinator.pending_spills[i].restore for i in state.pending_pages.values())
    return any(coordinator.pending_transfers[i].is_restore for i in state.in_flight_transfers.values())


class HiSparseConnector(CoreHiSparseConnector):
    _resident_max_len: int | None = None
    _cold_range = (0, 0)
    _resident_packing = 1

    def __init__(self, vllm_config, role, kv_cache_config):
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        extra = getattr(transfer, "kv_connector_extra_config", None) or {}
        if extra.get("qsa_resident_max_len") is not None or "qsa_cold_pages" in extra or "qsa_cold_start" in extra:
            # Keep Qwen-specific modules out of unrelated connector processes.
            from vllm_ascend.models.qwen4_exp.cache_config import (
                is_qsa_hisparse_enabled,
                qsa_cold_range,
                qsa_resident_max_len,
                qsa_resident_packing,
            )

            self._resident_max_len = qsa_resident_max_len(vllm_config)
            self._cold_range = qsa_cold_range(vllm_config)
            self._resident_packing = qsa_resident_packing(vllm_config)
            if not is_qsa_hisparse_enabled(vllm_config):
                raise ValueError("Resident QSA requires Qwen4Exp HiSparse")
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_scheduler = None
        self.connector_worker = AscendHiSparseConnectorWorker(vllm_config, kv_cache_config)
        self.connector_worker.native_qsa = self._resident_max_len is not None

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        if self._resident_max_len is None:
            return
        assert self.connector_scheduler is not None
        coordinator = self.connector_scheduler.coordinator
        if coordinator is None or not coordinator.device_managers:
            raise RuntimeError("Resident QSA requires device-managed HiSparse pages")
        if self._cold_range[1] or self._resident_packing > 1:
            from vllm_ascend.hisparse.qsa import QSADeviceManager

            policy = QSADeviceManager.config(
                cold_start=self._cold_range[0], cold_end=self._cold_range[1], resident_packing=self._resident_packing
            )
            if any(manager.manager_config != policy for manager in coordinator.device_managers):
                raise RuntimeError("QSA cold range does not match the device allocation policy")
        else:
            # Core's default admission assumes older pages can spill to Host.
            for manager in coordinator.device_managers:
                manager.max_admission_blocks_per_request = cdiv(self._resident_max_len, manager.block_size)
        kv_cache_manager.reclaim_blocks = None

    def build_connector_meta(self, scheduler_output):
        if self._resident_max_len is None:
            return super().build_connector_meta(scheduler_output)
        assert self.connector_scheduler is not None
        coordinator = self.connector_scheduler.coordinator
        assert coordinator is not None
        scheduled = scheduler_output.num_scheduled_tokens
        cached = scheduler_output.scheduled_cached_reqs
        computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
        computed.update((req.req_id, req.num_computed_tokens) for req in scheduler_output.scheduled_new_reqs)
        requests = ((req_id, computed[req_id], count) for req_id, count in scheduled.items())
        all_resident = True
        if self._cold_range[1] or self._resident_packing > 1:
            # Check physical coverage in the compact device table, leaving the
            # Host group and scheduler token positions in logical coordinates.
            first = coordinator.device_managers[0]
            policy = first.manager_config.params
            requests = (
                (req_id, 0, policy.physical_pages(start + count) * first.block_size)
                for req_id, start, count in requests
            )
            all_resident = not policy.cold_end or all(
                computed[req_id] + count <= policy.cold_start * first.block_size for req_id, count in scheduled.items()
            )
        if not coordinator.all_context_pages_on_device(requests):
            raise RuntimeError("Resident QSA cannot read a missing HiSparse device page")
        # Bind the new page IDs before graph replay. The native planes are
        # authoritative, so never schedule packed mirrors, spills or hot buffers.
        scheduler_output.has_sync_kv_loads = True
        return HiSparseConnectorMetadata(
            command=None,
            host_cow_copies=(),
            host_block_ids=(),
            row_mirrors={},
            all_context_pages_on_device=all_resident,
            residency_updates=coordinator.take_residency_updates(scheduled),
        )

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
