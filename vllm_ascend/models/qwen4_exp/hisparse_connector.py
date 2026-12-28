# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Native QSA HiSparse scheduling and worker integration."""

from dataclasses import dataclass, replace

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorMetadata,
    HiSparseConnectorScheduler,
)
from vllm.utils.math_utils import cdiv

from vllm_ascend.hisparse.connector import HiSparseConnector as AscendHiSparseConnector
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

from .cache_config import qsa_cold_range, qsa_resident_max_len, qsa_resident_packing
from .hisparse_scheduler import QSADeviceManager, bind_qsa_pull_prefix


@dataclass
class QSAConnectorMetadata(HiSparseConnectorMetadata):
    # Logical Host prefix and its compact physical row in each device group.
    qsa_imports: dict[str, tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]]


def _prefix_ids(manager, request_id, count):
    blocks = manager.req_to_blocks.get(request_id, ())[:count]
    if len(blocks) != count or any(block.is_null for block in blocks):
        raise RuntimeError("Missing QSA page in imported prefix")
    return tuple(block.block_id for block in blocks)


def _take_qsa_imports(coordinator, scheduled, computed, *, direct=False):
    first = coordinator.device_managers[0]
    imports = {}
    for request_id in scheduled:
        pull = first.pulls.get(request_id)
        if pull is None:
            continue
        # On a full prompt hit the scheduler may replay the final token.
        tokens = computed[request_id]
        if not pull.ready or tokens > pull.num_tokens:
            raise RuntimeError("Cannot decode before the QSA prefix Pull completes")
        logical = cdiv(tokens, first.block_size)
        physical = first.manager_config.params.physical_pages(tokens)
        if logical and not direct:
            imports[request_id] = (
                _prefix_ids(coordinator.host_manager, request_id, logical),
                tuple(_prefix_ids(manager, request_id, physical) for manager in coordinator.device_managers),
            )
        del first.pulls[request_id]
    return imports


def _check_qsa_refill(failed: torch.Tensor) -> None:
    if failed.item():
        raise RuntimeError("QSA could not refill a selected cold group. Refusing the decode output.")


class _QSARefillOutput:
    """Check each step's private CPU snapshot at the runner's existing output fence."""

    def __init__(self, connector, worker):
        self._connector = connector
        self._worker = worker

    def __getattr__(self, name):
        return getattr(self._connector, name)

    def transfer_results_taker(self):
        take = self._connector.transfer_results_taker()
        if not self._worker.refill_check_pending:
            return take
        # AsyncOutput waits for the main stream after obtaining this callback.
        # Its copy event covers this snapshot, even if a later step has started.
        failed = self._worker.refill_failed.to("cpu", non_blocking=True, copy=True)
        self._worker.refill_check_pending = False

        def check(output):
            if take is not None:
                take(output)
            _check_qsa_refill(failed)

        return check


class QSAHiSparseConnectorWorker(AscendHiSparseConnectorWorker):
    """Native QSA owns its device planes and writes any cold KV directly."""

    refill_failed: torch.Tensor | None = None
    refill_check_pending = False

    def _init_dma(self) -> None:
        super()._init_dma()
        if qsa_cold_range(self.vllm_config)[1]:
            runtime = self.cache_handles[0].runtime
            self.refill_failed = torch.zeros(1, device=runtime.device, dtype=torch.int32)
            runtime.host_pool._qsa_refill_failed = self.refill_failed

    def take_transfer_updates(self):
        # Non-final PP stages and connectors without an output callback
        # still pass through post_forward before they return their result.
        if self.refill_check_pending:
            assert self.refill_failed is not None
            self.refill_check_pending = False
            _check_qsa_refill(self.refill_failed.cpu())
        return super().take_transfer_updates()

    def _stage_row_mirror_mapping(self, num_tokens: int) -> None:
        # Keep Core's forward token count but skip its packed-row snapshot.
        return

    def start_step(self, metadata, request_state_indices, request_ids=None, num_tokens=0) -> None:
        super().start_step(metadata, request_state_indices, request_ids, num_tokens=num_tokens)
        if self.refill_failed is not None and num_tokens:
            self.refill_failed.zero_()
            self.refill_check_pending = True
        if metadata.qsa_imports:
            # Core has refreshed the request-to-state map for this batch.
            if request_state_indices is None or request_ids is None:
                raise RuntimeError("HiSparse QSA imports require an active decode batch")
            from .hisparse_import import restore_qsa_imports

            restore_qsa_imports(self, metadata.qsa_imports, request_ids)


# MultiConnector serializes statistics by class name and looks them up by
# registry key. Use the public name even when selected via a model module.
class HiSparseConnector(AscendHiSparseConnector):
    worker_cls = QSAHiSparseConnectorWorker
    _cold_range = (0, 0)
    direct_qsa_pull = False

    def __init__(self, vllm_config, role, kv_cache_config):
        self._resident_max_len = qsa_resident_max_len(vllm_config)
        self._resident_packing = qsa_resident_packing(vllm_config)
        self._cold_range = qsa_cold_range(vllm_config)
        if role != KVConnectorRole.SCHEDULER:
            super().__init__(vllm_config, role, kv_cache_config)
            return

        # Native QSA retains its device blocks. Core's general KV capacity log
        # already counts them. Its extra HiSparse estimate assumes tail-only
        # residency. TODO: Use super() once Core lets managers opt out of that estimate.
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_worker = None
        self.connector_scheduler = HiSparseConnectorScheduler(
            async_speculative=bool(
                vllm_config.scheduler_config.async_scheduling and vllm_config.speculative_config is not None
            ),
            draft_kv_lookahead=vllm_config.num_lookahead_tokens,
        )

    def enable_async_restore(self) -> None:
        # QSA imports native planes on the forward stream and never stages packed row mirrors.
        return

    def wrap_hisparse_output(self, connector):
        worker = self.connector_worker
        if isinstance(worker, QSAHiSparseConnectorWorker) and worker.refill_failed is not None:
            return _QSARefillOutput(connector, worker)
        return connector

    def configure_memfabric_pull(self, connectors, vllm_config, kv_cache_config):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparseMooncakePullConnector

        if (
            len(connectors) != 2
            or connectors[0] is not self
            or not isinstance(connectors[1], _HiSparseMooncakePullConnector)
        ):
            return
        if self.supports_direct_qsa_pull(vllm_config, kv_cache_config):
            # The scheduler and receiver must agree on the same landing pages.
            self.direct_qsa_pull = True
            if self.connector_worker is not None:
                worker = connectors[1].connector_worker
                assert worker is not None
                worker.direct_qsa_pull = True

    def supports_direct_qsa_pull(self, vllm_config, kv_cache_config) -> bool:
        """The destination must own every native page for this request."""
        if self._resident_max_len is None or self._cold_range[1] or kv_cache_config.hisparse_shared_host_pool:
            return False
        from vllm_ascend.models.qwen4_exp.c8_formats import qsa_mx_format

        cache = vllm_config.cache_config
        fmt = qsa_mx_format(cache.cache_dtype)
        return (
            fmt is not None and self._resident_packing == fmt.resident_packing and cache.enable_prefix_caching is False
        )

    _qsa_pull_apc = False

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return self._qsa_pull_apc

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        assert self.connector_scheduler is not None
        coordinator = self.connector_scheduler.coordinator
        if coordinator is None or not coordinator.device_managers:
            raise RuntimeError("Resident QSA requires device-managed HiSparse pages")

        first = coordinator.device_managers[0]
        if not isinstance(first, QSADeviceManager):
            raise RuntimeError("Resident QSA requires a native device allocation policy")
        policy = QSADeviceManager.config(
            cold_start=self._cold_range[0],
            cold_end=self._cold_range[1],
            resident_packing=self._resident_packing,
            allow_import=first.manager_config.params.allow_import,
        )
        if any(manager.manager_config != policy for manager in coordinator.device_managers):
            raise RuntimeError("QSA cold range does not match the device allocation policy")
        if self.direct_qsa_pull and (
            kv_cache_manager.enable_caching or not policy.params.allow_import or self._cold_range[1]
        ):
            raise ValueError("Direct QSA Pull requires uncached full-resident MX imports")
        if kv_cache_manager.enable_caching:
            if not policy.params.allow_import:
                raise ValueError("Resident QSA prefix caching requires Decode-side MemFabric Pull")
            bind_qsa_pull_prefix(kv_cache_manager, coordinator)
            self._qsa_pull_apc = True
        kv_cache_manager.reclaim_blocks = None

    def update_connector_output(self, connector_output):
        if connector_output.finished_recving:
            assert self.connector_scheduler is not None
            coordinator = self.connector_scheduler.coordinator
            first = coordinator.device_managers[0]
            for request_id in connector_output.finished_recving:
                failed = request_id in connector_output.failed_recving
                # A direct Pull completed on device only. Retire the pending
                # Host reservation without publishing unwritten pages. The
                # real transfer status still controls readiness and the ACK.
                coordinator.finish_host_import(request_id, failed=failed or self.direct_qsa_pull, restore=False)
                pull = first.pulls.get(request_id)
                if pull is not None and not failed and request_id in self.connector_scheduler.requests:
                    pull.ready = True
            # Mooncake and the scheduler still need the original receive ACK.
            connector_output = replace(connector_output, finished_recving=None)
        super().update_connector_output(connector_output)

    def build_connector_meta(self, scheduler_output):
        assert self.connector_scheduler is not None
        coordinator = self.connector_scheduler.coordinator
        assert coordinator is not None
        scheduled = scheduler_output.num_scheduled_tokens
        cached = scheduler_output.scheduled_cached_reqs
        computed = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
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
        return QSAConnectorMetadata(
            qsa_imports=_take_qsa_imports(coordinator, scheduled, computed, direct=self.direct_qsa_pull),
            command=None,
            host_cow_copies=(),
            host_block_ids=(),
            row_mirrors={},
            all_context_pages_on_device=all_resident,
            residency_updates=coordinator.take_residency_updates(scheduled),
        )
