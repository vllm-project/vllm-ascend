# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""NPU worker for vLLM's Mooncake encoder-cache connector."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
    _RESERVATION_TTL_SECONDS,
    MooncakeECConfig,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeWorkerMetadata
from vllm.distributed.ec_transfer.ec_connector.mooncake.producer import (
    ProducerPushManager,
    ProducerPushRecord,
    ProducerPushState,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import (
    ConsumerReservationManager,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import make_embedding_key
from vllm.distributed.ec_transfer.ec_connector.mooncake.transfer import (
    ensure_mooncake_available,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.worker import (
    _MAX_CANCELLED_TRANSFER_IDS,
    _RESERVATION_REFRESH_SECONDS,
    ECMooncakeWorker,
)
from vllm.logger import logger
from vllm.utils.math_utils import round_up
from vllm.utils.network_utils import get_ip

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.loading import AscendStoreLoadWorker
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.memory import (
    AscendConsumerMemoryPool,
    AscendContiguousAllocator,
    AscendProducerMemoryPool,
    AscendStagedSources,
    SafeP2PDeliveryError,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import (
    AscendDeferredStoreBackend,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.transfer import (
    AscendMooncakeTransfer,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


_TRANSFER_WORKERS = 4
# Store-borrowed slabs and uncertain transfers retain their EC-side owners
# until process exit, alongside the native Store-side owners.
_PROCESS_LIFETIME_EC_OWNERS: list[tuple[Any, Any]] = []


def _resolve_ascend_config(vllm_config: VllmConfig) -> MooncakeECConfig:
    """Map upstream defaults to Ascend and validate protocol and device."""
    config = MooncakeECConfig.from_vllm_config(vllm_config)
    ec_config = vllm_config.ec_transfer_config
    assert ec_config is not None

    protocol = config.protocol
    if "mooncake_protocol" not in ec_config.ec_connector_extra_config:
        protocol = "ascend"
    elif protocol != "ascend":
        raise ValueError("Ascend ECMooncakeConnector requires mooncake_protocol='ascend'")

    buffer_device = config.buffer_device
    if buffer_device == "cuda":
        buffer_device = "npu"
    device_type, separator, device_index = buffer_device.partition(":")
    is_valid_npu_device = device_type == "npu" and (
        not separator or (device_index.isascii() and device_index.isdigit())
    )
    if not is_valid_npu_device:
        raise ValueError("Ascend ECMooncakeWorker requires ec_buffer_device='npu'")
    return replace(
        config,
        protocol=protocol,
        buffer_device=buffer_device,
    )


class AscendProducerPushManager(ProducerPushManager):
    """Claim GET sources before the normal cache-output dispatch can bind them."""

    def submit_loaded_batch(
        self,
        payloads: dict[str, torch.Tensor],
        executor: ThreadPoolExecutor,
        run_batch: Callable[[list[ProducerPushRecord]], None],
    ) -> Future[None] | None:
        # Use the same lock and records as upstream dispatch/cancellation. A GET
        # task may wait for remote reservations, but never for staging space.
        """Claim waiting pushes once and send loaded slab payloads as a batch."""
        with self._lock:
            records = []
            for mm_hash, payload in payloads.items():
                waiters = self._source_waiters.pop(mm_hash, {})
                claimed = [
                    self._records[transfer_id]
                    for transfer_id in waiters
                    if self._records[transfer_id].state is ProducerPushState.WAITING_INPUTS
                    and self._records[transfer_id].source_tensor is None
                ]
                for record in claimed:
                    record.source_tensor = payload
                records.extend(claimed)
            if not records:
                return None
            accepted: Future[bool] = Future()
            try:
                future = executor.submit(lambda: run_batch(records) if accepted.result() else None)
                for record in records:
                    record.batch_future = future
                    self._batch_ids[record.spec.transfer_id] = None
            except BaseException:
                accepted.set_result(False)
                for record in records:
                    record.source_tensor = None
                    self._source_waiters.setdefault(record.spec.mm_hash, {})[record.spec.transfer_id] = None
                raise
            accepted.set_result(True)
            return future


class AscendECMooncakeWorker(ECMooncakeWorker):
    """Reuse upstream orchestration with Ascend-specific primitives."""

    _shutdown: bool
    _store_loader: AscendStoreLoadWorker | None

    def __init__(self, vllm_config: VllmConfig) -> None:
        """Install Ascend pools, transport, and GET executors around upstream control."""
        config = _resolve_ascend_config(vllm_config)
        ensure_mooncake_available()
        device_index = torch.npu.current_device()
        self._device_index = device_index

        # Upstream constructs only lazy, unprepared device objects. Its ready
        # dispatcher waits on _push_ready; no producer work is published until
        # this constructor returns. Reuse control/lifecycle initialization and
        # replace device objects before services, registration or native I/O.
        super().__init__(vllm_config)
        self._output_store: AscendDeferredStoreBackend | None = None
        self._buffer_device = config.buffer_device
        self._transfer = AscendMooncakeTransfer(get_ip(), device_index)
        self._consumer_memory = AscendConsumerMemoryPool(
            config.pool_size,
            self._transfer,
            allocator=AscendContiguousAllocator(config.pool_size),
        )
        self._reservations = ConsumerReservationManager(
            self._consumer_memory,
            _RESERVATION_TTL_SECONDS,
            _MAX_CANCELLED_TRANSFER_IDS,
        )
        self._producer_memory = AscendProducerMemoryPool(
            config.pool_size,
            self._transfer,
            allocator=AscendContiguousAllocator(config.pool_size),
        )
        self._producer_pushes = AscendProducerPushManager(self._push_ready.set)
        self._get_executor = ThreadPoolExecutor(max_workers=_TRANSFER_WORKERS, thread_name_prefix="ec-mooncake-get-p2p")
        self._use_store_independent_te = False
        self._control_thread = threading.local()

    def _dispatch_pushes(self) -> None:
        """Select the NPU before the dispatcher polls source-ready events."""
        torch.npu.set_device(self._device_index)
        super()._dispatch_pushes()

    def start_save_caches(
        self,
        metadata: Any,
        encoder_cache: dict[str, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        """Use the core per-image submit and completion path with NPU pool I/O."""
        if self.is_producer:
            self._producer_memory.check_healthy()
        super().start_save_caches(metadata, encoder_cache, **kwargs)

    def _send_loaded_payloads(
        self,
        identifiers: dict[str, str],
        payloads: dict[str, torch.Tensor],
    ) -> list[Future[None]]:
        """Send a complete Store GET batch through the existing push manager."""
        loaded = {identifiers[key]: payload for key, payload in payloads.items()}
        future = self._producer_pushes.submit_loaded_batch(
            loaded,
            self._get_executor,
            partial(self._push_batch, loaded_payloads=loaded),
        )
        return [future] if future is not None else []

    def _retain_native_owners(self) -> None:
        """Keep worker resources alive when native completion is uncertain."""
        if not getattr(self, "_native_owners_retained", False):
            _PROCESS_LIFETIME_EC_OWNERS.append(
                (
                    self._transfer,
                    (self._producer_memory, self._consumer_memory),
                )
            )
            self._native_owners_retained = True

    def start_services(self) -> None:
        """Prepare Ascend memory and Store dependencies before starting services."""
        self._retain_native_owners()
        if not self.is_producer or self._store_config is None or self._output_store is not None:
            if self.is_producer:
                self._producer_memory.ensure_prepared(torch.device(self._buffer_device))
            super().start_services()
            return

        output_store = self._initialize_output_store()
        self._output_store = output_store
        self._store_loader = AscendStoreLoadWorker(
            output_store.store_client,
            output_store.namespace,
            lambda identifier: partial(
                self._send_loaded_payloads,
                {make_embedding_key(output_store.namespace, identifier): identifier},
            ),
        )
        try:
            super().start_services()
        except BaseException:
            self._store_loader.shutdown()
            self._store_loader = None
            self._output_store = None
            output_store.shutdown()
            raise

    def _initialize_output_store(self) -> AscendDeferredStoreBackend:
        """Initialize the selected engine topology and bind the fixed slab."""

        from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import (
            create_ascend_mooncake_embedding_store_client,
            ensure_mooncake_store_imported,
            use_store_independent_te,
        )

        producer_memory = cast(AscendProducerMemoryPool, self._producer_memory)
        namespace, max_items, max_bytes, read_bytes, segment = self._store_config
        ensure_mooncake_store_imported()
        use_fabric_mem = os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1"
        use_independent_store = use_store_independent_te()
        self._use_store_independent_te = use_independent_store
        registration_transfer = cast(AscendMooncakeTransfer, self._transfer)

        # Preserve the remote initialization order: prepare the EC slab
        # before a separately owned Store engine is created. Shared Store
        # attaches to the EC engine before that slab is registered.
        if use_independent_store or use_fabric_mem:
            producer_memory.ensure_prepared(torch.device(self._buffer_device))

        store_client = create_ascend_mooncake_embedding_store_client(
            producer_memory,
            registration_transfer,
            read_buffer_bytes=read_bytes,
            preferred_segment=segment,
        )
        try:
            if not use_fabric_mem and not use_independent_store:
                # Shared RoCE attaches Store before registration.
                producer_memory.ensure_prepared(torch.device(self._buffer_device))
            staging = producer_memory.tensor
            if staging is None:
                raise RuntimeError("Producer staging slab is unavailable")
            store_client.bind_staging_buffer(staging)
            return AscendDeferredStoreBackend(
                store_client,
                namespace,
                max_pending_items=max_items,
                max_pending_bytes=max_bytes,
                max_put_pool_bytes=self._max_put_pool_bytes,
            )
        except BaseException:
            store_client.close()
            raise

    def close(self) -> None:
        """Drain GET/P2P dependencies, then reuse core shutdown orchestration."""
        if self._shutdown:
            return
        get_error: BaseException | None = None
        try:
            try:
                if self._store_loader is not None:
                    self._store_loader.shutdown()
            except BaseException as error:
                get_error = error
            self._get_executor.shutdown(wait=True)
            super().close()
        finally:
            self._retain_native_owners()
        if get_error is not None:
            raise get_error

    def _reserve_push_destination(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Set the control-thread NPU device before reserving receive memory."""
        if not getattr(self._control_thread, "device_set", False):
            pool = self._consumer_memory.tensor
            assert pool is not None
            torch.npu.set_device(pool.device)
            self._control_thread.device_set = True
        return super()._reserve_push_destination(payload)

    def _retain_transfer_owners(self, owners: list[Any]) -> None:
        """Keep uncertain native users alive and wake blocked allocators."""
        self._producer_memory.poison()
        _PROCESS_LIFETIME_EC_OWNERS.append((self._transfer, (self._producer_memory, *owners)))
        deferred_store = getattr(self, "_output_store", None)
        if deferred_store is not None:
            deferred_store.store_client._poison(owners)

    def _write_staged_sources(
        self,
        pushes: list[ProducerPushRecord],
        ready: list[tuple[ProducerPushRecord, dict[str, Any]]],
        staged: AscendStagedSources,
    ) -> tuple[int, float]:
        """Publish staged pool views through core PUT and measure only data-plane writes."""
        source_index = {push.spec.transfer_id: index for index, push in enumerate(pushes)}
        shared_index = {push.spec.mm_hash: index for index, push in enumerate(pushes)}
        independent = getattr(self, "_use_store_independent_te", False)
        by_session: dict[
            str,
            list[tuple[torch.Tensor, int]],
        ] = {}
        session_records: dict[str, dict[str, ProducerPushRecord]] = {}
        for push, shard in ready:
            index = source_index.get(push.spec.transfer_id)
            if index is None and not independent:
                index = shared_index.get(push.spec.mm_hash)
            if index is None:
                continue

            session = str(shard["dst_session"])
            destination = int(shard["dst_ptr"])
            by_session.setdefault(session, []).append((staged.tensors[index], destination))
            session_records.setdefault(session, {})[push.spec.transfer_id] = push

        def write(
            session: str,
            items: list[tuple[torch.Tensor, int]],
        ) -> None:
            """Write one session batch directly from registered payload addresses."""
            self._transfer.write(
                session,
                [tensor.data_ptr() for tensor, _ in items],
                [destination for _, destination in items],
                [tensor.nbytes for tensor, _ in items],
            )

        deferred_store = getattr(self, "_output_store", None)
        try:
            if deferred_store is not None and staged.regions:
                indices = [i for i, header in enumerate(staged.headers) if header is not None]

                def retain_put(selected: list[int]) -> Callable[[bool], None]:
                    lease = self._producer_memory.retain(staged, [indices[i] for i in selected])

                    def release(safe: bool) -> None:
                        if safe:
                            self._producer_memory.release(lease)
                        else:
                            self._retain_transfer_owners([lease])

                    return release

                deferred_store.submit_deferred(
                    [pushes[i].spec.mm_hash for i in indices],
                    [staged.tensors[i] for i in indices],
                    retain=retain_put,
                    pool_region_bytes=[staged.regions[i][1] for i in indices],
                )
            sessions = list(by_session.items())

            def track_write(index: int, future: Future[None]) -> None:
                """Attach a session write future to all affected push records."""
                records = list(session_records[sessions[index][0]].values())
                self._producer_pushes.track_shard_futures(records, [future])

            started = time.monotonic() if self._collect_stats and sessions else 0.0
            self._run_fanout([partial(write, *session) for session in sessions], track_write)
            duration = time.monotonic() - started if self._collect_stats and sessions else 0.0
            return sum(t.nbytes for items in by_session.values() for t, _ in items), duration
        except BaseException:
            self._retain_transfer_owners([staged])
            raise

    def _resolve_writable_pushes(
        self,
        pushes: list[ProducerPushRecord],
        started_at: float,
    ) -> tuple[
        list[tuple[ProducerPushRecord, dict[str, Any]]],
        list[ProducerPushRecord],
    ]:
        """Resolve reservations and collect writable destinations and their sources."""
        ready: list[tuple[ProducerPushRecord, dict[str, Any]]] = []
        ordered: dict[str, ProducerPushRecord] = {}
        for push in pushes:
            self._validate_push_source(push)
            reservations = self._producer_pushes.resolve_reservations(push)
            stale = [
                index
                for index, shard in enumerate(reservations)
                if not shard.get("ready", False)
                and not shard.get("cancelled", False)
                and time.monotonic() - float(shard.get("_received_at", started_at)) >= _RESERVATION_REFRESH_SECONDS
            ]
            if stale:
                reservations = self._refresh_remote_reservations(
                    push.spec,
                    reservations,
                    push,
                )
                self._producer_pushes.replace_reservations(push, reservations)
            self._producer_pushes.begin_writing(push)
            source = push.source_tensor
            assert source is not None
            for shard in reservations:
                if shard.get("cached", False) or shard.get("cancelled", False) or not shard.get("write", True):
                    continue
                if int(shard["nbytes"]) != source.nbytes:
                    raise RuntimeError(f"Reserved EC size does not match tensor for mm_hash={push.spec.mm_hash}")
                ready.append((push, shard))
                ordered.setdefault(push.spec.transfer_id, push)
        return ready, list(ordered.values())

    def _push_source_waves(
        self,
        sources: list[ProducerPushRecord],
        ready: list[tuple[ProducerPushRecord, dict[str, Any]]],
    ) -> tuple[int, float]:
        """Bound NPU staging by capacity while core owns all PUT task state."""
        pool = cast(AscendProducerMemoryPool, self._producer_memory)
        store = self._output_store
        if store is None:
            pending = set()
        else:
            with store._pending_lock:
                pending = set(store._deferred)
        independent = getattr(self, "_use_store_independent_te", False)

        def source_id(push: ProducerPushRecord) -> str:
            return push.spec.transfer_id if independent else push.spec.mm_hash

        required = {source_id(push) for push, _ in ready}
        unique = {source_id(push): push for push in sources}
        planned, headers, sizes = [], [], []
        for identity, push in unique.items():
            tensor = cast(torch.Tensor, push.source_tensor)
            allocated = round_up(tensor.nbytes, pool._allocator.alignment)
            if allocated > pool.capacity and identity in required:
                raise RuntimeError("EC payload exceeds the fixed NPU pool")
            header = None
            if push.spec.mm_hash in pending and store is not None:
                pending.remove(push.spec.mm_hash)
                candidate = store.store_client.prepare_put_header(tensor)
                size = round_up(tensor.nbytes + candidate.nbytes, pool._allocator.alignment)
                if size <= pool.capacity:
                    header, allocated = candidate, size
            if identity in required or header is not None:
                planned.append(push)
                headers.append(header)
                sizes.append(allocated)
        start = written = 0
        duration = 0.0
        while start < len(planned):
            end, allocated = start, 0
            while end < len(planned) and allocated + sizes[end] <= pool.capacity:
                allocated += sizes[end]
                end += 1
            wave = planned[start:end]
            identities = {source_id(push) for push in wave}
            wave_ready = [(push, shard) for push, shard in ready if source_id(push) in identities]
            staged = pool.stage_with_headers(
                [cast(torch.Tensor, push.source_tensor) for push in wave],
                headers[start:end],
                wait=bool(wave_ready),
            )
            if staged is None:
                if wave_ready:
                    raise RuntimeError("Could not stage a capacity-bounded EC wave")
            else:
                try:
                    count, elapsed = self._write_staged_sources(wave, wave_ready, staged)
                    written += count
                    duration += elapsed
                finally:
                    pool.release(staged)
            start = end
        return written, duration

    def _push_batch(
        self,
        pushes: list[ProducerPushRecord],
        *,
        loaded_payloads: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Send loaded or staged payloads while preserving Store and P2P ownership."""
        started_at = time.monotonic()
        deferred_store = getattr(self, "_output_store", None)
        failure: Exception | None = None
        reads_settled = True
        written, duration = 0, 0.0
        collect_stats = self._collect_stats
        try:
            ready, ordered_pushes = self._resolve_writable_pushes(
                pushes,
                started_at,
            )

            if loaded_payloads is not None:
                # GET has already populated registered memory. The client owns
                # this lease until both this future and its cache copy settle.
                loaded_sources = AscendStagedSources(
                    [loaded_payloads[push.spec.mm_hash] for push in pushes],
                    [],
                    [None] * len(pushes),
                )
                # From this handoff onward, assume native readers may exist
                # until every write has returned with confirmed completion.
                reads_settled = False
                written, duration = self._write_staged_sources(pushes, ready, loaded_sources)
                reads_settled = True
            else:
                written, duration = self._push_source_waves([*ordered_pushes, *pushes], ready)

            self._producer_pushes.begin_notifying(pushes)
            self._notify_completions(ready)
            if collect_stats and self._collect_stats and written > 0:
                self._stats.record_completed_push_batch(written, duration)
            self._producer_pushes.complete(pushes)
        except Exception as exc:
            failure = exc
            logger.exception(
                "EC Mooncake push batch failed for mm_hashes=%s",
                [push.spec.mm_hash for push in pushes],
            )
            self._producer_pushes.settle_all(pushes)
            self._abandon_pushes(pushes)
        finally:
            if deferred_store is not None:
                deferred_store.submit_deferred([push.spec.mm_hash for push in pushes])
            if failure is not None:
                self._producer_pushes.fail(pushes, failure)
                if loaded_payloads is not None:
                    # Propagate to the GET lease owner's callback. Normal
                    # encoder sends retain their existing async reporting.
                    if reads_settled:
                        raise SafeP2PDeliveryError(str(failure)) from failure
                    raise failure

    def _bind_push_source(self, tensor: torch.Tensor, mm_hash: str) -> None:
        """Bind an NPU source using an NPU readiness event."""
        if tensor.device.type != "npu":
            raise ValueError("Ascend ECMooncake source tensor must be on NPU")
        ready_event = torch.npu.Event()
        ready_event.record(torch.npu.current_stream(tensor.device))
        acquire_release = None
        if self.is_consumer:

            def acquire() -> Callable[[], None] | None:
                lease = self._consumer_memory.acquire_resident_lease(mm_hash, tensor)
                return None if lease is None else partial(self._consumer_memory.release_cached, lease)

            acquire_release = acquire
        bound = self._producer_pushes.bind_source(mm_hash, tensor, ready_event, acquire_release)
        if not bound and self._output_store is not None:
            self._output_store.submit_deferred([mm_hash])

    def build_connector_worker_meta(self) -> ECMooncakeWorkerMetadata | None:
        """Attach asynchronous GET outcomes to upstream worker metadata."""
        if self.is_producer:
            self._producer_memory.check_healthy()
        base = super().build_connector_worker_meta()
        if self.is_producer:
            # Flushing/polling upstream pushes can expose a completed failure.
            self._producer_memory.check_healthy()
        if base is None:
            return None
        return base
