# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""NPU worker for vLLM's Mooncake encoder-cache connector."""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
    _RESERVATION_TTL_SECONDS,
    MooncakeECConfig,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import ECMooncakeConnectorMetadata
from vllm.distributed.ec_transfer.ec_connector.mooncake.producer import (
    ProducerPushManager,
    ProducerPushRecord,
    ProducerPushState,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.reservation import (
    ConsumerReservation,
    ConsumerReservationManager,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.transfer import (
    ensure_mooncake_available,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.worker import (
    _MAX_CANCELLED_TRANSFER_IDS,
    _RESERVATION_REFRESH_SECONDS,
    ECMooncakeWorker,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
    make_embedding_key,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import (
    EmbeddingStoreOperationError,
)
from vllm.logger import logger
from vllm.utils.math_utils import round_up
from vllm.utils.network_utils import get_ip

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import (
    MAX_POOL_FULL_TRANSFERS,
    AscendECMooncakeConnectorMetadata,
    AscendECMooncakeWorkerMetadata,
    AsyncStoreGetExecutor,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.claim_worker import LocalClaimReceiver
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.load_ack import LoadGeneration, send_load_acks
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.memory import (
    AscendConsumerMemoryPool,
    AscendContiguousAllocator,
    AscendProducerMemoryPool,
    AscendStagedSources,
    SafeP2PDeliveryError,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import (
    AscendDeferredStoreBackend,
    PreparedStorePut,
    PreparedStoreSave,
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
            try:
                future = executor.submit(run_batch, records)
            except BaseException:
                for record in records:
                    record.source_tensor = None
                    self._source_waiters.setdefault(record.spec.mm_hash, {})[record.spec.transfer_id] = None
                raise
            for record in records:
                record.batch_future = future
                self._batch_ids[record.spec.transfer_id] = None
            return future


class _AscendConsumerReservationManager(ConsumerReservationManager):
    """Report confirmed pool exhaustion from the control thread."""

    def __init__(self, memory: AscendConsumerMemoryPool) -> None:
        super().__init__(memory, _RESERVATION_TTL_SECONDS, _MAX_CANCELLED_TRANSFER_IDS)
        self._rejected: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._rejected_lock = threading.Lock()

    def reserve(
        self,
        transfer_id: str,
        mm_hash: str,
        nbytes: int,
        shape: tuple[int, ...],
        dtype_name: str,
        dtype: torch.dtype,
    ) -> tuple[ConsumerReservation | None, bool]:
        reservation, should_write = super().reserve(transfer_id, mm_hash, nbytes, shape, dtype_name, dtype)
        key = (transfer_id, mm_hash)
        with self._rejected_lock:
            if reservation is None:
                self._rejected[key] = time.monotonic()
                self._rejected.move_to_end(key)
                if len(self._rejected) > MAX_POOL_FULL_TRANSFERS:
                    self._rejected.popitem(last=False)
            else:
                self._rejected.pop(key, None)
        return reservation, should_write

    def drain_pool_full_transfers(self) -> set[tuple[str, str]]:
        with self._rejected_lock:
            if not self._rejected:
                return set()
            rejected, self._rejected = self._rejected, OrderedDict()
        cutoff = time.monotonic() - _RESERVATION_TTL_SECONDS
        return {key for key, at in rejected.items() if at > cutoff}


class AscendECMooncakeWorker(ECMooncakeWorker):
    """Reuse upstream orchestration with Ascend-specific primitives."""

    _shutdown: bool
    _reservations: _AscendConsumerReservationManager
    _claim_receiver: LocalClaimReceiver | None = None
    _claim_unavailable = False

    def __init__(self, vllm_config: VllmConfig) -> None:
        """Install Ascend pools, transport, and GET executors around upstream control."""
        config = _resolve_ascend_config(vllm_config)
        self._async_store_get = AsyncStoreGetExecutor(
            enabled=config.cross_encoder_cache,
            device=config.buffer_device,
        )
        ensure_mooncake_available()
        device_index = torch.npu.current_device()

        # Upstream constructs only lazy, unprepared device objects. Its ready
        # dispatcher waits on _push_ready; no producer work is published until
        # this constructor returns. Reuse control/lifecycle initialization and
        # replace device objects before services, registration or native I/O.
        super().__init__(vllm_config)
        self._loaded_generations: set[LoadGeneration] = set()
        self._failed_load_generations: set[LoadGeneration] = set()
        self._output_store: AscendDeferredStoreBackend | None = None
        self._buffer_device = config.buffer_device
        self._transfer = AscendMooncakeTransfer(get_ip(), device_index)
        self._consumer_memory = AscendConsumerMemoryPool(
            config.pool_size,
            self._transfer,
            allocator=AscendContiguousAllocator(config.pool_size),
        )
        self._reservations = _AscendConsumerReservationManager(self._consumer_memory)
        self._producer_memory = AscendProducerMemoryPool(
            config.pool_size,
            self._transfer,
            allocator=AscendContiguousAllocator(config.pool_size),
        )
        self._producer_pushes = AscendProducerPushManager(self._push_ready.set)
        # Direct GET sends must not queue behind producers waiting for the slab.
        self._get_executor = ThreadPoolExecutor(
            max_workers=_TRANSFER_WORKERS,
            thread_name_prefix="ec-mooncake-get",
        )
        self._use_store_independent_te = False
        self._control_thread = threading.local()

    def start_load_caches(
        self,
        metadata: ECMooncakeConnectorMetadata,
        encoder_cache: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> None:
        if not isinstance(metadata, AscendECMooncakeConnectorMetadata):
            super().start_load_caches(metadata, encoder_cache, **kwargs)
            return
        if metadata.claim_address and self._claim_receiver is None and not self._claim_unavailable:
            self._resolve_consumer_rank()
            if self._is_receiving_rank:
                try:
                    self._claim_receiver = LocalClaimReceiver(metadata.claim_address, self._tp_rank, self._reservations)
                except (OSError, RuntimeError) as exc:
                    self._claim_unavailable = True
                    logger.warning("Mooncake local claim receiver unavailable, using ordered loads: %s", exc)
        if not metadata.load_generations and not metadata.claim_discards:
            super().start_load_caches(metadata, encoder_cache, **kwargs)
            return
        new_remote_loads = {
            spec.transfer_id for spec in metadata.loads if not spec.local and spec.mm_hash not in encoder_cache
        }
        if self._claim_receiver is not None:
            metadata = self._claim_receiver.install(metadata, encoder_cache, self._completed_loads)
        super().start_load_caches(metadata, encoder_cache, **kwargs)
        if not self._is_receiving_rank:
            return
        early = []
        for generation in metadata.load_generations.values():
            mm_hash = generation.mm_hash
            if mm_hash in self._failed_loads:
                self._failed_loads.remove(mm_hash)
                self._failed_load_generations.add(generation)
            elif mm_hash in self._completed_loads:
                self._completed_loads.remove(mm_hash)
                self._loaded_generations.add(generation)
                pinned = self._consumer_memory.record_load_generation(generation, encoder_cache[mm_hash])
                if pinned and generation.transfer_id in new_remote_loads:
                    early.append(generation)
        if early and metadata.load_ack_address is not None:
            send_load_acks(metadata.load_ack_address, self._tp_rank, early)

    def start_save_caches(
        self,
        metadata: Any,
        encoder_cache: dict[str, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        """Route cache preparation through asynchronous GETs or the upstream path."""
        if self.is_producer:
            self._producer_memory.check_healthy()
        store = self._output_store
        if store is None:
            super().start_save_caches(metadata, encoder_cache, **kwargs)
            return
        if self._async_store_get.enabled and isinstance(encoder_cache, dict):
            self._start_save_caches_with_async_store_get(
                store,
                metadata,
                encoder_cache,
                **kwargs,
            )
            return
        # Upstream reserves destinations before resolve_inputs starts GET.
        callback = self._get_payload_callback(store.namespace, metadata.store_candidates)
        with store.store_client.get_payload_callback(callback):
            super().start_save_caches(metadata, encoder_cache, **kwargs)

    def _get_payload_callback(
        self,
        namespace: str,
        identifiers: Iterable[str],
    ) -> Callable[[dict[str, torch.Tensor]], list[Future[None]]]:
        """Capture the key mapping for synchronous or queued GET execution."""
        keys = {make_embedding_key(namespace, identifier): identifier for identifier in identifiers}
        return partial(self._send_loaded_payloads, keys)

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

    def _bind_deferred_store_hits(
        self,
        metadata: AscendECMooncakeConnectorMetadata,
        encoder_cache: dict[str, torch.Tensor],
        consumed: set[str],
    ) -> None:
        """Reconnect Store hits to PushSpecs emitted in an earlier step."""
        current_push_hashes = {spec.mm_hash for spec in metadata.pushes}
        for identifier in consumed - current_push_hashes:
            tensor = encoder_cache.get(identifier)
            if tensor is not None:
                self._bind_push_source(tensor, identifier)

    def _start_save_caches_with_async_store_get(
        self,
        store: AscendDeferredStoreBackend,
        metadata: AscendECMooncakeConnectorMetadata,
        encoder_cache: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> None:
        """Consume completed async GETs and synchronously resolve bypasses."""
        consumed = self._async_store_get.consume(metadata, encoder_cache)

        # Suppress this invocation's Store lookup without changing the backend
        # reference used by concurrent P2P/PUT tasks. Empty candidates return
        # before Store I/O, preserving early reservations and cache binding.
        step_metadata = replace(metadata)
        step_metadata.store_candidates = {}
        super().start_save_caches(step_metadata, encoder_cache, **kwargs)

        # Reservations still start early and overlap Store I/O. Reconnect hits
        # whose one-shot PushSpecs were emitted in an earlier scheduler step.
        self._bind_deferred_store_hits(metadata, encoder_cache, consumed)

        unresolved = {
            identifier: spec
            for identifier, spec in metadata.store_candidates.items()
            if identifier not in consumed and identifier not in encoder_cache
        }
        loaded: set[str] = set()
        if unresolved:
            callback = self._get_payload_callback(store.namespace, unresolved)
            # The callback scope takes the GET I/O lock. Empty fallback work
            # must not make the model thread wait for a background Store GET.
            with store.store_client.get_payload_callback(callback):
                loaded = store.resolve_inputs(
                    unresolved,
                    encoder_cache,
                    self._buffer_device,
                )
        for identifier in loaded:
            self._bind_push_source(encoder_cache[identifier], identifier)
        store.set_step_candidates(set(metadata.store_candidates))
        self._async_store_get.dispatch(
            store,
            metadata.store_get_requests,
            on_payloads=self._get_payload_callback(store.namespace, metadata.store_get_requests),
        )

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
        try:
            super().start_services()
        except BaseException:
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
        namespace, max_items, max_bytes, read_bytes = self._store_config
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
            )
        except BaseException:
            store_client.close()
            raise

    def close(self) -> None:
        """Drain GET, P2P, and Store work before closing their dependencies."""
        if self._shutdown:
            return
        self._shutdown = True
        if self._claim_receiver is not None:
            self._claim_receiver.close()
            self._claim_receiver = None
        dispatcher = getattr(self, "_dispatcher", None)
        if dispatcher is not None:
            self._dispatch_stop.set()
            self._push_ready.set()
            dispatcher.join()
        if self._control_server is not None:
            self._reservations.begin_shutdown()
        self._flush_pending_pushes()
        for record in self._producer_pushes.cancel_requests(None):
            self._producer_pushes.submit_cancel(
                record,
                self._io_executor,
                self._cancel_orphaned_reservation,
            )
        # Async GETs may still submit direct P2P readers. Keep their send,
        # reservation and fanout dependencies alive until every GET settles.
        async_store_get = getattr(self, "_async_store_get", None)
        async_error: BaseException | None = None
        if async_store_get is not None:
            try:
                async_store_get.close()
            except BaseException as error:
                # Still join possible native readers before propagating fatal.
                async_error = error
        self._control_executor.shutdown(wait=True)
        get_executor = getattr(self, "_get_executor", None)
        if get_executor is not None:
            get_executor.shutdown(wait=True)
        self._producer_pushes.submit_batches(
            self._io_executor,
            self._push_batch,
            wait=True,
        )
        self._io_executor.shutdown(wait=True)
        if self._shard_pool is not None:
            self._shard_pool.shutdown(wait=True)
        self._control_client.close()
        if self._output_store is not None:
            # No producer task can choose or submit a Store path after this
            # point. Drain Store before releasing its arena or shared engine.
            self._output_store.shutdown()
            self._output_store = None
        drained = True
        if self._control_server is not None:
            drained = self._reservations.wait_for_writers(self._shutdown_drain_timeout_s)
            self._control_server.close()
        if not drained:
            logger.error("Timed out waiting for Mooncake EC writers; keeping the consumer receive pool registered")
        self._retain_native_owners()
        if async_error is not None:
            raise async_error

    def _reserve_push_destination(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Set the control-thread NPU device before reserving receive memory."""
        if not getattr(self._control_thread, "device_set", False):
            pool = self._consumer_memory.tensor
            assert pool is not None
            torch.npu.set_device(pool.device)
            self._control_thread.device_set = True
        if self._claim_receiver is None:
            return super()._reserve_push_destination(payload)
        # A claim can clear reservation.allocation while control constructs
        # a response from the mutable record returned by reserve or status.
        with self._consumer_memory.lock:
            return super()._reserve_push_destination(payload)

    def _push_status(self, transfer_id: str) -> dict[str, Any] | None:
        if self._claim_receiver is None:
            return super()._push_status(transfer_id)
        with self._consumer_memory.lock:
            return super()._push_status(transfer_id)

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
        store_puts: list[PreparedStorePut],
        store_futures: list[Future[None]],
    ) -> bool:
        """Submit Store work and wait only for EC writes, retaining PUT futures."""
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
        assert deferred_store is not None or not store_puts
        try:
            if store_puts:
                assert deferred_store is not None
                try:
                    store_futures.append(deferred_store.submit_prepared_batch(store_puts))
                except EmbeddingStoreOperationError as error:
                    for put in store_puts:
                        deferred_store.abort_prepared(put.ticket)
                    logger.warning("Store publication skipped before submission: %s", error)
            sessions = list(by_session.items())

            def track_write(index: int, future: Future[None]) -> None:
                """Attach a session write future to all affected push records."""
                records = list(session_records[sessions[index][0]].values())
                self._producer_pushes.track_shard_futures(records, [future])

            self._run_fanout([partial(write, *session) for session in sessions], track_write)
        except BaseException:
            if deferred_store is not None and store_puts:
                owners = [owner for put in store_puts for owner in (*put.owners, put.ticket.tensor)]
                deferred_store.store_client._poison(owners)
            return False
        return True

    def _release_after_store(self, staged: AscendStagedSources, store_futures: list[Future[None]]) -> None:
        """EC writes are settled; only PUT readers still own the slab."""
        futures = tuple(store_futures)
        store_futures.clear()
        self._producer_memory.release_after(
            staged,
            futures,
            retain=partial(self._retain_transfer_owners, [staged]),
            safe_errors=(EmbeddingStoreOperationError, OSError),
        )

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

    def _prepare_store_puts(
        self,
        stage_pushes: list[ProducerPushRecord],
        staged: AscendStagedSources,
        store_saves: dict[str, PreparedStoreSave],
    ) -> list[PreparedStorePut]:
        """Pair each prepared Store save with its staged header and payload."""
        staged_by_hash: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
        for push, tensor, header in zip(stage_pushes, staged.tensors, staged.headers, strict=True):
            staged_by_hash.setdefault(push.spec.mm_hash, (tensor, header))
        store_puts = []
        for identifier, ticket in store_saves.items():
            payload, header = staged_by_hash[identifier]
            assert header is not None
            store_puts.append(
                PreparedStorePut(
                    ticket=ticket,
                    addresses=[header.data_ptr(), payload.data_ptr()],
                    sizes=[header.nbytes, payload.nbytes],
                    owners=[staged],
                )
            )
        return store_puts

    def _push_staged_sources(
        self,
        pushes: list[ProducerPushRecord],
        ready: list[tuple[ProducerPushRecord, dict[str, Any]]],
        staged: AscendStagedSources,
        store_saves: dict[str, PreparedStoreSave],
    ) -> None:
        """Notify EC independently; retain staged bytes through Store completion."""
        store_futures: list[Future[None]] = []
        submitted = False
        reusable = False
        try:
            store_puts = self._prepare_store_puts(pushes, staged, store_saves)
            submitted = True
            if not self._write_staged_sources(pushes, ready, staged, store_puts, store_futures):
                raise RuntimeError("EC/Store staging completion is unconfirmed")
            self._release_after_store(staged, store_futures)
            reusable = True
        finally:
            if not submitted:
                self._producer_memory.release(staged)
            elif not reusable:
                self._retain_transfer_owners([staged])

    def _push_source_waves(
        self,
        sources: list[ProducerPushRecord],
        ready: list[tuple[ProducerPushRecord, dict[str, Any]]],
        store_saves: dict[str, PreparedStoreSave],
    ) -> None:
        """Plan aligned whole-object waves, then retire each lease independently."""
        pool = cast(AscendProducerMemoryPool, self._producer_memory)
        independent = getattr(self, "_use_store_independent_te", False)

        def source_id(push: ProducerPushRecord) -> str:
            """Share immutable payloads by hash only in the shared layout."""
            return push.spec.transfer_id if independent else push.spec.mm_hash

        required = {source_id(push) for push, _ in ready}
        unique: dict[str, ProducerPushRecord] = {}
        for push in sources:
            unique.setdefault(source_id(push), push)
        remaining_saves = dict(store_saves)
        planned: list[ProducerPushRecord] = []
        headers: list[torch.Tensor | None] = []
        sizes: list[int] = []
        # Validate every required object before any wave is submitted. Each
        # publication gets one header even if independent transfers repeat it.
        for identifier, push in unique.items():
            tensor = cast(torch.Tensor, push.source_tensor)
            allocated = round_up(tensor.nbytes, pool._allocator.alignment)
            ticket = remaining_saves.pop(push.spec.mm_hash, None)
            if allocated > pool.capacity and identifier in required:
                raise RuntimeError(f"EC payload for mm_hash={push.spec.mm_hash} exceeds the fixed staging pool")
            header = None
            if ticket is not None:
                store = cast(AscendDeferredStoreBackend, self._output_store)
                if allocated <= pool.capacity:
                    header = store.store_client.prepare_put_header(tensor)
                    allocated = round_up(tensor.nbytes + header.nbytes, pool._allocator.alignment)
                if allocated > pool.capacity:
                    # This ticket has never been submitted. Optional Store
                    # bytes must not prevent an otherwise valid P2P delivery.
                    store.abort_prepared(ticket)
                    header = None
                    allocated = round_up(tensor.nbytes, pool._allocator.alignment)
            if identifier not in required and header is None:
                continue
            planned.append(push)
            headers.append(header)
            sizes.append(allocated)

        start = 0
        while start < len(planned):
            end, allocated = start, 0
            while end < len(planned) and allocated + sizes[end] <= pool.capacity:
                allocated += sizes[end]
                end += 1
            wave = planned[start:end]
            wave_headers = headers[start:end]
            wave_ids = {source_id(push) for push in wave}
            wave_ready = [(push, shard) for push, shard in ready if source_id(push) in wave_ids]
            wave_saves = {
                push.spec.mm_hash: store_saves[push.spec.mm_hash]
                for push, header in zip(wave, wave_headers, strict=True)
                if header is not None
            }
            tensors = [cast(torch.Tensor, push.source_tensor) for push in wave]
            # Store-only work is optional: do not delay completed P2P delivery
            # waiting for an earlier publication to return its lease.
            staged = (
                pool.stage_with_headers(tensors, wave_headers, wait=bool(wave_ready))
                if wave_saves
                else pool.stage_wait(tensors)
            )
            if staged is None:
                if not wave_ready:
                    start = end
                    continue
                raise RuntimeError("Could not stage a capacity-bounded EC wave")
            # P2P completes here; a PUT may retain only this wave's lease.
            # Reclaiming it never waits for a later wave or the batch Future.
            self._push_staged_sources(wave, wave_ready, staged, wave_saves)
            start = end

    def _push_store_batch(
        self,
        pushes: list[ProducerPushRecord],
        ready: list[tuple[ProducerPushRecord, dict[str, Any]]],
        ordered_pushes: list[ProducerPushRecord],
    ) -> None:
        """Publish best-effort while delivering capacity-bounded P2P waves."""
        deferred_store = cast(AscendDeferredStoreBackend, self._output_store)
        prepared: dict[str, PreparedStoreSave] = {}
        try:
            prepared.update(deferred_store.prepare_saves(list(dict.fromkeys(push.spec.mm_hash for push in pushes))))
            # The wave planner deduplicates by the active topology's identity.
            sources = [*ordered_pushes, *(push for push in pushes if push.spec.mm_hash in prepared)]
            self._push_source_waves(sources, ready, prepared)
        finally:
            for ticket in prepared.values():
                deferred_store.abort_prepared(ticket)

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
                if not self._write_staged_sources(pushes, ready, loaded_sources, [], []):
                    raise RuntimeError("GET P2P completion is unconfirmed")
                reads_settled = True
            elif deferred_store is not None:
                self._push_store_batch(pushes, ready, ordered_pushes)
            elif ready:
                self._push_source_waves(ordered_pushes, ready, {})

            self._producer_pushes.begin_notifying(pushes)
            self._notify_completions(ready)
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
        self._producer_pushes.bind_source(mm_hash, tensor, ready_event)

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        **kwargs: Any,
    ) -> None:
        """Bind a computed output for P2P and admit it for Store publication."""
        if self._output_store is None:
            super().save_caches(encoder_cache, mm_hash, **kwargs)
            return
        if not self.is_producer:
            return
        tensor = encoder_cache[mm_hash]
        self._bind_push_source(tensor, mm_hash)
        self._output_store.save_output(mm_hash, tensor)

    def build_connector_worker_meta(self) -> AscendECMooncakeWorkerMetadata | None:
        """Attach GET outcomes and receiver rejections to upstream metadata."""
        if self.is_producer:
            self._producer_memory.check_healthy()
        base = super().build_connector_worker_meta()
        if self.is_producer:
            # Flushing/polling upstream pushes can expose a completed failure.
            self._producer_memory.check_healthy()
        if base is None:
            return None
        metadata = self._async_store_get.extend_worker_metadata(base)
        if self.is_consumer:
            metadata.pool_full_transfers = self._reservations.drain_pool_full_transfers()
            metadata.loaded_generations, self._loaded_generations = self._loaded_generations, set()
            metadata.failed_load_generations, self._failed_load_generations = self._failed_load_generations, set()
            metadata.reclaimed_generations = self._consumer_memory.drain_reclaimed_generations()
        return metadata
