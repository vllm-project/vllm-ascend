# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selected Main-KV readers share a step's GVA leases with native layerwise transfers."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import repeat
from queue import Empty
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    record_attention_load_kv,
    reset_attention_load_gate,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import _TRANSFER_SHUTDOWN_POLL_S
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LAYERWISE_READ_LEASE_TTL_MS,
    MEMCACHE_SSD_HIT_GVA,
    LayerBatchReqMeta,
    LayerLoadTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
    MEMCACHE_UNMATCHED_KEY,
    MEMCACHE_UNMATCHED_STATE,
    GvaDataPlane,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata, ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import ChunkedTokenDatabase

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import _LoadPlan
    from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.runtime import SelectedKVRuntime

_THREAD_JOIN_TIMEOUT_S = 5.0
_LAYER_LOAD_LOG_POLLS = max(1, round(10 / _TRANSFER_SHUTDOWN_POLL_S))

# One byte per registered column. Identical patterns share a selector even
# when different layers have different base addresses or GVA offsets.
ColumnMasks = Mapping[int, bytes]
_Selector = tuple[np.ndarray | None, np.ndarray]


@dataclass
class SelectedBlockData(SharedBlockData):
    """A single step-local omission, separate from the native block metadata."""

    block_mask: np.ndarray = field(kw_only=True)
    column_masks: ColumnMasks = field(kw_only=True)
    _selectors: dict[tuple[int, bytes], _Selector] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def with_omission(cls, source: SharedBlockData, drop: np.ndarray, masks: ColumnMasks) -> SelectedBlockData:
        if isinstance(source, cls):
            raise ValueError("Shared block data already has a selected KV omission")
        if drop.ndim != 1 or drop.shape != source.block_ids_arr.shape:
            raise ValueError("Selected KV block mask shape mismatch")
        # Snapshot the rows once. A bytes-backed view cannot be made writable.
        rows = np.frombuffer(np.asarray(drop, dtype=np.bool_).tobytes(), dtype=np.bool_)
        return cls(
            block_ids_arr=source.block_ids_arr,
            block_gvas_arr=source.block_gvas_arr,
            req_ids=source.req_ids,
            is_last_chunks=source.is_last_chunks,
            block_keys=source.block_keys,
            save_keys=source.save_keys,
            load_keys=source.load_keys,
            block_mask=rows,
            column_masks=masks if isinstance(masks, MappingProxyType) else MappingProxyType(dict(masks)),
        )

    def transfer_columns(self, layer_id: int, width: int) -> _Selector | None:
        pattern = self.column_masks.get(layer_id)
        if pattern is None or not self.block_mask.size:
            return None
        key = (width, pattern)
        if key not in self._selectors:
            if len(pattern) != width:
                raise ValueError("Selected KV column mask shape mismatch")
            columns = np.frombuffer(pattern, dtype=np.bool_)
            if self.block_mask.all():
                selector: _Selector = None, np.flatnonzero(~columns)
            else:
                # Keep row-major order and the original column indices.
                selector = np.nonzero(~(self.block_mask[:, None] & columns))
            for indices in selector:
                if indices is not None:
                    indices.setflags(write=False)
            self._selectors[key] = selector
        return self._selectors[key]


class SelectedLayerBatchBuilder(LayerBatchBuilder):
    """Retain absolute object offsets when rows or columns are omitted from a GVA load."""

    def __init__(
        self,
        token_database: ChunkedTokenDatabase,
        page_size_bytes: int,
        num_layers: int,
        group_id: int = 0,
        layer_byte_offset: int = 0,
    ) -> None:
        super().__init__(token_database, page_size_bytes, num_layers, group_id, layer_byte_offset)
        bounds = self._layer_cache_entry_offsets_np
        bases, lengths, strides = self._kv_caches_base_addr_np, self._block_len_np, self._block_stride_np
        offsets = layer_byte_offset + lengths.cumsum() - lengths
        self._layers = [(bases[i:j], lengths[i:j], strides[i:j], offsets[i:j]) for i, j in zip(bounds, bounds[1:])]

    def num_layer_columns(self, layer_idx_in_group: int) -> int:
        return self._layers[layer_idx_in_group][0].size

    def get_layer_column_geometry(self, layer_idx_in_group: int) -> tuple[np.ndarray, ...]:
        """Return base addresses, lengths, strides and absolute offsets within the GVA."""
        return self._layers[layer_idx_in_group]

    def build_addrs(self, shared: SharedBlockData, layer_id: int) -> LayerBatchReqMeta:
        blocks, base_gvas = shared.block_ids_arr, shared.block_gvas_arr
        if base_gvas is None:
            raise TypeError("Selected KV requires shared GVA metadata")
        bases, lengths, strides, offsets = self._layers[layer_id]
        logger.debug(
            "[KVPOOL] build_transfer layer=%d page_size=%d lengths=%s offsets=%s base_gvas=%s",
            layer_id,
            self.page_size_bytes,
            lengths,
            offsets,
            base_gvas,
        )
        # NumPy promotes uint64 + int64 to float64, losing low GVA bits.
        if base_gvas.dtype == np.uint64:
            offsets = offsets.view(np.uint64)
        selection = shared.transfer_columns(layer_id, bases.size) if isinstance(shared, SelectedBlockData) else None
        rows = None
        if selection is not None:
            rows, cols = selection
            bases, lengths, strides, offsets = bases[cols], lengths[cols], strides[cols], offsets[cols]
        if rows is None:
            addresses = bases + blocks[:, None] * strides
            addrs = addresses.ravel()
            sizes = np.broadcast_to(lengths, addresses.shape).ravel()
            gvas = (base_gvas[:, None] + offsets).ravel()
        else:
            addrs, sizes, gvas = bases + blocks[rows] * strides, lengths, base_gvas[rows] + offsets
        return LayerBatchReqMeta(shared.req_ids, layer_id, shared.is_last_chunks, addrs, sizes, gvas, shared.load_keys)


class SelectedLayerRecvingThread(KVCacheStoreLayerRecvingThread):
    """Drain a cancelled step without permanently stopping the receive queue."""

    check_step: Callable[[LayerLoadTask], None]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._step_cancelled = threading.Event()
        self._first_failed_get_layer: int | None = None

    def _cancelled(self) -> bool:
        return self._stopping.is_set() or self._step_cancelled.is_set()

    def is_fatal_or_cancelled(self) -> bool:
        return self._fatal_error is not None or self._cancelled()

    def has_load_error_or_abort(self) -> bool:
        """A failed, disabled or cancelled receive can signal completion without loading the slot."""
        return self._fatal_error is not None or self.load_disabled.is_set() or self._cancelled()

    def reset_step_state(self) -> None:
        self._step_cancelled.clear()
        self._first_failed_get_layer = None

    def _record_failed_get_layer(self, layer_id: int) -> None:
        if self._first_failed_get_layer is None or layer_id < self._first_failed_get_layer:
            self._first_failed_get_layer = layer_id

    def layer_load_failed(self, layer_id: int) -> bool:
        first = self._first_failed_get_layer
        return first is not None and layer_id >= first

    def _wait_for_event(
        self,
        event: Any,
        failure_checker: Callable[[], None] | None = None,
    ) -> bool:
        while not self._cancelled():
            if event.wait(timeout=_TRANSFER_SHUTDOWN_POLL_S):
                return not self._cancelled()
            if failure_checker is not None:
                failure_checker()
        return False

    def _copy_gva_layers(self, data: LayerLoadTask) -> bool:
        # The native handler reports False as a failed load. Cancellation
        # only needs its completion event and queue accounting in finally.
        layer_id = data.layer_id
        if self._cancelled():
            return True
        if not self._wait_for_reuse_saves(data):
            if self._cancelled():
                return True
            self._record_failed_get_layer(layer_id)
            return False
        if self.load_disabled.is_set():
            if self._cancelled():
                return True
            self._record_failed_get_layer(layer_id)
            return False

        all_gvas, all_addrs, all_sizes = [], [], []
        assert self.group_builders is not None
        for task in data.transfer_tasks:
            # The worker builds shared rows for every non-empty range list
            # before submission, even when all of its GVAs are filtered out.
            shared = task.shared_block_data
            builder = self.group_builders[task.group_id]
            if shared is None or not isinstance(builder, SelectedLayerBatchBuilder):
                raise RuntimeError(f"Missing Selected KV builder or shared load data for layer {layer_id}")
            meta = builder.build_addrs(shared, task.layer_idx_in_group)
            if meta.gvas_array.size:
                all_gvas.append(meta.gvas_array)
                all_addrs.append(meta.addr_array)
                all_sizes.append(meta.size_array)

        if all_gvas:
            if data.load_gate is not None and not self._wait_for_event(data.load_gate):
                if self._cancelled():
                    return True
                self._record_failed_get_layer(layer_id)
                return False
            gvas = np.concatenate(all_gvas) if len(all_gvas) > 1 else all_gvas[0]
            addrs = np.concatenate(all_addrs) if len(all_addrs) > 1 else all_addrs[0]
            sizes = np.concatenate(all_sizes) if len(all_sizes) > 1 else all_sizes[0]
            if self._cancelled():
                return True
            # Native SDMA relies on the SDK result even after the local deadline.
            self.check_step(data)
            res = self._batch_copy(gvas, addrs, sizes, 1, uses_scheduler_lease=data.uses_scheduler_lease)
            if layer_id <= 2 or res != 0:
                logger.debug(
                    "load_thread: layer=%d groups=%d blocks=%d res=%d", layer_id, len(all_gvas), len(gvas), res
                )
            if res != 0:
                # An abort may have arrived while SDMA was in flight.
                if self._cancelled():
                    return True
                self._record_failed_get_layer(layer_id)
                return False

        if self._cancelled():
            return True
        assert not self.layer_load_finished_events[layer_id].is_set(), f"thread: {layer_id} load failed "
        return True


def stop_layerwise_transfer_threads(worker: Any, timeout: float | None, err_msg: str) -> list[Any]:
    """Stop send/recv threads with a bounded monotonic deadline before device sync."""
    threads = [t for n in ("kv_send_thread", "kv_recv_thread") if (t := getattr(worker, n, None)) is not None]
    # KVTransferThread.stop() is irreversible. add_request() would silently
    # drop later work, leaving its consumer waiting for a completion forever.
    if threads:
        worker._transfers_stopped = True
    for t in threads:
        t.stop()
    deadline = None if timeout is None else time.monotonic() + timeout
    for t in threads:
        if t.is_alive():
            if deadline is None:
                t.join()
            else:
                t.join(timeout=max(0.0, deadline - time.monotonic()))
    if deadline is not None and any(t.is_alive() for t in threads):
        raise RuntimeError(err_msg)
    return threads


_ReadLeases = dict[str, list[float]]


class SelectedGvaDataPlane(GvaDataPlane):
    """Capture the size from the same key-info response that supplied each leased GVA."""

    _worker: SelectedKVPoolWorker

    def _lease_step_load_gvas(self, plans: list[_LoadPlan]) -> Iterator[list[list[int]] | None]:
        worker = self._worker
        results = super()._lease_step_load_gvas(plans)
        if not plans or worker.selected_kv_runtime is None:
            yield from results
            return

        # A later private lookup can lower the known size of an earlier GVA.
        # Finish all lookups before the native caller publishes any addresses.
        if len(plans) > 1:
            results = list(results)
        recv = worker.kv_recv_thread
        assert recv is not None and recv.group_builders is not None
        sizes = worker._step_leased_gva_meta
        for addresses in results:
            if addresses is not None:
                # With DCP=1 the registered group page covers all columns, including
                # Indexer. Private partial pages use the same allocation and offsets.
                for group_id, gvas in enumerate(addresses):
                    if not gvas:
                        continue
                    required = recv.group_builders[group_id].page_size_bytes
                    # Check only sizes returned with the worker's leased addresses.
                    smallest = min(map(sizes.get, gvas, repeat(required)))
                    if smallest < required:
                        logger.error("Memcache group %d requires %d bytes, got %d", group_id, required, smallest)
                        # The native caller fails just this plan before publishing
                        # its addresses. Its leases still retire with the step.
                        addresses = None
                        break
            yield addresses

    def _lease_load_gvas(self, keys: list[str], *, missing_keys: set[str] | None = None) -> list[int] | None:
        if not keys:
            return []
        worker = self._worker
        if worker._step_lease_deadline is None:
            # Start before the first lease RPC, including SSD retries and private lookups.
            worker._step_lease_deadline = time.monotonic() + LAYERWISE_READ_LEASE_TTL_MS / 1000
        if worker.selected_kv_runtime is None:
            return super()._lease_load_gvas(keys, missing_keys=missing_keys)
        leased_meta = worker._step_leased_gva_meta
        store = worker.m_store
        step_load_keys = worker._step_load_keys

        gvas = [0] * len(keys)
        not_ready: set[str] = set()
        pending: list[int] = []
        for retry in (False, True):
            # The first query also rewarms SSD hits. Only re-query positions
            # leased on retry: duplicate keys can have different lease results.
            lease_keys = [keys[i] for i in pending] if retry else [key for key in keys if key not in step_load_keys]
            query_keys = [] if retry else keys
            acquired: list[int] = []
            if lease_keys:
                results = store.batch_add_lease(lease_keys, LAYERWISE_READ_LEASE_TTL_MS)
                if results is None or len(results) != len(lease_keys):
                    return gvas if retry else None
                for pos, (key, status) in enumerate(zip(lease_keys, results, strict=True)):
                    if status == 0:
                        step_load_keys.add(key)
                        if retry:
                            query_keys.append(key)
                            acquired.append(pending[pos])
                    elif retry:
                        logger.warning("load_gvas: key=%s lease failed after query result=%d", key, status)
                    elif status in (MEMCACHE_UNMATCHED_STATE, MEMCACHE_UNMATCHED_KEY):
                        not_ready.add(key)
                    else:
                        logger.warning("load_gvas: key=%s lease failed result=%d", key, status)

            if not query_keys:
                break
            infos = store.batch_get_key_info(query_keys)
            if infos is None or len(infos) != len(query_keys):
                if retry:
                    break
                logger.error("Memcache key-info response length mismatch")
                if missing_keys is not None:
                    missing_keys.update(keys)
                return None

            indices = acquired if retry else range(len(keys))
            for index, key, info in zip(indices, query_keys, infos, strict=True):
                size = info.size() if info is not None else 0
                if info is None or size <= 0:
                    if not retry and size == 0 and missing_keys is not None:
                        missing_keys.add(key)
                    continue
                gva = next((addr for addr in info.gva_list() if 0 < addr < MEMCACHE_SSD_HIT_GVA), 0)
                if retry or key in step_load_keys:
                    gva = int(gva)
                    gvas[index] = gva
                    if gva > 0:
                        # Keys sharing one address must respect its shortest reported extent.
                        size = int(size)
                        if size < leased_meta.setdefault(gva, size):
                            leased_meta[gva] = size
                elif gva and key in not_ready:
                    pending.append(index)
            if not pending:
                break
        return gvas


class SelectedKVPoolWorker(LayerwiseKVPoolWorker):
    """Keep transfer tables and read leases alive until all device readers have retired."""

    _recv_thread_cls = SelectedLayerRecvingThread
    _layer_batch_builder_cls = SelectedLayerBatchBuilder
    kv_recv_thread: SelectedLayerRecvingThread | None
    kv_send_thread: KVCacheStoreLayerSendingThread | None
    _transfers_stopped = False
    _loads_retired = False
    _direct_reads_unsynced: bool = False
    selected_kv_runtime: SelectedKVRuntime | None = None
    _step_lease_deadline: float | None = None
    _pending_leases: tuple[torch.npu.Event, _ReadLeases] | None = None

    def _init_kv_transfer_config(self, vllm_config, extra_config, use_layerwise, kv_cache_config) -> None:
        super()._init_kv_transfer_config(vllm_config, extra_config, use_layerwise, kv_cache_config)
        self.async_scheduling = bool(getattr(vllm_config.scheduler_config, "async_scheduling", False))
        if not self.use_layerwise_transfer or not self.can_put:
            raise ValueError("Selected Main-KV requires a producer GVA layerwise data plane")
        self._step_cancelled = threading.Event()
        self._data_plane = SelectedGvaDataPlane(self)
        self._step_leased_gva_meta: dict[int, int] = {}
        self._layerwise_columns: dict[tuple[int, str], tuple[int, tuple[range, ...]]] = {}

    def _infer_cache_group_metadata(self, group_id: int, layer_names: list[str]) -> None:
        super()._infer_cache_group_metadata(group_id, layer_names)
        if group_id == 0:
            # Rebuild only after registration has exclusive access to both queues.
            self._layerwise_columns.clear()
        # Use the native registration order and segment counts, never pointer
        # equality. Several logical layers can alias a rotating physical slot.
        layers: dict[int, list[str]] = {}
        for name in layer_names:
            physical = self._extract_physical_layer_index(name)
            layers.setdefault(self._global_to_local_layer.get(physical, physical), []).append(name)
        offsets = self.group_layer_cache_entry_offsets[group_id]
        segments = self.group_cache_entry_segments[group_id]
        for index, layer in enumerate(sorted(layers)):
            begin, end = offsets[index : index + 2]
            pos = begin
            for name in sorted(layers[layer]):
                columns = []
                for _ in self._as_cache_tuple(self.kv_caches[name]):
                    if pos >= end or segments[pos][0] != 0:
                        raise ValueError(f"Invalid registered component boundary for {name!r}")
                    width = segments[pos][1]
                    columns.append(range(pos - begin, pos - begin + width))
                    pos += width
                self._layerwise_columns[group_id, name] = index, tuple(columns)
            if pos != end:
                raise ValueError(f"Invalid registered column count for group {group_id}, layer {layer}")

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._require_active_transfers()
        self._check_direct_reads()
        # Own the tensor references even if the caller mutates its cache lists.
        views: dict[str, Any] = {name: self._as_cache_tuple(caches) for name, caches in kv_caches.items()}
        signatures = {
            name: tuple((t.data_ptr(), t.shape, t.stride(), t.dtype) for t in tensors)
            for name, tensors in views.items()
        }
        if not self._transfer_threads_started:
            super().register_kv_caches(views)
            self._registered_compute_caches = signatures
            return
        for thread in (self.kv_recv_thread, self.kv_send_thread):
            if thread is not None:
                thread.raise_if_failed()
        if signatures != self._registered_compute_caches:
            raise RuntimeError(
                "selected_kv_config binds KV cache tensors once; rebuild the worker before replacing caches"
            )

    def _quiesce_transfer_threads(self) -> None:
        # Prove queue ownership has ended before retiring leases. Surface fatal
        # or semantic transfer errors only after leases have been retired.
        for thread in (self.kv_recv_thread, self.kv_send_thread):
            if thread is None:
                continue
            pending = thread.request_queue
            with pending.all_tasks_done:
                while pending.unfinished_tasks and thread._fatal_error is None:
                    if not thread.is_alive():
                        raise RuntimeError(f"{thread.name} stopped with pending transfers")
                    pending.all_tasks_done.wait(timeout=_TRANSFER_SHUTDOWN_POLL_S)
            if thread._fatal_error is not None:
                if (started := getattr(thread, "_started", None)) is not None and started.is_set():
                    thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
                if thread.is_alive():
                    raise RuntimeError(f"{thread.name} did not exit after asynchronous failure")
                while True:
                    try:
                        pending.get_nowait()
                    except Empty:
                        break
                    pending.task_done()

    def _start_kv_transfer_threads(self) -> None:
        super()._start_kv_transfer_threads()
        assert self.kv_recv_thread is not None
        self.kv_recv_thread.check_step = self._check_sdma_step
        self.kv_recv_thread._step_cancelled = self._step_cancelled

    def has_preparation_load_errors(self) -> bool:
        with self._invalid_block_ids_lock:
            if self._invalid_block_ids or self._failed_requests:
                return True
        return (
            self._save_disabled.is_set()
            or self._layer_load_aborted.is_set()
            or (self.kv_recv_thread is not None and self.kv_recv_thread.load_disabled.is_set())
        )

    def is_layer_get_failed(self, local_layer: int) -> bool:
        return bool(self.kv_recv_thread is not None and self.kv_recv_thread.layer_load_failed(local_layer))

    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        raise ValueError("Selected KV does not support external slot waiters")

    def _require_active_transfers(self) -> None:
        if self._transfers_stopped or self._direct_reads_unsynced:
            raise RuntimeError("Layerwise KV transfer threads stopped or unsynchronized")

    def is_read_lease_live(self) -> bool:
        deadline = self._step_lease_deadline
        return deadline is not None and time.monotonic() < deadline

    def record_expired_read_lease(self, omitted_ids: np.ndarray, layer: int) -> None:
        # Only the omitted blocks need direct reads. The receiver can still load the other columns.
        self._save_disabled.set()
        self._layer_load_aborted.set()
        self._record_invalid_blocks_ids(omitted_ids.tolist())
        logger.error(
            "Selected KV read lease expired or missing at layer %d. Skipping remaining direct reads for %d blocks.",
            layer,
            omitted_ids.size,
        )

    def _check_sdma_step(self, data: LayerLoadTask) -> None:
        self._check_direct_reads()
        if self._loads_retired or self.layer_load_tasks[data.layer_id] is not data.transfer_tasks:
            raise RuntimeError("Selected KV load belongs to a retired step")

    def _check_direct_reads(self) -> None:
        runtime = self.selected_kv_runtime
        if self._direct_reads_unsynced or (runtime is not None and runtime.is_unsynced):
            raise RuntimeError("Cannot reuse layerwise KV while direct GVA reads are unsynchronized")

    def _fail_direct_reads(self) -> None:
        # Keep the owner attached while the device may still be using its buffers.
        self._direct_reads_unsynced = True
        if self.selected_kv_runtime is not None:
            self.selected_kv_runtime.fail_handoff()

    def attach_selected_kv_runtime(self, runtime: SelectedKVRuntime) -> None:
        self._require_active_transfers()
        if self.selected_kv_runtime is not None:
            raise RuntimeError("Selected KV runtime is already attached")
        if self.kv_recv_thread is not None:
            self.kv_recv_thread.raise_if_failed()
        self.selected_kv_runtime = runtime

    def detach_selected_kv_runtime(self, runtime: SelectedKVRuntime) -> None:
        self._check_direct_reads()
        if self.selected_kv_runtime is runtime:
            self.selected_kv_runtime = None

    def _drain_aborted_step(self) -> None:
        recv, send = self.kv_recv_thread, self.kv_send_thread
        if not any(t is not None and t.is_alive() for t in (recv, send)):
            return
        events = self.layer_load_finished_events or ()
        unblock = recv is not None and (self._step_cancelled.is_set() or recv.request_queue.unfinished_tasks)
        if not (unblock or self._step_load_keys or any(ev.is_set() for ev in events)):
            return
        # The receiver and waiting consumers share this flag until next prepare.
        self._step_cancelled.set()
        self._layer_load_aborted.set()
        if unblock:
            record_attention_load_kv()
        self._quiesce_transfer_threads()
        for ev in events:
            ev.clear()
        self.next_layer_to_submit = 0

    def _take_step_leases(self, old: _ReadLeases | None = None, *, keep_overlaps: bool = False) -> _ReadLeases:
        # Submissions are excluded throughout handoff. Retire only after all
        # queued reads have drained, even if the first load was never issued.
        # Each key maps to a list of live acquisition deadlines (one per batch_add_lease
        # call) so keys shared across consecutive steps stay pinned until the latest
        # in-flight DDR reader finishes, then release one refcount per generation.
        self._loads_retired = True
        keys, self._step_load_keys = self._step_load_keys, set()
        deadline, self._step_lease_deadline = self._step_lease_deadline, None
        self._step_leased_gva_meta.clear()
        if not keys:
            return {}
        dl = float("inf") if deadline is None else deadline
        if not old:
            return {key: [dl] for key in keys}

        current: _ReadLeases = {}
        overlaps = old if keep_overlaps else current
        now = time.monotonic()
        for key in keys:
            prev = old.pop(key, None)
            if prev is None:
                current[key] = [dl]
            else:
                overlaps[key] = [*(d for d in prev if d > now), dl]
        return current

    def _release_leases(self, ready: _ReadLeases, *, strict: bool = False) -> None:
        # One removal per key per RPC, combining all ready steps. Recheck the
        # earliest deadline immediately before sending the key-only removal.
        while ready:
            now = time.monotonic()
            live = {k: ds for k, v in ready.items() if (ds := [d for d in v if d > now])}
            if not live:
                return
            if time.monotonic() >= min(ds[0] for ds in live.values()):
                ready = live
                continue
            keys = list(live)
            try:
                if (rc := self.m_store.batch_remove_lease(keys)) != 0:
                    logger.error("AscendStore lease cleanup returned %s; TTL will reclaim leases", rc)
            except Exception:
                if strict:
                    raise
                logger.warning("AscendStore deferred lease cleanup raised; TTL will reclaim leases", exc_info=True)
            ready = {k: ds[1:] for k, ds in live.items() if len(ds) > 1}

    def _retire_direct_reads(self, *, aborting: bool = False, closing: bool = False) -> None:
        """Fence native transfers and the selected reader before retiring this step.

        Dual-fence handoff with ``SelectedKVRuntime.take_step_fence()``:
        - ``ddr_done`` (returned here as ``event``) marks completion of all direct Host-DDR UVA->HBM copies,
          guarding MemCache read-lease release and ring-slot reuse.
        - ``compute_done`` (retained by the runtime) marks completion of target sparse attention, guarding
          next-step HBM slot overwrite (including native-only fallback steps).

        With ``async_scheduling``, host post-processing runs ahead of ``ddr_done``, so at most one deferred
        ``_pending_leases`` set stays parked behind ``ddr_done`` (synchronizing any prior pending fence before
        parking a new one). ``_take_step_leases`` merges per-key deadline lists across ``old`` and the current
        step so overlapping prefix keys shared with an in-flight reader are never unleased early.
        """
        self._check_direct_reads()
        runtime = self.selected_kv_runtime
        native = (
            runtime is None and self._pending_leases is None and not (aborting or closing or self._transfers_stopped)
        )
        check_step_transfers = False
        try:
            committed, event = runtime.take_step_fence(aborting=aborting) if runtime is not None else (True, None)
            self._check_direct_reads()
            aborting = aborting or self._transfers_stopped or not committed
            if event is not None and event.query():
                event = None
            if event is not None and (aborting or not self.async_scheduling):
                event.synchronize()
                event = None

            previous, old = self._pending_leases or (None, {})
            if closing:
                if previous is not None:
                    previous.synchronize()
                if runtime is not None:
                    runtime.close()
                self._check_direct_reads()
            elif aborting:
                self._drain_aborted_step()
            elif self._step_load_keys and self.kv_recv_thread is not None:
                self._quiesce_transfer_threads()
                check_step_transfers = True

            # Keep at most one pending DDR fence. Keys shared with a live
            # reader stay pinned with their individual acquisition deadlines.
            if event is not None and self._step_load_keys:
                if previous is not None:
                    previous.synchronize()
                self._pending_leases = event, self._take_step_leases(old)
                ready = old
            elif previous is not None and not closing and not previous.query():
                ready = self._take_step_leases(old, keep_overlaps=True)
            else:
                self._pending_leases = None
                ready = self._take_step_leases(old)
                ready.update(old)
        except BaseException:
            self._fail_direct_reads()
            raise
        self._release_leases(ready, strict=native)
        if check_step_transfers:
            for thread in (self.kv_recv_thread, self.kv_send_thread):
                if thread is not None:
                    thread.raise_if_failed()
            self._check_hybrid_load_errors()

    def reclaim_aborted_step_leases(self) -> None:
        self._retire_direct_reads(aborting=True)

    def shutdown(self, *, join_timeout: float = _THREAD_JOIN_TIMEOUT_S) -> None:
        if self._closed:
            return
        direct = self.selected_kv_runtime is not None or self._pending_leases is not None or self._transfers_stopped
        self._transfers_stopped = True
        try:
            stop_layerwise_transfer_threads(
                self,
                join_timeout if direct else None,
                "KV transfer thread did not exit during LayerwiseKVPoolWorker shutdown",
            )
        except BaseException:
            self._fail_direct_reads()
            raise
        if direct:
            self._retire_direct_reads(aborting=True, closing=True)
            self.selected_kv_runtime = None
        else:
            self._release_leases(self._take_step_leases())
        self.m_store.close()
        self._closed = True

    def get_finished(self, finished_req_ids: set[str], meta: AscendConnectorMetadata) -> tuple[set[str], set[str]]:
        self._retire_direct_reads()
        if self._snapshot_keys:
            for req_id in finished_req_ids | meta.preempted_req_ids:
                self._snapshot_keys.pop(req_id, None)
        # The handoff already owns all lease cleanup. The layerwise parent
        # would inspect the current lease set again, possibly after a new bind.
        return BaseKVPoolWorker.get_finished(self, finished_req_ids, meta)

    def prepare_layerwise_step(self, metadata: AscendConnectorMetadata) -> None:
        self._require_active_transfers()
        # Direct reads need the size from the leased lookup and worker ownership through the device fence.
        if metadata.scheduler_gva_read_lease is not None:
            raise RuntimeError("Selected KV cannot accept a scheduler_gva_read_lease")
        super().prepare_layerwise_step(metadata)

    def _has_unretired_step(self) -> bool:
        rt, recv = self.selected_kv_runtime, self.kv_recv_thread
        return bool(
            self._pending_leases is not None
            or self._step_load_keys
            or self._step_lease_deadline is not None
            or self._step_leased_gva_meta
            or self._step_cancelled.is_set()
            or (not self._loads_retired and self.next_layer_to_submit)
            or (recv is not None and recv.request_queue.unfinished_tasks)
            or any(ev.is_set() for ev in self.layer_load_finished_events or ())
            or (rt is not None and rt.has_unretired_step)
        )

    def wait_for_previous_save(self) -> None:
        if self._has_unretired_step():
            self.reclaim_aborted_step_leases()
        self._require_active_transfers()
        super().wait_for_previous_save()

    def process_layer_data(
        self,
        requests: list[ReqMeta],
        *,
        store_masks: list[tuple[Sequence[bool] | None, ...] | None] | None = None,
        prefetch_first_layer: bool = False,
    ) -> None:
        self._require_active_transfers()
        if prefetch_first_layer:
            raise ValueError("Selected KV does not support first-layer prefetch during metadata bind")
        self._loads_retired = True
        self._step_leased_gva_meta.clear()
        # Reset the previous step's cancellation and per-layer GET failure state before preparation.
        self._step_cancelled.clear()
        self._layer_load_aborted.clear()
        if self.kv_recv_thread is not None:
            self.kv_recv_thread.reset_step_state()
        super().process_layer_data(requests, store_masks=store_masks, prefetch_first_layer=False)
        if self._step_cancelled.is_set():
            raise RuntimeError("Layerwise load aborted")
        self._loads_retired = False

    def _submit_layer_save(self, layer_id: int) -> None:
        self._require_active_transfers()
        super()._submit_layer_save(layer_id)

    def _submit_ready_layer_loads(self, compute_boundary: torch.npu.Event | None = None) -> None:
        self._require_active_transfers()
        if self._loads_retired:
            raise RuntimeError("Layerwise load aborted or already retired")
        if self.next_layer_to_submit == 0 and self.selected_kv_runtime is not None:
            self.selected_kv_runtime.fence_before_initial_recv_submit()
        if self._step_cancelled.is_set():
            raise RuntimeError("Layerwise load aborted")
        super()._submit_ready_layer_loads(compute_boundary)

    def _wait_for_layer_load_event(self, layer_id: int) -> None:
        recv = self.kv_recv_thread
        assert recv is not None and self.layer_load_finished_events is not None
        event = self.layer_load_finished_events[layer_id]
        polls = 0
        while True:
            done = event.wait(timeout=_TRANSFER_SHUTDOWN_POLL_S)
            recv.raise_if_failed()
            # stop() can discard queued work without setting the event. An
            # in-flight task also signals in finally, including on cancellation.
            if self._transfers_stopped or self._direct_reads_unsynced or recv._stopping.is_set():
                raise RuntimeError("Layerwise KV transfer threads stopped or unsynchronized")
            if self._step_cancelled.is_set():
                raise RuntimeError("Layerwise load aborted")
            if done:
                return
            polls += 1
            if polls % _LAYER_LOAD_LOG_POLLS == 0:
                logger.info("Layerwise %d load not done, keep waiting", layer_id)

    def wait_for_layer_load(self) -> None:
        num_local = self._get_num_local_layers()
        layer_id = self.current_layer
        if layer_id >= num_local:
            return
        assert self.layer_load_finished_events is not None and self.kv_recv_thread is not None
        load_gate = reset_attention_load_gate()
        try:
            self.kv_recv_thread.raise_if_failed()
            self._submit_ready_layer_loads()
            if self.layer_load_tasks[layer_id] or layer_id in self.prefetch_layer_map:
                self._wait_for_layer_load_event(layer_id)
            if self.layerwise_offload:
                self._check_hybrid_load_errors()
            if self._step_cancelled.is_set():
                raise RuntimeError("Layerwise load aborted")
            if (
                self._enable_early_tail_save
                and layer_id == num_local - 1
                and layer_id not in self._recurrent_layers
                and self.layer_save_tasks[layer_id]
            ):
                load_gate.on_attention_enter = lambda: self._submit_tail_save_at_attention(layer_id)
            self.layer_load_finished_events[layer_id].clear()
            if self.selected_kv_runtime is not None and not self.is_layer_get_failed(layer_id):
                # Notify the runtime that layer_id's HBM slot finished SDMA and can accept a pending follower copy.
                self.selected_kv_runtime.on_layer_load_ready(layer_id)
        except Exception:
            self._step_cancelled.set()
            self._layer_load_aborted.set()
            load_gate.cancel()
            raise
