# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import repeat
from typing import TYPE_CHECKING, Any

from torch import Tensor
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheConfig

from .backend import ObjectBatch, Results
from .backend.memcache import MemcacheBackend
from .metadata import RequestPlan, StepPlan, WorkerReport
from .transfer.executor import Fence, Target, record_device_fence
from .transfer.layout import WorkerLayout, object_key, partial_store_entry
from .transfer.resources import TransferResources

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    from .backend.mooncake import MooncakeBackend


@dataclass
class _Targets:
    rows: list[Target] = field(default_factory=list)
    owners: list[RequestPlan] = field(default_factory=list)
    host_start: int = 0


class KVPoolWorker:
    def __init__(
        self,
        backend: MemcacheBackend | MooncakeBackend,
        kv_cache_config: KVCacheConfig,
        layout: WorkerLayout,
        config: dict[str, Any],
        set_device: Callable[[], None],
        *,
        align_device: bool = False,
        auxiliary_caches: Mapping[str, Tensor | Sequence[Tensor]] | None = None,
    ):
        self._backend = backend
        self._loads: deque[tuple[Future[Results], _Targets, set[str]]] = deque()
        self._stores: deque[tuple[Future[Results], set[int], Sequence[RequestPlan]]] = deque()
        self._completed_events: set[int] = set()
        self._failed_events: set[int] = set()
        self._received: set[str] = set()
        self._invalid_blocks: set[int] = set()
        self._failed_receives: set[str] = set()
        self._saw_target = False
        self._load_ready: Fence | None = None
        self._last_store_layer: int | None = None
        self._requests: tuple[RequestPlan, ...] = ()
        self._layer_step = False
        self._layer_loads: _Targets | None = None
        self._mamba_copy: Callable[[str], None] | None = None

        with ExitStack() as rollback:
            rollback.callback(backend.close_client)
            self._layerwise = config["use_layerwise"]
            self._load_async = config["load_async"]
            self._grouped = len(kv_cache_config.kv_cache_groups) > 1
            self._resources = TransferResources(
                backend, layout.caches, align_device=align_device, auxiliary_caches=auxiliary_caches
            )
            rollback.pop_all()
            rollback.callback(self._resources.close)
            self._layer_index = layout.layer_index
            self._draft_layers = layout.draft_layers
            self._load_entries = layout.load_entries if layout.load_entries is not None else layout.entries
            self._store_entries = {
                gid: tuple(entry for entry in entries if entry["can_store"]) for gid, entries in layout.entries.items()
            }
            self._host_groups = {gid for gid in layout.entries if kv_cache_config.kv_cache_groups[gid].host_resident}
            self._executor = self._resources.start(set_device, config["prefetch_layers"])
            self._executor.set_layer_batch_limits(
                config["layerwise_max_transfer_blocks"],
                config["layerwise_max_transfer_bytes"],
                config.get("layerwise_store_backlog"),
            )
            rollback.pop_all()

    def on_kv_cache_ready(self):
        self._backend.on_kv_cache_ready()

    def unregister_kv_caches(self):
        if self._requests or self._layer_step:
            raise RuntimeError("Cannot unregister KV buffers during a model step")
        self._collect_stores(wait=True)
        wait([task for task, _, _ in self._loads])
        self._resources.unregister_buffers()

    def restore_kv_caches(self):
        self._resources.register_buffers()

    def _targets(self, requests: Sequence[RequestPlan], *, store: bool):
        targets = _Targets()
        entries = self._store_entries if store else self._load_entries
        host_rows: list[Target] = []
        host_owners: list[RequestPlan] = []
        for request in requests:
            blocks = request.stores if store else request.loads
            for gid, pairs in blocks.items():
                local = entries[gid]
                if not local or not pairs:
                    continue
                rows, owners = (host_rows, host_owners) if gid in self._host_groups else (targets.rows, targets.owners)
                tail = request.store_tails.get(gid) if store and request.store_tails else None
                for block_hash, block_id in pairs:
                    for entry in local:
                        target = (
                            partial_store_entry(entry, tail[1], tail[2]) if tail and block_hash == tail[0] else entry
                        )
                        rows.append((object_key(entry, block_hash), target, block_id))
                owners.extend(repeat(request, len(pairs) * len(local)))
        targets.host_start = len(targets.rows)
        targets.rows.extend(host_rows)
        targets.owners.extend(host_owners)
        return targets

    def bind_step(self, plan: StepPlan):
        self._executor.wait_for_previous_store()
        if self._requests or self._layer_step:
            self.clear_step()
        if not plan.requests:
            self._layer_step = self._layerwise
            return
        self._requests = tuple(r for r in plan.requests if not r.store_source_ready)
        if self._load_async and any(
            pairs and self._load_entries[gid] for r in self._requests for gid, pairs in r.loads.items()
        ):
            # Capture preceding block zeroing and copy-on-write before unrelated forwards are enqueued.
            self._load_ready = record_device_fence()
        ready = [r for r in plan.requests if r.store_source_ready]
        if ready:
            try:
                self._store_blocks(ready)
                self._collect_stores(wait=True)
            except BaseException:
                skipped = _events(ready)
                self._completed_events.update(skipped)
                self._failed_events.update(skipped)
                self.clear_step()
                raise
        if self._layerwise:
            self._layer_step = True
            if not self._requests:
                return
            loads = self._targets(self._requests, store=False)
            stores = self._targets(self._requests, store=True)
            if not loads.rows and not stores.rows:
                return
            self._layer_loads = loads
            self._executor.begin_step(
                (loads.rows, self._backend.open_load),
                (stores.rows, self._backend.open_store),
            )

    def _block_io(self, targets: _Targets, store: bool):
        transfer = self._store_missing if store else self._backend.load
        if targets.host_start == len(targets.rows):
            return transfer
        assert isinstance(self._backend, MemcacheBackend)
        copy = self._store_missing if store else self._backend.load

        def transfer_mixed(objects: ObjectBatch):
            split = targets.host_start
            device = copy(objects[:split], host=False) if split else ()
            return device + copy(objects[split:], host=True)

        return transfer_mixed

    def _store_missing(self, objects: ObjectBatch, *, host: bool | None = None):
        keys = [key for key, _, _ in objects]
        try:
            if isinstance(self._backend, MemcacheBackend):
                existing = self._backend.existing_keys(keys)
                present = [key in existing for key in keys]
            else:
                present = list(self._backend.lookup(keys))
        except Exception:
            logger.exception("AscendStore could not check existing objects before PUT")
            present = [False] * len(keys)
        missing = [i for i, exists in enumerate(present) if not exists]
        if missing:
            rows = tuple(objects[i] for i in missing)
            if host is None:
                written = self._backend.store(rows)
            else:
                assert isinstance(self._backend, MemcacheBackend)
                written = self._backend.store(rows, host=host)
            for i, ok in zip(missing, written, strict=True):
                present[i] = ok
        return tuple(present)

    def start_load(self):
        if self._layerwise:
            return
        requests = [r for r in self._requests if r.loads]
        if not requests:
            return
        targets = self._targets(requests, store=False)
        if not targets.rows:
            if self._load_async:
                # This rank has nothing to copy, but acknowledgements still follow load submission order.
                received = self._loads[-1][2] if self._loads else self._received
                received.update(r.request_id for r in requests)
            return
        task = self._executor.submit_load(targets.rows, self._block_io(targets, False), self._load_ready)
        if self._load_async:
            self._loads.append((task, targets, {r.request_id for r in requests}))
        else:
            self._check_loads(targets, enumerate(_results(task, targets)))

    def _check_loads(self, targets: _Targets, results: Iterable[tuple[int, bool]]):
        failed = {i for i, ok in results if not ok}
        if not failed:
            return
        affected = {targets.owners[i].request_id: targets.owners[i] for i in failed}
        if self._layerwise:
            self.clear_step()
            raise RuntimeError(f"AscendStore synchronous KV load failed for {sorted(affected)}")
        if self._grouped:
            recoverable = {r for r, plan in affected.items() if self._load_async or plan.invalidate_on_load is not None}
            self._failed_receives.update(recoverable)
            if unreported := affected.keys() - recoverable:
                logger.error("Mooncake load failed for grouped requests %s without a flat block fallback", unreported)
            return
        self._invalid_blocks.update(targets.rows[i][2] for i in failed)
        for plan in affected.values():
            if plan.invalidate_on_load is not None:
                self._invalid_blocks.update(plan.invalidate_on_load)

    def wait_for_layer_load(self, layer_name: str):
        if self._layer_step:
            layer_id = self._layer_index(layer_name)
            if layer_id in self._draft_layers:
                return
            self._saw_target = True
            if self._last_store_layer is not None and self._last_store_layer != layer_id:
                self._executor.save_layer(self._last_store_layer)
                self._last_store_layer = None
            results = self._executor.wait_for_layer_load(layer_id)
            if self._layer_loads is not None:
                self._check_loads(self._layer_loads, results.items())
            if self._mamba_copy is not None:
                self._mamba_copy(layer_name)

    def finish_forward(self):
        if self._layer_step and self._saw_target:
            for layer in self._draft_layers:
                results = self._executor.wait_for_layer_load(layer)
                if self._layer_loads is not None:
                    self._check_loads(self._layer_loads, results.items())

    def wait_for_layer_load_ready(self, layer_name: str):
        if self._layer_step:
            self._executor.wait_for_layer_load_ready(self._layer_index(layer_name))

    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]):
        if self._layerwise:
            self._executor.set_external_slot_release_waiter(waiter)
        return self._layerwise

    def prepare_mamba_state_copy(self, state: AscendMambaHybridModelState):
        if self._layerwise:
            self._mamba_copy = state.do_mamba_copy_for_layer
        return self._layerwise

    def finish_mamba_state_copy(self):
        self._mamba_copy = None

    def save_layer(self, layer_name: str):
        if self._layer_loads is not None:
            # A physical layer can have multiple cache owners whose save hooks run separately.
            layer = self._layer_index(layer_name)
            if layer not in self._draft_layers:
                self._last_store_layer = layer

    def wait_for_save(self):
        requests = self._requests
        try:
            if self._layer_loads is not None:
                loads = self._layer_loads
                if self._last_store_layer is not None:
                    self._executor.save_layer(self._last_store_layer)
                    self._last_store_layer = None
                if self._saw_target:
                    for layer in self._draft_layers:
                        self._executor.save_layer(layer)
                _, store = self._executor.finish_step(
                    check_load=lambda results: self._check_loads(loads, enumerate(results))
                )
                self._stores.append((store, _events(requests), ()))
                self._layer_loads = None
            elif self._layer_step:
                if requests:
                    completed = self._stores[-1][1] if self._stores else self._completed_events
                    completed.update(_events(requests))
            elif requests:
                self._store_blocks(requests)
        except BaseException:
            self.clear_step()
            raise
        self._layer_step = False
        self._saw_target = False
        self._requests = ()

    def _store_blocks(self, requests: Sequence[RequestPlan]):
        if not any(r.stores or r.store_event_id is not None for r in requests):
            return
        targets = self._targets(requests, store=True)
        events = _events(requests)
        if targets.rows:
            store = self._executor.submit_store(targets.rows, self._block_io(targets, True))
            self._stores.append((store, events, targets.owners))
            if targets.host_start < len(targets.rows):
                self._collect_stores(wait=True)
        else:
            self._completed_events.update(events)

    def handle_preemptions(self):
        self._executor.wait_for_previous_store()
        # A scheduler pin prevents recycling, but a running request can still update its partial page.
        self._collect_stores(wait=True)

    def _collect_stores(self, *, wait: bool = False):
        while self._stores and (wait or self._stores[0][0].done()):
            task, events, owners = self._stores.popleft()
            try:
                results = task.result()
                if owners and len(results) != len(owners):
                    raise ValueError(f"Store returned {len(results)} results for {len(owners)} objects")
                failures = results.count(False)
                if failures:
                    self._failed_events.update(_events([r for r, ok in zip(owners, results) if not ok]))
                    logger.warning("AscendStore failed to publish %d of %d KV objects", failures, len(results))
            except Exception:
                self._failed_events.update(_events(owners))
                logger.exception("AscendStore failed to publish its store batch")
            self._completed_events.update(events)

    def get_transfer_results(self, finished_req_ids: set[str]):
        received, self._received = self._received, set()
        while self._loads and self._loads[0][0].done():
            task, targets, requests = self._loads[0]
            self._check_loads(targets, enumerate(_results(task, targets)))
            received.update(requests)
            self._loads.popleft()
        failed, self._failed_receives = self._failed_receives, set()
        return KVConnectorTransferResults(finished_sending=set(), finished_recving=received, failed_recving=failed)

    def get_block_ids_with_load_errors(self):
        failed, self._invalid_blocks = self._invalid_blocks, set()
        return failed

    def build_connector_worker_meta(self):
        self._collect_stores()
        events, self._completed_events = self._completed_events, set()
        failed, self._failed_events = self._failed_events, set()
        return WorkerReport(dict.fromkeys(events, 1), failed) if events else None

    def clear_step(self):
        try:
            if self._layer_loads is not None:
                self._layer_loads = None
                self._executor.abort_step()
        finally:
            self._layer_step = False
            skipped = _events(self._requests)
            self._completed_events.update(skipped)
            self._failed_events.update(skipped)
            self._requests = ()
            self._saw_target = False
            self._load_ready = None
            self._last_store_layer = None
            self.finish_mamba_state_copy()

    def close(self):
        try:
            self.clear_step()
            self._collect_stores(wait=True)
            for task, _, _ in self._loads:
                task.result()
        finally:
            self._resources.close()


def _results(task: Future[Results], targets: _Targets):
    try:
        return task.result()
    except Exception:
        logger.exception("AscendStore failed to load its KV batch")
        return (False,) * len(targets.rows)


def _events(requests: Sequence[RequestPlan]):
    return {r.store_event_id for r in requests if r.store_event_id is not None}
