# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import BrokenExecutor, Future, ThreadPoolExecutor, wait
from functools import partial
from threading import Condition, Event
from typing import Any

import torch

from ...attention_fence import AttentionLoadGate, reset_attention_load_gate
from ..backend import Completion, Finish, OpenSession, Results, Segments, TransferLayer, TransferObjects
from .layout import local_segments

Target = tuple[str, Mapping[str, Any], int]
Session = tuple[Sequence[Target], OpenSession]
Fence = Callable[[], None]
_ABORT_POLL_SECONDS = 0.1


class TransferExecutor:
    """The model thread owns the step hooks and records fences on its current compute stream."""

    def __init__(self, set_device: Callable[[], None], prefetch_layers: int = 1):
        self._loads = ThreadPoolExecutor(1, thread_name_prefix="ascend-store-load", initializer=set_device)
        self._stores = ThreadPoolExecutor(1, thread_name_prefix="ascend-store-store", initializer=set_device)
        self._prefetch_layers = prefetch_layers
        self._step: tuple[_LayerBatch, ...] = ()
        self._limits = (0, 0)
        self._store_backlog: int | None = None
        self._queued_stores: deque[Future[Results]] = deque()
        self._defer_last_save = os.getenv("VLLM_ASCEND_LW_DEFER_LAST_SAVE") == "1"
        self._previous_store: Future[Results] | None = None
        self._wait_external: Callable[[int], None] | None = None
        self._gate: AttentionLoadGate | None = None
        self._current_layer: int | None = None

    def set_layer_batch_limits(self, blocks: int, size_bytes: int, store_backlog: int | None = None):
        self._limits = blocks, size_bytes
        self._store_backlog = store_backlog

    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]):
        self._wait_external = waiter

    def submit_load(self, targets: Sequence[Target], read: TransferObjects, ready: Fence | None = None):
        if targets and ready is None:
            ready = record_device_fence()
        return self._loads.submit(_transfer_objects, tuple(targets), read, ready)

    def load(self, targets: Sequence[Target], read: TransferObjects):
        return self.submit_load(targets, read).result()

    def submit_store(self, targets: Sequence[Target], write: TransferObjects):
        ready = record_device_fence() if targets else None
        return self._stores.submit(_transfer_objects, tuple(targets), write, ready)

    def store(self, targets: Sequence[Target], write: TransferObjects):
        return self.submit_store(targets, write).result()

    def wait_for_previous_store(self):
        task, self._previous_store = self._previous_store, None
        if task is not None:
            task.result()

    def begin_step(self, load: Session | None = None, store: Session | None = None):
        self.wait_for_previous_store()
        if self._step:
            self.abort_step()
        loads = _LayerBatch(self._loads, self._limits, self._wait_external)
        stores = _LayerBatch(self._stores, self._limits)
        self._step = loads, stores
        self._current_layer = None
        loads.open(load, record_device_fence() if load and load[0] else None)
        stores.open(store)

    def wait_for_layer_load(self, layer_id: int):
        if not self._step:
            return self.wait_for_layer_load_ready(layer_id)
        loads, _ = self._step
        if layer_id == self._current_layer:
            return loads.wait_layer(layer_id)
        self._release_gate()
        self._current_layer = layer_id
        if loads.needs_transfer(layer_id):
            loads.submit(layer_id)
        for layer in range(layer_id + 1, layer_id + self._prefetch_layers + 1):
            if not loads.needs_transfer(layer):
                continue
            if self._gate is None:
                self._gate = reset_attention_load_gate()
            loads.submit(layer, partial(_wait_for_prefetch, self._gate, loads.aborted))
        return loads.wait_layer(layer_id)

    def wait_for_layer_load_ready(self, layer_id: int):
        if not self._step:
            if self._wait_external is not None:
                self._wait_external(layer_id)
            return {}
        loads, _ = self._step
        return loads.wait_layer(layer_id)

    def save_layer(self, layer_id: int):
        _, stores = self._step
        if stores.needs_transfer(layer_id):
            task = stores.submit(layer_id, record_device_fence())
            if self._store_backlog is not None:
                self._queued_stores.append(task)
        if self._store_backlog is not None:
            queued = self._queued_stores
            while queued and (len(queued) > self._store_backlog or queued[0].done()):
                queued.popleft().result()

    def wait_for_layer_store(self, layer_id: int):
        _, stores = self._step
        return stores.wait_layer(layer_id)

    def finish_step(self, *, abort: bool = False, check_load: Callable[[Results], None] | None = None):
        loads, stores = self._step
        if abort:
            loads.aborted.set()
            stores.aborted.set()
            self._gate = None
        else:
            self._release_gate()
        self._step = ()
        self._queued_stores.clear()
        load = loads.finish()
        if check_load is not None:
            try:
                check_load(load.result())
            except BaseException:
                stores.aborted.set()
                stores.finish().result()
                raise
        store = stores.finish()
        if self._store_backlog is not None and not abort:
            if self._defer_last_save:
                self._previous_store = store
            else:
                store.result()
        return load, store

    def abort_step(self):
        if not self._step:
            return ()
        tasks = self.finish_step(abort=True)
        wait(tasks)
        return tuple(task.result() for task in tasks)

    def close(self):
        try:
            self.abort_step()
            self.wait_for_previous_store()
        finally:
            self._loads.shutdown(wait=True)
            self._stores.shutdown(wait=True)

    def _release_gate(self):
        if self._gate is not None:
            self._gate.record()
            self._gate = None


class _LayerBatch:
    def __init__(
        self, queue: ThreadPoolExecutor, limits: tuple[int, int], wait_external: Callable[[int], None] | None = None
    ):
        self._queue = queue
        self._limits = limits
        self._wait_external = wait_external
        self._condition = Condition()
        self._finished = False
        self._targets: tuple[Target, ...] = ()
        self._layers: dict[int, list[int]] = {}
        self._pending: dict[int, Future[Results]] = {}
        self.aborted = Event()
        self._opened: Future[tuple[TransferLayer, Finish]]

    def open(self, session: Session | None, ready: Fence | None = None):
        if session is None:
            return
        targets, open_session = session
        targets = tuple(targets)
        objects = []
        for index, (key, entry, _) in enumerate(targets):
            objects.append((key, entry["size_bytes"]))
            for layer_id, parts in entry["layers"].items():
                if parts.start < parts.stop:
                    self._layers.setdefault(layer_id, []).append(index)
        if objects:

            def open_objects():
                if ready is not None:
                    ready()
                return open_session(tuple(objects))

            self._opened = self._queue.submit(open_objects)
            self._targets = targets

    def needs_transfer(self, layer_id: int):
        return layer_id in self._layers and layer_id not in self._pending

    def submit(self, layer_id: int, ready: Fence | None = None):
        with self._condition:
            self._pending[layer_id] = self._queue.submit(self._copy, layer_id, ready)
            self._condition.notify_all()
            return self._pending[layer_id]

    def wait_layer(self, layer_id: int):
        if layer_id not in self._layers:
            if self._wait_external is not None:
                self._wait_external(layer_id)
            return {}
        with self._condition:
            self._condition.wait_for(lambda: layer_id in self._pending or self._finished)
            task = self._pending.get(layer_id)
        if task is None:
            raise RuntimeError(f"Transfer step ended before layer {layer_id} was submitted")
        return dict(zip(self._layers[layer_id], task.result(), strict=True))

    def finish(self):
        with self._condition:
            self._finished = True
            self._condition.notify_all()
        if not self._targets:
            empty: Future[Results] = Future()
            empty.set_result(())
            return empty
        try:
            return self._queue.submit(self._finish)
        except BrokenExecutor as error:
            # This queue's device initializer failed. The other queue still needs its finish task.
            failed: Future[Results] = Future()
            failed.set_exception(error)
            return failed

    def _copy(self, layer_id: int, ready: Fence | None):
        indices = self._layers[layer_id]
        if ready is not None and not self.aborted.is_set():
            ready()
        if self.aborted.is_set():
            return (False,) * len(indices)
        if self._wait_external is not None:
            self._wait_external(layer_id)
        transfer, _ = self._opened.result()
        max_blocks, max_bytes = self._limits
        segments: dict[int, Segments] = {}
        results = []
        size = 0
        for index in indices:
            _, entry, block_id = self._targets[index]
            row = local_segments(entry, block_id, layer_id)
            length = sum(n for _, n, _ in row) if max_bytes else 0
            if segments and (len(segments) == max_blocks or (max_bytes and size + length > max_bytes)):
                results.extend(_completed(transfer(segments)))
                segments.clear()
                size = 0
            segments[index] = row
            size += length
        results.extend(_completed(transfer(segments)))
        return tuple(results)

    def _finish(self):
        """The backend releases reads and publishes only writes marked complete, in original target order."""
        _, finish = self._opened.result()
        complete = [not self.aborted.is_set()] * len(self._targets)
        first_error = None
        for layer_id, indices in self._layers.items():
            task = self._pending.get(layer_id)
            try:
                results = task.result() if task is not None else (False,) * len(indices)
                for index, ok in zip(indices, results, strict=True):
                    complete[index] &= ok
            except BaseException as error:
                if first_error is None:
                    first_error = error
                for index in indices:
                    complete[index] = False
        closed = _completed(finish(tuple(complete)))
        if first_error is not None:
            raise first_error
        return tuple(ok and done for ok, done in zip(complete, closed, strict=True))


def _transfer_objects(targets: tuple[Target, ...], transfer: TransferObjects, ready: Fence | None = None):
    if not targets:
        return ()
    objects = tuple((key, entry["size_bytes"], local_segments(entry, block_id)) for key, entry, block_id in targets)
    if ready is not None:
        ready()
    return _completed(transfer(objects))


def _completed(result: Completion):
    """Backend completion covers device access to the submitted segments, including asynchronous copies."""
    return result.result() if isinstance(result, Future) else result


def record_device_fence():
    event = torch.npu.Event()
    event.record()
    return event.synchronize


def _wait_for_prefetch(gate: AttentionLoadGate, aborted: Event):
    while not aborted.is_set():
        if gate.wait(timeout=_ABORT_POLL_SECONDS):
            return
