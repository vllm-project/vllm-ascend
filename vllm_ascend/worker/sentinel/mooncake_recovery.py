# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake PD and AscendStore resource recovery after device faults."""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import torch

from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    MOONCAKE_RECEIVE_MAX_WORKERS,
    global_te,
)


def _restore_receiver_transfers(worker, tracker_factory: Callable) -> None:
    """Restore shared Hybrid/V1 receive state using the connector's tracker type."""
    recv = worker.kv_recv_thread
    restore_mooncake_transfer_resources(
        worker,
        recv,
        lambda: ThreadPoolExecutor(
            max_workers=MOONCAKE_RECEIVE_MAX_WORKERS,
            initializer=torch.npu.set_device,
            initargs=(next(iter(recv.kv_caches.values()))[0].device,),
        ),
    )
    worker.xfer_handshake_metadata.te_rpc_port = worker.te_rpc_port
    _reset_receiver_state(recv, tracker_factory)


def _reset_receiver_state(recv, tracker_factory: Callable) -> None:
    if recv is not None:
        recv.task_tracker = tracker_factory()
        recv.request_task_counts.clear()
        recv.finished_request_markers.clear()
        with recv.proc_not_transfer_request_lock:
            recv.proc_not_transfer_request.clear()


def _restore_hybrid_transfers(self) -> None:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import KVCacheTaskTracker

    _restore_receiver_transfers(self, KVCacheTaskTracker)


def _restore_v1_transfers(self) -> None:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import KVCacheTaskTracker

    _restore_receiver_transfers(self, KVCacheTaskTracker)
    recv = self.kv_recv_thread
    if recv is not None:
        with recv.pending_reformat_lock:
            recv.pending_reformat.clear()
        recv.failed_recv_requests.clear()
        recv.invalid_block_ids.clear()


def _release_receiver_transfers(self, timeout: float) -> None:
    """Release Hybrid/V1 transport references after interrupted receives finish."""
    release_mooncake_transfer_resources(self, self.kv_recv_thread, timeout)


def _restore_pull_transfers(self) -> None:
    recv = self._recving_thread
    restore_mooncake_transfer_resources(
        self,
        recv,
        lambda: ThreadPoolExecutor(
            max_workers=self._get_transfer_max_workers(self.vllm_config),
            initializer=torch.npu.set_device,
            initargs=(recv.device,),
        ),
    )
    self.transfer_metadata = replace(self.transfer_metadata, te_rpc_port=self.te_rpc_port)
    self.xfer_handshake_metadata = self.transfer_metadata
    if recv is not None:
        recv.local_metadata = self.transfer_metadata
        recv.get_and_clear_finished_requests()
        recv.get_and_clear_invalid_block_ids()
        recv.remote_metadata.clear()
        recv.remote_tp_rank_groups.clear()
        recv.remote_layer_index_pairs.clear()


def _release_pull_transfers(self, timeout: float) -> None:
    """Drain ordinary Mooncake pull I/O on either P or D before reset."""
    release_mooncake_transfer_resources(self, self._recving_thread, timeout)


def _restore_pool_transfers(self) -> None:
    """Rebind pool buffers and threads to the rebuilt backend."""
    self.m_store.ensure_initialized()
    self.m_store.register_buffer(self._registered_buffers)
    self._start_kv_transfer_threads()


def _release_pool_transfers(self, timeout: float) -> None:
    """Stop pool I/O before releasing a store that may share the PD engine."""
    threads = [thread for thread in (self.kv_send_thread, self.kv_recv_thread) if thread is not None]
    for thread in threads:
        thread.stop()
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(timeout=max(0, deadline - time.monotonic()))
        if thread.is_alive():
            raise RuntimeError("KV pool transfers did not exit after device stop")
    self.m_store.release_for_recovery()
    self.kv_send_thread = self.kv_recv_thread = None
    self._transfer_threads_started = False
    self._previous_save_batch = None


def restore_mooncake_transfer_resources(worker: Any, receiver: Any, executor_factory: Callable) -> None:
    """Rebind a drained worker and publish its new transfer endpoint."""
    engine = global_te.transfer_engine
    if engine is None or worker.engine is not None:
        raise RuntimeError("Expected a rebuilt Mooncake engine and a released connector")
    worker.engine = engine
    worker.te_rpc_port = engine.get_rpc_port()
    if receiver is not None:
        receiver.engine = engine
        receiver.executor = executor_factory()


def release_mooncake_transfer_resources(worker: Any, receiver: Any, timeout: float) -> None:
    """Drain queue submissions and executor callbacks before dropping the shared engine."""
    if worker.engine is not global_te.transfer_engine:
        raise RuntimeError("Recovery requires the shared Mooncake transfer engine")
    if receiver is not None:
        deadline = time.monotonic() + timeout
        pending = receiver.request_queue
        with pending.all_tasks_done:
            if not pending.all_tasks_done.wait_for(lambda: pending.unfinished_tasks == 0, timeout=timeout):
                raise RuntimeError("Mooncake KV receives did not exit after device stop")
        # V2 queue completion only fences submission; its futures and callbacks
        # must finish too. A stalled native transfer must fail recovery on timeout.
        drain = threading.Thread(target=receiver.executor.shutdown, kwargs={"wait": True}, daemon=True)
        drain.start()
        drain.join(timeout=max(0, deadline - time.monotonic()))
        if drain.is_alive():
            raise RuntimeError("Mooncake KV transfer executor did not exit after device stop")
        receiver.engine = None
    worker.engine = None


def _transfer_recovery_handlers(worker, require_supported: bool = True):
    """Select recovery for supported workers without importing unused connectors."""
    module = type(worker).__module__
    if module.endswith(".mooncake_hybrid_connector"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import (
            MooncakeConnectorWorker as HybridConnectorWorker,
        )

        if type(worker) is HybridConnectorWorker:
            return _release_receiver_transfers, _restore_hybrid_transfers
    elif module.endswith(".mooncake_connector"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import MooncakeConnectorWorker

        if type(worker) is MooncakeConnectorWorker:
            return _release_receiver_transfers, _restore_v1_transfers
    elif module.endswith(".mooncake.pull_worker"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker

        if type(worker) is MooncakePullConnectorWorker:
            return _release_pull_transfers, _restore_pull_transfers
    elif any(cls.__module__.endswith(".ascend_store.pool_worker") for cls in type(worker).__mro__):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker

        if isinstance(worker, BaseKVPoolWorker):
            return _release_pool_transfers, _restore_pool_transfers
    if require_supported:
        raise RuntimeError(f"Transfer recovery is unsupported for {type(worker).__name__}")
    return None


def get_connector_workers(model_runner, require_supported: bool = True):
    # The runner retains its connector even if a failed dummy batch disabled it.
    runner_connector = getattr(model_runner, "kv_connector", None)
    # MRv2 may wrap the runner connector for Mamba copies or C8 scales.
    while runner_connector is not None and hasattr(runner_connector, "_connector"):
        runner_connector = runner_connector._connector
    connector = getattr(runner_connector, "kv_connector", None)
    if connector is None:
        from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

        connector = get_kv_transfer_group() if has_kv_transfer_group() else None
    workers = []
    for child in getattr(connector, "sub_connectors", (connector,)):
        worker = getattr(child, "connector_worker", None)
        if child is None:
            continue
        if _transfer_recovery_handlers(worker, require_supported=require_supported) is None:
            # Preserve ordinary retry for unsupported combinations; do not
            # rebuild an engine that an unhandled client may still own.
            return []
        workers.append(worker)
    # Pool clients must release their shared engine before the PD owner.
    return sorted(workers, key=lambda worker: not hasattr(worker, "m_store"))


def clear_cancelled_transfer_requests(connectors) -> None:
    """Drop old producer completions after this retry drained all transfers."""
    for worker in connectors:
        sender = getattr(worker, "kv_send_thread", None)
        if sender is None or not hasattr(sender, "task_tracker"):
            continue
        tracker = sender.task_tracker
        with sender.recovery_lock, tracker.done_task_lock:
            tracker.reqs_to_process.clear()
            tracker.finished_requests.clear()
            tracker.delayed_free_requests.clear()
            sender.port_send_num.clear()


def _wait_for_idle(thread, deadline: float) -> None:
    pending = thread.request_queue
    with pending.all_tasks_done:
        if not pending.all_tasks_done.wait_for(
            lambda: pending.unfinished_tasks == 0, timeout=max(0, deadline - time.monotonic())
        ):
            raise RuntimeError("Timed out draining KV transfers after device stop")
    if not thread.is_alive():
        raise RuntimeError("Cannot reuse a stopped KV transfer thread")


def drain_for_reuse(connectors, timeout: float) -> None:
    """Quiesce Hybrid PD and optional Mooncake Store before restarting devices."""
    deadline = time.monotonic() + timeout
    for worker in connectors:
        _, restore = _transfer_recovery_handlers(worker)
        if restore is _restore_pool_transfers:
            if worker.backend_name != "mooncake" or worker.use_layerwise or worker.shared_pool is not None:
                raise RuntimeError("KV transport reuse requires a non-layerwise Mooncake store without shared pool")
            for thread in (worker.kv_send_thread, worker.kv_recv_thread):
                if thread is not None:
                    _wait_for_idle(thread, deadline)
                    thread.raise_if_failed()
                    thread.reset_after_drain()
            worker._previous_save_batch = None
            with worker._invalid_block_ids_lock:
                worker._failed_requests.clear()
                worker._invalid_block_ids.clear()
            continue
        if (
            restore is not _restore_hybrid_transfers
            or worker.engine is None
            or worker.engine is not global_te.transfer_engine
        ):
            raise RuntimeError("KV transport reuse requires MooncakeHybridConnector with the shared transfer engine")
        if worker.kv_send_thread is not None and not worker.kv_send_thread.is_alive():
            raise RuntimeError("Cannot reuse a stopped Mooncake sender")
        recv = worker.kv_recv_thread
        if recv is None:
            continue
        _wait_for_idle(recv, deadline)
        # Hybrid calls task_done before sending the final peer notification.
        # Wait for the handler to return without shutting down its executor.
        while True:
            with recv.peer_request_queues_lock:
                if not recv.active_peer_request_handlers:
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Timed out draining Mooncake peer handlers")
            time.sleep(min(remaining, 0.01))
        _reset_receiver_state(recv, type(recv.task_tracker))
    clear_cancelled_transfer_requests(connectors)


def release_kv_transfer_resources(connectors, timeout: float):
    """Release clients before their shared engine; return regions for restoration."""
    for connector in connectors:
        release, _ = _transfer_recovery_handlers(connector)
        release(connector, timeout)
    clear_cancelled_transfer_requests(connectors)
    if connectors and global_te.transfer_engine is not None:
        return global_te.release_engine_and_registrations()
    return []


def restore_kv_transfer_resources(model_runner, connectors, regions) -> None:
    """Recreate the engine, registrations and clients from this recovery's state."""
    if regions:
        initialization_args = global_te.initialization_args
        if initialization_args is None:
            raise RuntimeError("Missing Mooncake transfer engine initialization parameters")
        global_te.get_transfer_engine(*initialization_args)
        ptrs, lengths = zip(*regions)
        global_te.register_buffer(list(ptrs), list(lengths))
    for connector in reversed(connectors):
        _, restore = _transfer_recovery_handlers(connector)
        restore(connector)
    # An interrupted dummy run can disable any V2 connector.
    runner_connector = getattr(model_runner, "kv_connector", None)
    if runner_connector is not None and hasattr(runner_connector, "set_disabled"):
        runner_connector.set_disabled(False)
