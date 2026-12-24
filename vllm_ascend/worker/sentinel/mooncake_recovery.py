# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake PD and AscendStore resource recovery after device faults."""

import time
from collections.abc import Callable

from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te


def _restore_receiver_transfers(worker, tracker_factory: Callable) -> None:
    """Restore shared Hybrid/V1 receive state using the connector's tracker type."""
    recv = worker.kv_recv_thread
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


def _drain_receiver_transfers(self, timeout: float) -> None:
    """Wait for interrupted Hybrid/V1 receives."""
    _drain_mooncake_transfers(self, self.kv_recv_thread, timeout)


def _restore_pull_transfers(self) -> None:
    recv = self._recving_thread
    if recv is not None:
        recv.get_and_clear_finished_requests()
        recv.get_and_clear_invalid_block_ids()
        recv.remote_metadata.clear()
        recv.remote_tp_rank_groups.clear()
        recv.remote_layer_index_pairs.clear()


def _drain_pull_transfers(self, timeout: float) -> None:
    """Drain ordinary Mooncake pull I/O on either P or D before reset."""
    _drain_mooncake_transfers(self, self._recving_thread, timeout)


def _restore_pool_transfers(self) -> None:
    for thread in (self.kv_send_thread, self.kv_recv_thread):
        if thread is not None:
            thread.reset_after_drain()
    self._previous_save_batch = None
    with self._invalid_block_ids_lock:
        self._failed_requests.clear()
        self._invalid_block_ids.clear()


def _wait_for_transfers(thread, deadline: float) -> None:
    pending = thread.request_queue
    with pending.all_tasks_done:
        if not pending.all_tasks_done.wait_for(
            lambda: pending.unfinished_tasks == 0 and not getattr(thread, "pending_callbacks", 0),
            timeout=max(0, deadline - time.monotonic()),
        ):
            raise RuntimeError("KV transfers did not finish after device stop")
    if not thread.is_alive():
        raise RuntimeError("KV transfer thread stopped during recovery")


def _drain_pool_transfers(self, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    for thread in (self.kv_send_thread, self.kv_recv_thread):
        if thread is not None:
            _wait_for_transfers(thread, deadline)
            thread.raise_if_failed()


def _drain_mooncake_transfers(worker, receiver, timeout: float) -> None:
    if worker.engine is None or worker.engine is not global_te.transfer_engine:
        raise RuntimeError("Recovery requires the shared Mooncake transfer engine")
    if receiver is not None:
        deadline = time.monotonic() + timeout
        _wait_for_transfers(receiver, deadline)
        # Hybrid/V1 signal task_done before sending the final peer notification.
        if hasattr(receiver, "active_peer_request_handlers"):
            while True:
                with receiver.peer_request_queues_lock:
                    if not receiver.active_peer_request_handlers:
                        break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Mooncake peer handlers did not finish after device stop")
                time.sleep(min(remaining, 0.01))


def _transfer_recovery_handlers(worker, require_supported: bool = True):
    """Select recovery for supported workers without importing unused connectors."""
    module = type(worker).__module__
    if module.endswith(".mooncake_hybrid_connector"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import (
            MooncakeConnectorWorker as HybridConnectorWorker,
        )

        if type(worker) is HybridConnectorWorker:
            return _drain_receiver_transfers, _restore_hybrid_transfers
    elif module.endswith(".mooncake_connector"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import MooncakeConnectorWorker

        if type(worker) is MooncakeConnectorWorker:
            return _drain_receiver_transfers, _restore_v1_transfers
    elif module.endswith(".mooncake.pull_worker"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker

        if type(worker) is MooncakePullConnectorWorker:
            return _drain_pull_transfers, _restore_pull_transfers
    elif any(cls.__module__.endswith(".ascend_store.pool_worker") for cls in type(worker).__mro__):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker

        if isinstance(worker, BaseKVPoolWorker):
            return _drain_pool_transfers, _restore_pool_transfers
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
    return workers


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


def drain_kv_transfer_resources(connectors, timeout: float) -> None:
    """Keep live transport endpoints and registrations across device recovery."""
    for connector in connectors:
        drain, _ = _transfer_recovery_handlers(connector)
        drain(connector, timeout)
    clear_cancelled_transfer_requests(connectors)


def restore_kv_transfer_resources(model_runner, connectors) -> None:
    """Clear per-request state before re-enabling transfers."""
    for connector in reversed(connectors):
        _, restore = _transfer_recovery_handlers(connector)
        restore(connector)
    # An interrupted dummy run can disable any V2 connector.
    runner_connector = getattr(model_runner, "kv_connector", None)
    if runner_connector is not None and hasattr(runner_connector, "set_disabled"):
        runner_connector.set_disabled(False)
