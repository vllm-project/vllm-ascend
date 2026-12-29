# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Optional pull diagnostics for a local controller with exclusive admission."""

import contextlib
import json
import os
import stat
import tempfile
import threading
from pathlib import Path
from typing import Any


class PullReadTracker:
    """Count submitted requests through the last callback, even after queue.task_done()."""

    def __init__(self, rank: int, dp_rank: int = 0, pp_rank: int = 0) -> None:
        if (
            type(rank) is not int
            or rank < 0
            or type(dp_rank) is not int
            or dp_rank < 0
            or type(pp_rank) is not int
            or pp_rank < 0
        ):
            raise ValueError("PullReadTracker ranks must be non-negative integers")
        self.rank = rank
        self.dp_rank = dp_rank
        self.pp_rank = pp_rank
        self.lock = threading.Lock()
        self.pending: set[str] = set()
        self.armed: str | None = None
        self.reads: dict[str, int] = {}
        self.completed: list[dict[str, Any]] = []
        self.failed = False

    def enqueue(self, ids) -> None:
        with self.lock:
            if self.pending.intersection(ids):
                self.failed = True
            self.pending.update(ids)

    def record_read(self, request_ids: list[str], size: int) -> None:
        # Only request mode supports attributing the exact READ byte count.
        if self.armed is None:
            return
        with self.lock:
            if len(request_ids) != 1 or self.armed is None:
                self.failed = True
                return
            key = request_ids[0]
            if key.startswith(self.armed):
                self.reads[key] = self.reads.get(key, 0) + size

    def finish(self, key, request, failed, finished_queue) -> None:
        with self.lock:
            if key not in self.pending or failed:
                self.failed = True
            if self.armed is not None and key.startswith(self.armed):
                self.completed.append(
                    dict(
                        request_id=key,
                        remote_engine_id=request.remote_engine_id,
                        remote_request_id=request.remote_request_id,
                        num_blocks=sum(map(len, request.remote_block_ids)),
                        bytes_transferred=self.reads.pop(key, 0),
                        failed=failed,
                        dp_rank=self.dp_rank,
                        pp_rank=self.pp_rank,
                        tp_rank=self.rank,
                    )
                )
            finished_queue.put((key, failed))
            self.pending.discard(key)

    def snapshot(self, receiver, action: str, prefix: str | None) -> dict[str, Any]:
        with self.lock, receiver.invalid_block_ids_lock:
            counts = dict(
                unfinished_tasks=receiver.request_queue.unfinished_tasks,
                pending_reads=len(self.pending),
                finished_requests=receiver.finished_requests.qsize(),
                invalid_block_ids=len(receiver.invalid_block_ids),
            )
            if self.failed or not receiver.is_alive():
                raise RuntimeError("Mooncake pull receiver failed")
            result: dict[str, Any] = {
                "dp_rank": self.dp_rank,
                "pp_rank": self.pp_rank,
                "tp_rank": self.rank,
                **counts,
            }
            if action == "status":
                return result
            if any(counts.values()) or not prefix:
                raise RuntimeError("Mooncake pull receiver has not settled")
            if action == "arm" and self.armed is None:
                self.armed = prefix
            elif action == "finish" and prefix == self.armed:
                result["kv_handoff_witness"], self.completed = self.completed, []
                self.armed = None
                self.reads.clear()
            else:
                raise ValueError("Invalid Mooncake handoff probe transition")
            return result


class PullReceipts:
    """Scheduler-owned request ledger. Publish only at an explicit cache barrier."""

    def __init__(self, directory: str, dp_rank: int = 0, dp_size: int = 1) -> None:
        if type(dp_rank) is not int or type(dp_size) is not int or dp_size < 1 or not 0 <= dp_rank < dp_size:
            raise ValueError("PullReceipts requires 0 <= dp_rank < dp_size")
        self.directory = Path(directory)
        info = self.directory.lstat()
        if (
            not self.directory.is_absolute()
            or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("pull_receipt_dir must be an absolute private directory owned by the scheduler user")
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.sequence = 0
        self._lock = threading.Lock()
        self._requests: dict[str, dict[str, Any]] = {}
        self.failure: str | None = None

    def record(self, request_id: str, **fields) -> None:
        with self._lock:
            if self.failure is not None:
                return
            if len(request_id) > 256 or (request_id not in self._requests and len(self._requests) >= 16384):
                self.failure = "overflow"
                return
            row = self._requests.setdefault(request_id, {})
            if row.keys() & fields.keys():
                self.failure = "duplicate"
                return
            row.update(fields)

    def received(self, request_id: str) -> bool:
        with self._lock:
            row = self._requests.get(request_id, {})
            return row.get("external_tokens", 0) > 0 and row.get("failed") is False

    def snapshot(self, scheduler, manager) -> dict[str, Any]:
        # The EngineCore scheduler owns the cache manager. External controllers
        # read the published file, never live cache objects on an API thread.
        with self._lock:
            requests = {key: row.copy() for key, row in self._requests.items()}
            failure = self.failure
            sequence = self.sequence
        pending = {
            "send": len(scheduler._reqs_need_send),
            "recv": len(scheduler._reqs_need_recv),
            "batch": len(scheduler._reqs_in_batch),
            "recv_info": len(scheduler._reqs_recv_info),
        }
        sender = scheduler._sending_thread
        receiver = scheduler._recving_thread
        heartbeat = scheduler._heartbeat_thread
        if scheduler.kv_transfer_config.is_kv_producer:
            if sender is None or not sender.is_alive():
                failure = "sender_unavailable"
            else:
                with sender.state_lock:
                    pending.update(
                        delayed=len(sender.delayed_free_requests),
                        renewed=len(sender.renewed_requests),
                        finished=sender.finished_requests.qsize(),
                    )
                    if sender.lease_expired:
                        failure = "expired"
        else:
            if receiver is None or heartbeat is None or not receiver.is_alive() or not heartbeat.is_alive():
                failure = "receiver_unavailable"
            else:
                pending["done"] = receiver.request_queue.unfinished_tasks
                if receiver.notification_failed:
                    failure = "notification_failed"
                with heartbeat.state_lock:
                    pending["renewals"] = len(heartbeat.requests) + int(heartbeat.sending)
        if manager is None:
            failure = "cache_manager_unbound"
        else:
            # A DONE can reach the scheduler before the engine frees its blocks.
            pool = manager.block_pool
            # Match BlockPool.reset_prefix_cache: the null block is never free.
            used = pool.num_gpu_blocks - pool.get_num_free_blocks()
            if used < 1:
                failure = "invalid_block_pool"
            pending["owned_blocks"] = max(0, used - 1)
            pending["owners"] = sum(any(manager.get_block_ids(key)) for key in requests)
        return dict(
            version=1,
            sequence=sequence,
            engine_id=str(scheduler.engine_id),
            role=scheduler.kv_transfer_config.kv_role,
            dp_rank=self.dp_rank,
            dp_size=self.dp_size,
            failure=failure,
            pending=pending,
            requests=requests,
            clean=failure is None and not any(pending.values()),
        )

    def _atomic_write(self, filename: str, payload: str) -> None:
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=self.directory,
                prefix=f".{filename}.",
                delete=False,
            ) as out:
                tmp_path = out.name
                out.write(payload)
            os.replace(tmp_path, self.directory / filename)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)

    def publish(self, scheduler, manager) -> bool:
        # A reset cannot forgive forced release or forget the old IDs. A new
        # process and private directory start a new ledger after a fault.
        with self._lock:
            self.sequence += 1
        status = self.snapshot(scheduler, manager)
        payload = json.dumps(status)
        self._atomic_write(f"pull-dp{self.dp_rank}.json", payload)
        if self.dp_size == 1:
            self._atomic_write("pull.json", payload)
        return status["clean"]
