# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded producer leases released after all consumers finish native reads."""

import time
from threading import Event, RLock, Thread

from vllm.logger import logger

_POLL_INTERVAL_S = 0.2
_ACK_ALLOCATION_TTL_MS = 30000


def ack_keys(handoff_id, store_tp):
    if (
        not isinstance(handoff_id, str)
        or len(handoff_id) != 32
        or any(c not in "0123456789abcdef" for c in handoff_id)
    ):
        raise ValueError("Invalid pool PD handoff ID")
    return tuple(f"ascend_pd_ack_v1@{handoff_id}@{rank}" for rank in range(store_tp))


def acknowledge_handoff(backend, handoff_id, rank, local_tp, store_tp):
    """Publish metadata-only completion markers after this rank's copy drains.

    One D rank owns each logical shard marker, including divisible P/D TP.
    No reader can release another reader's share of a handoff protection.
    Markers carry no cache bytes and are ordinary evictable pool objects.
    """
    try:
        if not 0 <= rank < local_tp <= store_tp or store_tp % local_tp:
            raise ValueError("Invalid consumer rank or TP for handoff completion")
        keys = list(ack_keys(handoff_id, store_tp)[rank::local_tp])
        # Native WRITE_OK publishes the marker and consumes its allocation
        # lease. Its byte is never read; readability is the entire message.
        addresses = backend.batch_alloc(keys, [1] * len(keys), _ACK_ALLOCATION_TTL_MS)
        if len(addresses) != len(keys) or not all(addresses):
            raise RuntimeError("Handoff completion marker allocation failed")
        statuses = backend.batch_write_finish(keys, [0] * len(keys))
        if len(statuses) != len(keys) or any(statuses):
            raise RuntimeError("Handoff completion marker publication failed")
        logger.info("Pool PD READ_DONE handoff=%s rank=%d shards=%d", handoff_id, rank, len(keys))
    except Exception:
        # Reading succeeded. Missing/evicted ACKs retain P's TTL fallback,
        # rather than converting a successful request into a model failure.
        logger.exception("Pool PD completion notification failed; producer protection expires by TTL")


class HandoffProtection:
    """Reap even while P is idle, without waiting for its next model step."""

    def __init__(self, io, store_tp, *, start=True):
        self.io = io
        self.store_tp = store_tp
        self.holds = {}
        self.lock = RLock()
        self.stop = Event()
        self.thread = None
        if start:
            self.thread = Thread(target=self._run, name="pool-pd-handoff", daemon=True)
            self.thread.start()

    def protect(self, handoff_id, keys, deadline, ttl_ms):
        markers = ack_keys(handoff_id, self.store_tp)
        with self.lock:
            if handoff_id in self.holds:
                raise ValueError("Duplicate pool PD handoff protection")
            self.io.retain_keys(keys, ttl_ms)
            self.holds[handoff_id] = (deadline, tuple(keys), markers)

    def reap(self, *, closing=False):
        with self.lock:
            for handoff_id, (deadline, keys, markers) in list(self.holds.items()):
                expired = time.monotonic() >= deadline
                complete = False
                if not closing and not expired:
                    hits = self.io.batch_is_exist(list(markers))
                    complete = len(hits) == len(markers) and all(hits)
                if closing or expired or complete:
                    self.io.release_retained_keys(keys)
                    del self.holds[handoff_id]
                    logger.info(
                        "Pool PD RELEASE handoff=%s reason=%s objects=%d",
                        handoff_id,
                        "read_done" if complete else "shutdown" if closing else "ttl",
                        len(keys),
                    )

    def _run(self):
        try:
            self.io.backend.set_device()
        except Exception:
            logger.exception("Pool PD handoff reaper could not set device; backend TTL remains active")
            return
        while not self.stop.wait(_POLL_INTERVAL_S):
            try:
                self.reap()
            except Exception:
                logger.exception("Pool PD handoff reaper failed; backend TTL remains active")

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.reap(closing=True)
