# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P adds object references; each D rank releases its own logical shards."""

import time
from threading import Lock

from vllm.logger import logger


def unpin(backend, keys):
    if keys:
        try:
            statuses = backend.soft_pin_dec(list(keys))
            if statuses is None or len(statuses) != len(keys) or any(statuses):
                logger.warning("Pool PD unpin failed: %s; leaving cleanup to TTL", statuses)
        except Exception:
            logger.exception("Pool PD unpin failed; leaving cleanup to TTL")


def pin(backend, keys, ttl_ms):
    # Repeated keys deliberately represent distinct logical consumer shares.
    # PR779 applies one reference operation per vector entry, in one RPC.
    statuses = backend.soft_pin_add(list(keys), ttl_ms) if keys else []
    if statuses is None or len(statuses) != len(keys) or any(statuses):
        unpin(backend, [key for key, status in zip(keys, statuses or ()) if status == 0])
        raise RuntimeError(f"MemCache handoff soft pin failed: {statuses}")


class HandoffReleases:
    """Deduplicate releases on this D replica; no producer state or ACK objects.

    The proxy must dispatch a handoff to only one D replica. A retry on that
    replica may read again, but cannot decrement another handoff's references.
    The P deadline is conservative relative to the native pin TTL; expired
    handoffs never decrement possibly recreated object keys.
    """

    def __init__(self, backend):
        self.backend = backend
        self.released = {}
        self.lock = Lock()

    def release(self, request, keys):
        with self.lock:
            now = time.time()
            self.released = {key: end for key, end in self.released.items() if end > now}
            if not request.handoff_id or request.handoff_deadline <= now or request.handoff_id in self.released:
                return
            # Mark before the RPC: ambiguous errors must not cause a new decrement.
            self.released[request.handoff_id] = request.handoff_deadline
            unpin(self.backend, keys)
            logger.info("Pool PD UNPIN handoff=%s references=%d", request.handoff_id, len(keys))
