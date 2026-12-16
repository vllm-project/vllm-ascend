# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P adds object references; each D rank releases its own logical shards."""

from threading import Lock

from vllm.logger import logger


def handoff_reference_count(store_tp, object_shards, *, consumer_tp=None):
    """Shares for one object in the existing DCP1, consumer-PCP1 format.

    Its unique producer reserves Store-TP/object-shards shares. Every consumer
    TP rank drops its fraction, including local hits and TP replicas. Producer
    PCP replicas do not increase this budget. A multi-PCP consumer delays all
    releases until Core reports the whole TP x PCP receive complete. Only its
    PCP0 ranks then release this same TP-only budget (the union of their PCP
    state slices). Per-rank receive completion must never release these pins.

    ``store_tp`` is this component's reference budget: configured physical
    Store TP for attention/rings, and source TP x PCP Store shards for KDA.
    A distinct KDA shard reserves one share and its sole D owner releases it.
    """
    sizes = (store_tp, object_shards) if consumer_tp is None else (store_tp, object_shards, consumer_tp)
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Pool PD handoff sizes must be positive integers")
    divisor = object_shards if consumer_tp is None else max(object_shards, consumer_tp)
    if store_tp % divisor:
        raise ValueError("Pool PD handoff reference shares must divide Store TP")
    return store_tp // divisor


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
    statuses = backend.soft_pin_add(list(keys), ttl_ms) if keys else []
    if statuses is None or len(statuses) != len(keys) or any(statuses):
        unpin(backend, [key for key, status in zip(keys, statuses or ()) if status == 0])
        raise RuntimeError(f"MemCache handoff soft pin failed: {statuses}")


class HandoffReleases:
    """Deduplicate releases on this D replica; no producer state or ACK objects.

    The proxy must dispatch a handoff to only one D replica. A retry on that
    replica may read again, but cannot decrement another handoff's references.
    """

    def __init__(self, backend):
        self.backend = backend
        # shortcut: released ids never expire; the set grows per handoff for the
        # process lifetime, upgrade to a bounded TTL cache if long-lived.
        self.released = set()
        self.lock = Lock()

    def release(self, request, keys):
        with self.lock:
            if not request.handoff_id or request.handoff_id in self.released:
                return
            # Mark before the RPC: ambiguous errors must not cause a new decrement.
            self.released.add(request.handoff_id)
            unpin(self.backend, keys)
            logger.info("Pool PD UNPIN handoff=%s references=%d", request.handoff_id, len(keys))
