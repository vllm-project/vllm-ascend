# SPDX-License-Identifier: Apache-2.0
"""Admission only. Backends own readiness, leases and in-flight bookkeeping."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from vllm.logger import logger

from ..metadata import AscendConnectorMetadata, ReqMeta
from .pool_scheduler import LayerwiseKVPoolScheduler


@dataclass
class Check:
    prefix: tuple
    result: tuple
    spec: object
    keys: list
    future: object = None
    next_poll: float = 0
    admitted: bool = False


class ReadinessScheduler(LayerwiseKVPoolScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._status = self.store_scheduler.prefetch_reader(scheduler_lookup=True)
        if self._status is None:
            raise RuntimeError("Scheduler lookup requires enabled SSD prefetch and a status-capable backend")
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="kv-status")
        self._checks = {}
        self._deadlines = {}
        self._bounds = {}
        self._interval = 0.020
        self._budget = 30.0

    def _drop(self, rid):
        self._bounds.pop(rid, None)
        check = self._checks.pop(rid, None)
        if check and check.future is not None:
            check.future.cancel()

    def _prefetch_external_hit_bound(self, request, limit):
        rid = request.request_id
        signature = (limit, tuple(request.block_hashes), getattr(request, "skip_reading_external_kv", False))
        previous = self._bounds.get(rid)
        if rid in self._checks and previous and previous[0] == signature:
            self._prefetched_external_hit = (request, previous[1])
            return previous[2]
        self._drop(rid)
        bound = super()._prefetch_external_hit_bound(request, limit)
        if self._prefetched_external_hit:
            self._bounds[rid] = (signature, self._prefetched_external_hit[1], bound)
        return bound

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        now = time.monotonic()
        prefix = (num_computed_tokens, tuple(request.block_hashes))
        check = self._checks.get(rid)
        if check and check.prefix != prefix:
            self._drop(rid)
            check = None
        if check is None:
            result = super().get_num_new_matched_tokens(request, num_computed_tokens)
            spec = self.load_specs.get(rid)
            if not spec or not (result[0] or spec.can_load) or now >= self._deadlines.get(rid, float("inf")):
                return result
            meta = AscendConnectorMetadata(set())
            meta.add_request(ReqMeta(rid, block_hashes=request.block_hashes, load_spec=replace(spec, can_load=True)))
            keys = self._scheduler_read_keys(meta)
            if not keys:
                return result
            self._deadlines.setdefault(rid, now + self._budget)
            self._checks[rid] = check = Check(prefix, result, self.load_specs.pop(rid), keys)
            try:
                initial = self._status(keys)
                if initial == "BYPASS":
                    self.store_scheduler.prefetch_selected(keys)
            except Exception:
                logger.warning("Initial prefetch check failed; using worker load", exc_info=True)
                initial = "FALLBACK"
            if initial == "STALE":
                self._drop(rid)
                return None, False
            if initial not in ("BYPASS", "PENDING"):
                initial = "READY" if initial == "READY" else "FALLBACK"
                check.admitted = True
                logger.info("SSD admission rid=%s state=%s keys=%d", rid, initial, len(keys))
        self._prefetched_external_hit = None
        if check.admitted:
            self.load_specs[rid] = check.spec
            return check.result
        state = "TIMEOUT"
        if now < self._deadlines[rid]:
            if check.future is None:
                if now >= check.next_poll:
                    check.future = self._pool.submit(self._status, check.keys)
                return None, False
            if not check.future.done():
                return None, False
            try:
                state = check.future.result()
            except Exception:
                logger.warning("Prefetch status unavailable; using worker load", exc_info=True)
                state = "FALLBACK"
            check.future = None
            if state == "STALE":
                self._drop(rid)
                return None, False
            if state == "PENDING":
                check.next_poll = now + self._interval
                return None, False
            if state != "READY":
                # A post-submit BYPASS must never resubmit or invalidate the prefix.
                state = "FALLBACK"
        logger.info(
            "SSD admission rid=%s state=%s keys=%d waited=%.4f",
            rid,
            state,
            len(check.keys),
            now + self._budget - self._deadlines[rid],
        )
        if check.future is not None:
            check.future.cancel()
        check.admitted = True
        self.load_specs[rid] = check.spec
        return check.result

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        result = super().update_state_after_alloc(request, blocks, num_external_tokens)
        self._finish(request.request_id)
        return result

    def _finish(self, rid):
        self._drop(rid)
        self._deadlines.pop(rid, None)

    def request_finished(self, request, block_ids):
        self._finish(request.request_id)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(self, request, block_ids):
        self._finish(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def stop_prefetch(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._checks.clear()
        self._bounds.clear()
        self._deadlines.clear()
