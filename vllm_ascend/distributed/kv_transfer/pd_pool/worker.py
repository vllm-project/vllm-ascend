# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD completion and compact tails over the common pool executor."""

import time
from concurrent.futures import Future, ThreadPoolExecutor

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import block_hash_to_str
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import (
    MemCacheAllocationError,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases, pin
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDWorkerMetadata

_HANDOFF_PIN_GRACE_S = 30.0


class PoolPDWorker:
    def __init__(self, pool, *, background_receive=False):
        self.pool = pool
        self.transfer = pool.shared_pool
        if self.transfer is None:
            raise ValueError("Pool PD requires the shared Store format")
        self.tails = []
        self.handoff_requests = []
        self.handoff_releases = HandoffReleases(self.transfer.io.backend)
        self.handoff_store_tp = 0
        self.handoff_result = None
        self.pending_handoff_result = None
        self.results = KVConnectorTransferResults()
        self.receives: dict[str, Future[None]] = {}
        self.receiver = None
        if background_receive:
            io = self.transfer.io
            self.receiver = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pool-pd-rx", initializer=io.backend.set_device
            )

    def _plans(self, request, *, tail_only, writing, keys_only=False):
        plans = []

        def add_keys(layout, keys):
            shards = getattr(layout, "store_tp", 1)
            divisor = shards if writing else max(self.pool.tp_size, shards)
            plans.extend(list(keys) * (self.handoff_store_tp // divisor))

        # Async receive reserves only the remotely computed prompt prefix.
        # The final prompt token is recomputed locally; if it is alone in a
        # new block, that block has not been allocated at receive time.
        receive_end = max(0, request.prompt_tokens - 1)
        cache_end = request.prompt_tokens if request.cache_tokens is None else request.cache_tokens
        if not writing and not keys_only and request.local_tokens >= receive_end:
            return ()
        for gid, layout in self.transfer.request_state_layouts():
            if writing and layout.writer_rank != 0:
                continue
            blocks = request.block_ids[gid]
            if not keys_only and len(blocks) != 1:
                raise ValueError("PD circular state requires exactly one block per request")
            if keys_only:
                add_keys(layout, (layout.snapshot_key(None, request.prompt_digest, cache_end),))
            else:
                plans.extend(layout.snapshot(blocks[0], request.prompt_digest, cache_end))
        for gid, layout, draft in self.transfer.prefix_layouts():
            if writing and layout.replicated and layout.writer_rank != 0:
                continue
            complete, remainder = divmod(cache_end, layout.chunk_size)
            blocks = request.block_ids[gid]
            if layout.state:
                index = (cache_end - 1) // layout.block_size
                if not keys_only and (index >= len(blocks) or blocks[index] <= 0):
                    raise ValueError("PD recurrent state has no allocated checkpoint")
                # PD snapshots use the exact stateful P boundary, including
                # non-aligned request tails. They are not ordinary checkpoints.
                digest = f"pd_state_{cache_end}_{request.prompt_digest}"
                if keys_only:
                    add_keys(layout, layout.object_keys(digest))
                else:
                    plans.extend(layout.objects(0, blocks[index], digest))
                continue
            first = 0 if keys_only else request.local_tokens // layout.chunk_size
            unhashed = None
            if not writing and not keys_only and request.unhashed_block_ids is not None:
                # The scheduler reports the deepest attention hit. A different
                # group may have missed part of that prefix, so decide which
                # blocks to restore from each group's actual allocation.
                unhashed = set(request.unhashed_block_ids[gid])
                first = 0
            if not tail_only or draft:
                for index in range(first, complete):
                    end = (index + 1) * layout.chunk_size
                    hash_index = end // layout.hash_block_size - 1
                    if draft:
                        digest = draft_block_digest(request.block_hashes, hash_index, request.draft_key_suffixes)
                        if digest is None:
                            digest = f"pd_mtp_{end}_{request.prompt_digest}"
                        elif tail_only:
                            # Ordinary prefix publication owns reusable draft blocks.
                            continue
                    else:
                        digest = block_hash_to_str(request.block_hashes[hash_index])
                    block_id = 1 if keys_only else blocks[index]
                    if block_id <= 0:
                        raise ValueError("PD cannot restore a null full-attention block")
                    if unhashed is not None and block_id not in unhashed:
                        continue
                    if keys_only:
                        add_keys(layout, layout.object_keys(digest))
                    else:
                        plans.extend(layout.objects(index * layout.chunk_size, block_id, digest))
            needs_tail = keys_only or writing or receive_end > complete * layout.chunk_size
            if remainder and needs_tail and (keys_only or request.local_tokens < request.prompt_tokens):
                if not keys_only and (complete >= len(blocks) or blocks[complete] <= 0):
                    raise ValueError("PD tail has no allocated block")
                if unhashed is not None and blocks[complete] not in unhashed:
                    raise ValueError("PD tail requires a private destination block")
                if keys_only:
                    add_keys(layout, layout.object_keys(layout.partial_digest(request.prompt_digest, remainder)))
                else:
                    plans.extend(
                        layout.partial_objects(
                            complete * layout.chunk_size, blocks[complete], request.prompt_digest, remainder
                        )
                    )
        return tuple(plans)

    def _protect_handoffs(self):
        for request in self.handoff_requests:
            if request.request_id in self.handoff_result.failed_handoffs:
                continue
            deadline = time.monotonic() + request.handoff_ttl_s
            ttl_ms = int((request.handoff_ttl_s + _HANDOFF_PIN_GRACE_S) * 1000)
            keys = self._plans(request, tail_only=False, writing=True, keys_only=True)
            try:
                pin(self.transfer.io.backend, keys, ttl_ms)
            except Exception:
                # An SDK error on one handoff must not suppress its healthy siblings.
                self.handoff_result.failed_handoffs.add(request.request_id)
                logger.exception("Pool PD handoff soft pin acquisition failed req=%s", request.request_id)
                continue
            if time.monotonic() >= deadline:
                self.handoff_result.failed_handoffs.add(request.request_id)
                logger.warning("Pool PD handoff expired during acquisition req=%s", request.request_id)
                continue
            self.handoff_result.ready_ranks[request.request_id] = 1 << self.pool.tp_rank
            logger.info(
                "Pool PD SOFT_PIN req=%s objects=%d ttl_s=%s", request.request_id, len(keys), request.handoff_ttl_s
            )

    def prepare(self, metadata):
        self.handoff_requests = [r for r in metadata.tails if r.handoff_ttl_s]
        # MRV2 with a drafter collects connector output before finalize_step.
        # The runner serializes it only after the deferred publication finishes.
        self.handoff_result = PoolPDWorkerMetadata() if self.handoff_requests else None
        self.pending_handoff_result = self.handoff_result
        if self.tails:
            raise RuntimeError("Previous PD tail saves have not drained")
        self.transfer.prepare_step(metadata.pool, skip_unallocated=True)
        seen = set()
        try:
            for request in metadata.tails:
                plans = tuple(
                    plan for plan in self._plans(request, tail_only=True, writing=True) if plan.key not in seen
                )
                try:
                    session = self.transfer.io.begin(plans, writing=True)
                except MemCacheAllocationError:
                    if not request.handoff_ttl_s:
                        raise
                    self.handoff_result.failed_handoffs.add(request.request_id)
                    logger.warning("Pool PD tail allocation failed req=%s", request.request_id)
                    continue
                seen.update(plan.key for plan in plans)
                self.tails.append(session)
        except Exception:
            try:
                self.abort()
            finally:
                self.transfer.abort_step()
            raise

    def start_load(self, metadata):
        self.transfer.start_load(metadata.pool)
        for request in metadata.releases:
            self._release_handoff(request)
        for request in metadata.receives:
            rid = request.request_id
            try:
                if self.receiver is not None:
                    if rid not in self.receives:
                        self.receives[rid] = self.receiver.submit(self._restore, request)
                    continue
                self._restore(request)
            except Exception:
                logger.exception("Pool PD receive failed for %s", rid)
                self.results.failed_recving.add(rid)
            self.results.finished_recving.add(rid)

    def _restore(self, request):
        if request.load_error:
            raise ValueError(request.load_error)
        plans = self._plans(request, tail_only=False, writing=False)
        if plans:
            addresses, sizes = [], []
            for plan in plans:
                parts = sorted(plan.ranges, key=lambda part: part.offset)
                offset = 0
                for part in parts:
                    if part.offset != offset or part.size <= 0:
                        raise ValueError("PD key read requires a complete ordered object")
                    offset += part.size
                if offset != plan.size or not parts:
                    raise ValueError("PD key read does not cover the complete object")
                addresses.append([part.address for part in parts])
                sizes.append([part.size for part in parts])
            # The SDK owns read protection and completes the native copies before
            # returning. Only then can this consumer drop its handoff references.
            results = self.transfer.io.backend.get([plan.key for plan in plans], addresses, sizes)
            if results is None or len(results) != len(plans) or any(results):
                raise RuntimeError(f"MemCache PD key read failed: {results}")
        self._release_handoff(request)
        logger.info(
            "Pool PD GET req=%s cache_tokens=%s objects=%d bytes=%d",
            request.request_id,
            request.cache_tokens,
            len(plans),
            sum(plan.size for plan in plans),
        )

    def _release_handoff(self, request):
        if request.handoff_id and request.handoff_deadline > time.time():
            keys = self._plans(request, tail_only=False, writing=False, keys_only=True)
            self.handoff_releases.release(request, keys)

    def save_layer(self, name):
        self.transfer.save_layer(name, self.tails)

    def finish(self):
        try:
            self.transfer.finish_step()
            if self.tails and not self.transfer.layerwise:
                event = torch.npu.Event()
                event.record()
                event.synchronize()
            for session in self.tails:
                if not self.transfer.layerwise:
                    self.transfer.io.copy(session)
                self.transfer.io.finish(session)
            self._protect_handoffs()
        finally:
            self.abort()

    def abort(self):
        errors = []
        try:
            self.transfer.drain_saves()
        except Exception as error:
            errors.append(error)
        for session in self.tails:
            try:
                self.transfer.io.abort(session)
            except Exception as error:
                errors.append(error)
        self.tails.clear()
        self.handoff_requests.clear()
        self.handoff_result = None
        if errors:
            raise RuntimeError("PD tail lease cleanup failed") from errors[0]

    def take_results(self, finished_req_ids=()):
        # Core pins WAITING_FOR_REMOTE_KVS destinations on cancellation.
        # A queued job can be cancelled immediately. An in-flight native
        # copy must return before this rank acknowledges its destination.
        for rid in finished_req_ids:
            if rid in self.receives:
                self.receives[rid].cancel()
        for rid, future in list(self.receives.items()):
            if not future.done():
                continue
            del self.receives[rid]
            if not future.cancelled():
                try:
                    future.result()
                except Exception:
                    logger.exception("Pool PD receive failed for %s", rid)
                    self.results.failed_recving.add(rid)
            self.results.finished_recving.add(rid)
        result, self.results = self.results, KVConnectorTransferResults()
        return result

    def shutdown(self):
        try:
            if self.receiver is not None:
                self.receiver.shutdown(wait=True, cancel_futures=True)
                self.receives.clear()
            self.abort()
        finally:
            self.pool.shutdown()
