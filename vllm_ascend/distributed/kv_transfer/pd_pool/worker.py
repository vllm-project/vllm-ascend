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
    MemcacheStoreLayoutIO,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import acknowledge_handoff
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDWorkerMetadata

_HANDOFF_LEASE_GRACE_S = 30.0


class PoolPDWorker:
    def __init__(self, pool, *, background_receive=False):
        self.pool = pool
        self.transfer = pool.shared_pool
        if self.transfer is None:
            raise ValueError("Pool PD requires the shared Store format")
        self.tails = []
        self.handoff_requests = []
        self.handoff_holds = []
        self.handoff_protection = None
        self.handoff_store_tp = 0
        self.handoff_result = None
        self.pending_handoff_result = None
        self.results = KVConnectorTransferResults()
        self.receives: dict[str, Future[None]] = {}
        self.receiver = None
        self.read_io = self.transfer.io
        if background_receive:
            # The step thread can publish decode blocks while D restores another
            # request. Do not borrow a local writer's lease for a remote read.
            io = self.transfer.io
            self.read_io = MemcacheStoreLayoutIO(io.backend, io.lease_ttl_ms, io.max_segments)
            self.receiver = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pool-pd-rx", initializer=io.backend.set_device
            )

    def _plans(self, request, *, tail_only, writing, keys_only=False):
        plans = []
        # Async receive reserves only the remotely computed prompt prefix.
        # The final prompt token is recomputed locally; if it is alone in a
        # new block, that block has not been allocated at receive time.
        receive_end = max(0, request.prompt_tokens - 1)
        cache_end = request.prompt_tokens if request.cache_tokens is None else request.cache_tokens
        if not writing and request.local_tokens >= receive_end:
            return ()
        for gid, layout in self.transfer.request_state_layouts():
            if writing and layout.writer_rank != 0:
                continue
            blocks = request.block_ids[gid]
            if len(blocks) != 1:
                raise ValueError("PD circular state requires exactly one block per request")
            if keys_only:
                plans.append(layout.snapshot_key(blocks[0], request.prompt_digest, cache_end))
            else:
                plans.extend(layout.snapshot(blocks[0], request.prompt_digest, cache_end))
        for gid, layout, draft in self.transfer.prefix_layouts():
            if writing and layout.replicated and layout.writer_rank != 0:
                continue
            complete, remainder = divmod(cache_end, layout.chunk_size)
            blocks = request.block_ids[gid]
            if layout.state:
                index = (cache_end - 1) // layout.block_size
                if index >= len(blocks) or blocks[index] <= 0:
                    raise ValueError("PD recurrent state has no allocated checkpoint")
                # PD snapshots use the exact stateful P boundary, including
                # non-aligned request tails. They are not ordinary checkpoints.
                digest = f"pd_state_{cache_end}_{request.prompt_digest}"
                plans.extend(layout.object_keys(digest) if keys_only else layout.objects(0, blocks[index], digest))
                continue
            first = request.local_tokens // layout.chunk_size
            unhashed = None
            if not writing and request.unhashed_block_ids is not None:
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
                        if not 0 <= hash_index < len(request.block_hashes):
                            raise ValueError("PD cannot restore a block with missing prefix hash")
                        digest = block_hash_to_str(request.block_hashes[hash_index])
                    block_id = blocks[index]
                    if block_id <= 0:
                        raise ValueError("PD cannot restore a null full-attention block")
                    if unhashed is not None and block_id not in unhashed:
                        continue
                    plans.extend(
                        layout.object_keys(digest)
                        if keys_only
                        else layout.objects(index * layout.chunk_size, block_id, digest)
                    )
            needs_tail = writing or receive_end > complete * layout.chunk_size
            if remainder and needs_tail and request.local_tokens < request.prompt_tokens:
                if complete >= len(blocks) or blocks[complete] <= 0:
                    raise ValueError("PD tail has no allocated block")
                if unhashed is not None and blocks[complete] not in unhashed:
                    raise ValueError("PD tail requires a private destination block")
                if keys_only:
                    plans.extend(layout.object_keys(layout.partial_digest(request.prompt_digest, remainder)))
                else:
                    plans.extend(
                        layout.partial_objects(
                            complete * layout.chunk_size, blocks[complete], request.prompt_digest, remainder
                        )
                    )
        return tuple(plans)

    def _reap_handoffs(self, *, all_holds=False):
        remaining = []
        for expiry, keys in self.handoff_holds:
            if all_holds or time.monotonic() >= expiry:
                self.transfer.io.release_keys(keys)
            else:
                remaining.append((expiry, keys))
        self.handoff_holds = remaining

    def _protect_handoffs(self):
        for request in self.handoff_requests:
            if request.request_id in self.handoff_result.failed_handoffs:
                continue
            deadline = time.monotonic() + request.handoff_ttl_s
            ttl_ms = int((request.handoff_ttl_s + _HANDOFF_LEASE_GRACE_S) * 1000)
            keys = self._plans(request, tail_only=False, writing=True, keys_only=True)
            try:
                if self.handoff_protection is not None and request.handoff_id:
                    self.handoff_protection.protect(request.handoff_id, keys, deadline, ttl_ms)
                else:
                    self.transfer.io.hold_keys(keys, ttl_ms)
            except Exception:
                # An SDK error on one handoff must not suppress its healthy siblings.
                self.handoff_result.failed_handoffs.add(request.request_id)
                logger.exception("Pool PD handoff lease acquisition failed req=%s", request.request_id)
                continue
            if self.handoff_protection is None or not request.handoff_id:
                self.handoff_holds.append((deadline, keys))
            if time.monotonic() >= deadline:
                self.handoff_result.failed_handoffs.add(request.request_id)
                logger.warning("Pool PD handoff expired during acquisition req=%s", request.request_id)
                continue
            self.handoff_result.ready_ranks[request.request_id] = 1 << self.pool.tp_rank
            logger.info("Pool PD HOLD req=%s objects=%d ttl_s=%s", request.request_id, len(keys), request.handoff_ttl_s)

    def prepare(self, metadata):
        self._reap_handoffs()
        self.handoff_requests = [r for r in metadata.tails if r.handoff_ttl_s]
        # MRV2 with a drafter collects connector output before finalize_step.
        # The runner serializes it only after the deferred publication finishes.
        self.handoff_result = PoolPDWorkerMetadata() if self.handoff_requests else None
        self.pending_handoff_result = self.handoff_result
        if self.tails:
            raise RuntimeError("Previous PD tail saves have not drained")
        seen = set()
        try:
            self.transfer.prepare_step(metadata.pool, skip_unallocated=True)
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
        session = self.read_io.begin(plans, writing=False)
        try:
            self.read_io.copy(session)
            self.read_io.finish(session)
        finally:
            self.read_io.abort(session)
        if request.handoff_id:
            acknowledge_handoff(
                self.read_io.backend,
                request.handoff_id,
                self.pool.tp_rank,
                self.pool.tp_size,
                self.handoff_store_tp,
            )
        logger.info(
            "Pool PD GET req=%s cache_tokens=%s objects=%d bytes=%d",
            request.request_id,
            request.cache_tokens,
            len(plans),
            sum(plan.size for plan in plans),
        )

    def build_connector_worker_meta(self) -> PoolPDWorkerMetadata | None:
        pool_meta = self.pool.build_connector_worker_meta()
        result = self.pending_handoff_result
        self.pending_handoff_result = None
        if pool_meta is not None:
            if result is None:
                return PoolPDWorkerMetadata(pool_meta.completed_events)
            result.completed_events = pool_meta.completed_events
        return result

    def wait_for_layer_load(self, name) -> bool:
        """Restore a layer and report whether deferred state copying is needed."""
        if not self.transfer.layerwise:
            return False
        self.transfer.load_layer(name)
        return True

    def save_layer(self, name):
        if self.transfer.layerwise:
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
            if self.handoff_protection is not None:
                self.handoff_protection.close()
            self._reap_handoffs(all_holds=True)
        finally:
            self.pool.shutdown()
