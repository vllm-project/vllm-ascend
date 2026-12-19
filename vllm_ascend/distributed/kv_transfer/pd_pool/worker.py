# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD completion and compact tails over the common pool executor."""

from concurrent.futures import Future, ThreadPoolExecutor

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import block_hash_to_str
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases, pin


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
            # A D rank reads just its own sequence shard. For each key
            # count only replicas of that shard, including local hits.
            common = getattr(layout, "common_dcp_size", 1)
            if writing:
                divisor = shards * common
            else:
                readers = self.pool.tp_size // getattr(layout, "dcp_size", 1)
                divisor = max(readers, shards) * common
            store_tp = self.handoff_store_tp if request.store_tp is None else request.store_tp
            plans.extend(list(keys) * (store_tp // divisor))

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
        layouts = (
            self.transfer.prefix_layouts(request.store_tp)
            if request.producer_pages is None
            else self.transfer.pd_layouts(
                request.store_tp, request.producer_pages, request.producer_hash_size, request.producer_dcp
            )
        )
        for gid, layout, draft in layouts:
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
            unhashed = None
            first = 0 if keys_only else request.local_tokens // layout.chunk_size
            if not writing and not keys_only and request.unhashed_block_ids is not None:
                # Attention groups can have different local hit lengths.
                unhashed = set(request.unhashed_block_ids[gid])
                first = 0
            needs_tail = keys_only or writing or receive_end > complete * layout.chunk_size
            scatter = not writing and request.producer_pages is not None and layout.requires_scatter
            pages = self._attention_pages(
                request, layout, draft, first, complete, remainder if needs_tail else 0, tail_only
            )
            for index, length, digest in pages:
                full = length == layout.chunk_size
                start = index * layout.chunk_size
                if keys_only and scatter and (layout.store_dcp_size > 1 or layout.dcp_size > 1):
                    plans.extend(
                        layout.remapped_keys(digest, length, self.pool.tp_rank, self.pool.tp_size, request.store_tp)
                    )
                elif keys_only:
                    add_keys(layout, layout.object_keys(digest) if full else layout.partial_keys(digest, length))
                elif scatter:
                    plans.extend(
                        layout.restore_pages(start, length, digest, blocks, unhashed, request.local_tokens, receive_end)
                    )
                elif full:
                    block_id = blocks[index]
                    if block_id <= 0:
                        raise ValueError("PD cannot restore a null full-attention block")
                    if unhashed is None or block_id in unhashed:
                        plans.extend(layout.objects(start, block_id, digest))
                else:
                    if index >= len(blocks) or blocks[index] <= 0:
                        raise ValueError("PD tail has no allocated block")
                    if unhashed is not None and blocks[index] not in unhashed:
                        raise ValueError("PD tail requires a private destination block")
                    plans.extend(layout.partial_objects(start, blocks[index], digest, length))
        return tuple(plans)

    @staticmethod
    def _attention_pages(request, layout, draft, first, complete, remainder, tail_only):
        """Use the same P object identities for publication, restore and release."""
        size = layout.chunk_size
        # Ordinary publication owns every reusable target page.
        if tail_only and not draft:
            first = max(first, len(request.block_hashes) * layout.hash_block_size // size)
        for index in range(first, complete):
            end = (index + 1) * size
            slot = end // layout.hash_block_size - 1
            if draft:
                digest = draft_block_digest(request.block_hashes, slot, request.draft_key_suffixes)
                if digest is None:
                    digest = f"pd_mtp_{end}_{request.prompt_digest}"
                elif tail_only:
                    continue
            elif slot >= len(request.block_hashes):
                # A full terminal page can still lack Core's lookahead token.
                if end != (request.cache_tokens or request.prompt_tokens):
                    raise ValueError("Missing pool PD prefix hash")
                digest = f"pd_full_{end}_{request.prompt_digest}"
            else:
                digest = block_hash_to_str(request.block_hashes[slot])
            yield index, size, digest
        if remainder:
            yield complete, remainder, request.prompt_digest

    def _protect_handoffs(self):
        if not self.handoff_requests:
            return
        for request in self.handoff_requests:
            ttl_ms = int(request.handoff_ttl_s * 1000)
            keys = self._plans(request, tail_only=False, writing=True, keys_only=True)
            pin(self.transfer.io.backend, keys, ttl_ms)
            logger.info(
                "Pool PD SOFT_PIN req=%s objects=%d ttl_s=%s", request.request_id, len(keys), request.handoff_ttl_s
            )

    def prepare(self, metadata):
        self.handoff_requests = [r for r in metadata.tails if r.handoff_ttl_s]
        if self.tails:
            raise RuntimeError("Previous PD tail saves have not drained")
        self.transfer.prepare_step(metadata.pool, skip_unallocated=True)
        seen: set[str] = set()
        try:
            for request in metadata.tails:
                plans = tuple(
                    plan for plan in self._plans(request, tail_only=True, writing=True) if plan.key not in seen
                )
                session = self.transfer.io.begin(plans, writing=True)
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
            try:
                self._release_handoff(request)
            except Exception:
                logger.exception("Pool PD release failed for %s; leaving cleanup to TTL", request.request_id)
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
        self._validate_handoff(request)
        plans = self._plans(request, tail_only=False, writing=False)
        whole, partial = [], []
        for plan in plans:
            if request.producer_pages is not None and sum(part.size for part in plan.segments) < plan.size:
                partial.append(plan)
            else:
                whole.append(plan)
        if partial:
            # Keyed GET cannot omit bytes from the middle of an object. Use
            # offset reads for DCP stripes and partial hits. Keep background
            # receive sessions separate from ordinary layerwise I/O.
            io = MemcacheStoreLayoutIO(self.transfer.io.backend, self.transfer.io.lease_ttl_ms)
            session = io.begin(partial, writing=False)
            try:
                io.copy(session)
                io.finish(session)
            finally:
                io.abort(session)
        if whole:
            addresses, sizes = [], []
            for plan in whole:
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
            results = self.transfer.io.backend.get([plan.key for plan in whole], addresses, sizes)
            if results is None or len(results) != len(whole) or any(results):
                raise RuntimeError(f"MemCache PD key read failed: {results}")
        self._release_handoff(request)
        logger.info(
            "Pool PD GET req=%s cache_tokens=%s objects=%d bytes=%d",
            request.request_id,
            request.cache_tokens,
            len(plans),
            sum(plan.size for plan in whole) + sum(part.size for plan in partial for part in plan.segments),
        )

    def _validate_handoff(self, request):
        if request.load_error:
            raise ValueError(request.load_error)
        if request.handoff_schema is not None:
            expected = self.transfer.describe_groups(
                request.store_tp,
                pages=request.producer_pages,
                hash_size=request.producer_hash_size,
                dcp_layouts=request.producer_dcp,
            )["handoff_schema"]
            if request.handoff_schema != expected:
                raise ValueError("Incompatible pool PD cache schema for producer Store TP")

    def _release_handoff(self, request):
        self._validate_handoff(request)
        if request.handoff_id:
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
