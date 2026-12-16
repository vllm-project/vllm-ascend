# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD completion and compact tails over the common pool executor."""

from concurrent.futures import Future, ThreadPoolExecutor

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import block_hash_to_str
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases, handoff_reference_count, pin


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
        parallel_worker = getattr(self.transfer, "worker", self.pool)
        pcp_size = getattr(parallel_worker, "pcp_size", 1)
        if not writing and keys_only and getattr(parallel_worker, "pcp_rank", 0) != 0:
            return ()

        def add_keys(layout, keys):
            shards = getattr(layout, "store_tp", 1)
            store_tp = self.handoff_store_tp if request.store_tp is None else request.store_tp
            if writing and pcp_size > 1:
                # Pin exactly the objects owned by this replica, including
                # existing pool hits. Data-write deduplication is insufficient:
                # each new handoff still needs its own references.
                keys = tuple(key for key in keys if self.transfer.owns_write(layout, key))
            shares = handoff_reference_count(
                # State objects partition TP x PCP heads, rather than the
                # physical TP used by attention. Each state object gets one
                # share; D releases exactly the finer shards it consumes.
                shards if getattr(layout, "pcp_head_sharded", False) else store_tp,
                shards,
                consumer_tp=None if writing else parallel_worker.tp_size,
            )
            plans.extend(list(keys) * shares)

        def add_objects(layout, objects):
            plans.extend(self.transfer.write_objects(layout, objects) if writing else objects)

        # Async receive reserves only the remotely computed prompt prefix.
        # The final prompt token is recomputed locally; if it is alone in a
        # new block, that block has not been allocated at receive time.
        receive_end = max(0, request.prompt_tokens - 1)
        cache_end = request.prompt_tokens if request.cache_tokens is None else request.cache_tokens
        if not writing and not keys_only and request.local_tokens >= receive_end:
            return ()
        for gid, layout in self.transfer.request_state_layouts():
            if writing and pcp_size == 1 and layout.writer_rank != 0:
                continue
            blocks = request.block_ids[gid]
            if not keys_only and len(blocks) != 1:
                raise ValueError("PD circular state requires exactly one block per request")
            if keys_only:
                add_keys(layout, (layout.snapshot_key(None, request.prompt_digest, cache_end),))
            else:
                add_objects(layout, layout.snapshot(blocks[0], request.prompt_digest, cache_end))
        for gid, layout, draft in self.transfer.prefix_layouts(request.store_tp):
            if not writing and getattr(layout, "pcp_head_sharded", False):
                layout = self.transfer.state_layout_for_source(layout, request.producer_parallel)
            if writing and pcp_size == 1 and layout.replicated and layout.writer_rank != 0:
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
                    if not writing and pcp_size > 1 and getattr(layout, "pcp_head_sharded", False):
                        # After ALL D workers finish, PCP0 releases the union
                        # of the PCP head slices belonging to this TP rank.
                        # This preserves the producer's existing one-pin per
                        # head object budget without guessing D's topology.
                        first = parallel_worker.tp_rank * layout.store_tp // parallel_worker.tp_size
                        last = (parallel_worker.tp_rank + 1) * layout.store_tp // parallel_worker.tp_size
                        add_keys(layout, tuple(layout.key(shard, digest) for shard in range(first, last)))
                    else:
                        add_keys(layout, layout.object_keys(digest))
                else:
                    add_objects(layout, layout.objects(0, blocks[index], digest))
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
                        add_objects(layout, layout.objects(index * layout.chunk_size, block_id, digest))
            needs_tail = keys_only or writing or receive_end > complete * layout.chunk_size
            if remainder and needs_tail and (keys_only or request.local_tokens < request.prompt_tokens):
                if not keys_only and (complete >= len(blocks) or blocks[complete] <= 0):
                    raise ValueError("PD tail has no allocated block")
                if unhashed is not None and blocks[complete] not in unhashed:
                    raise ValueError("PD tail requires a private destination block")
                if keys_only:
                    keys = (
                        layout.partial_object_keys(request.prompt_digest, remainder)
                        if hasattr(layout, "partial_object_keys")
                        else layout.object_keys(layout.partial_digest(request.prompt_digest, remainder))
                    )
                    add_keys(layout, keys)
                else:
                    add_objects(
                        layout,
                        layout.partial_objects(
                            complete * layout.chunk_size, blocks[complete], request.prompt_digest, remainder
                        ),
                    )
        return tuple(plans)

    def _protect_handoffs(self):
        if not self.handoff_requests:
            return
        for request in self.handoff_requests:
            ttl_ms = int(request.handoff_ttl_s * 1000)
            keys = self._plans(request, tail_only=False, writing=True, keys_only=True)
            # Full-prefix saves may have skipped an allocation failure. Check
            # this replica's entire handoff, including earlier chunks and hits,
            # before relying on soft pins (currently mocked by MemCache).
            unique_keys = list(dict.fromkeys(keys))
            if unique_keys and not all(self.transfer.io.batch_is_exist(unique_keys)):
                raise RuntimeError(f"Pool PD handoff contains unreadable objects: req={request.request_id}")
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
                self._release_handoff(request, completed=True)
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
        if plans:
            self._read_objects(plans)
        self._release_handoff(request)
        logger.info(
            "Pool PD GET req=%s cache_tokens=%s objects=%d bytes=%d",
            request.request_id,
            request.cache_tokens,
            len(plans),
            sum(part.size for plan in plans for part in plan.ranges),
        )

    def _validate_handoff(self, request):
        if request.load_error:
            raise ValueError(request.load_error)
        if request.handoff_schema is not None:
            expected = self.transfer.describe_groups(request.store_tp)["handoff_schema"]
            if request.handoff_schema != expected:
                raise ValueError("Incompatible pool PD cache schema for producer Store TP")

    @staticmethod
    def _ordered_ranges(plan):
        """Whole GET needs contiguous coverage. Leased slices may leave gaps."""
        parts = sorted(plan.ranges, key=lambda part: part.offset)
        offset = 0
        for part in parts:
            if (
                part.size <= 0
                or part.offset < offset
                or part.offset + part.size > plan.size
                or (not plan.partial_read and part.offset != offset)
            ):
                raise ValueError("PD key read requires a complete ordered object")
            offset = part.offset + part.size
        if not parts or (not plan.partial_read and offset != plan.size):
            raise ValueError("PD key read does not cover the complete object")
        return parts

    def _read_objects(self, plans):
        addresses, sizes, whole, sliced = [], [], [], []
        for plan in plans:
            parts = self._ordered_ranges(plan)
            if plan.partial_read:
                sliced.append(plan)
                continue
            whole.append(plan)
            addresses.append([part.address for part in parts])
            sizes.append([part.size for part in parts])
        # The SDK owns read protection and completes the native copies before
        # returning. Only then can this consumer drop its handoff references.
        if whole:
            results = self.transfer.io.backend.get([plan.key for plan in whole], addresses, sizes)
            if results is None or len(results) != len(whole) or any(results):
                raise RuntimeError(f"MemCache PD key read failed: {results}")
        if sliced:
            session = self.transfer.io.begin(sliced, writing=False)
            try:
                self.transfer.io.copy(session)
                self.transfer.io.finish(session)
            finally:
                self.transfer.io.abort(session)

    def _release_handoff(self, request, *, completed=False):
        parallel = getattr(self.transfer, "worker", self.pool)
        if getattr(parallel, "pcp_size", 1) > 1 and not completed:
            # The scheduler sends a release only after Core has aggregated
            # finished_recving from the entire TP x PCP world, including
            # failed/cancelled receives whose native accesses have drained.
            return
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
