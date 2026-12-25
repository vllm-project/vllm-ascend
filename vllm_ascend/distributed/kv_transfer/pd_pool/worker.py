# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD completion and compact tails over the common pool executor."""

from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import block_hash_to_str
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_block_digest
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases, pin


class PoolPDWorker:
    def __init__(self, pool, *, background_receive=False, extra_config=None):
        self.pool = pool
        self.transfer = pool.shared_pool
        if self.transfer is None:
            raise ValueError("Pool PD requires the shared Store format")
        extra = extra_config or {}
        self._write_group = extra.get("producer_save_layers", 1)
        if type(self._write_group) is not int or not 1 <= self._write_group <= 64:
            raise ValueError("producer_save_layers must be an integer in [1, 64]")
        self._use_bulk = extra.get("producer_fused_precopy", False)
        if not isinstance(self._use_bulk, bool):
            raise ValueError("producer_fused_precopy must be a boolean")
        self._enable_overlap = extra.get("producer_prefix_overlap", False)
        if not isinstance(self._enable_overlap, bool):
            raise ValueError("producer_prefix_overlap must be a boolean")
        if self._enable_overlap and pool.vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("producer_prefix_overlap requires pipeline_parallel_size=1")
        self._publisher = None
        self._pending_prefix = None
        self._output_fence = None
        self._protected_reqs = frozenset()
        self._overlap_prefix = False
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
            divisor = shards if writing else max(self.pool.tp_size, shards)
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
        for gid, layout, draft in self.transfer.prefix_layouts(request.store_tp):
            rotate = (
                writing and getattr(self.transfer, "_balance_mla_writes", False) and self.transfer._rotate_mla(layout)
            )
            if writing and layout.replicated and layout.writer_rank != 0 and not rotate:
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
                    if rotate and not self.transfer.owns_mla_digest(layout, digest):
                        continue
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
                if rotate and not self.transfer.owns_mla_digest(
                    layout, layout.partial_digest(request.prompt_digest, remainder)
                ):
                    continue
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
        if self._pending_prefix is not None:
            rid, _, previous = self._pending_prefix
            # Keep the old queue logically separate only for a sole continuation.
            # Any new full work, another request, a restore, or a cancellation
            # first resolves the last prefix. Keep at most one prior step.
            if (
                previous.done()
                or len(metadata.tails) != 1
                or metadata.tails[0].request_id != rid
                or metadata.pool.requests
                or metadata.receives
                or metadata.releases
            ):
                self._join_prefix()
        # A restore can fill checkpoint pages progressively. In that case the
        # original demand-load ordering and per-layer pre-copy must be preserved.
        write_only = (
            (self._write_group > 1 or self._use_bulk or self._enable_overlap)
            and self.pool.kv_role == "kv_producer"
            and self.transfer.layerwise
            and not metadata.receives
            and not metadata.releases
            and not any(r.load_spec is not None and r.load_spec.can_load for r in metadata.pool.requests)
        )
        self.transfer._group_size = self._write_group if write_only else 1
        self.transfer._bulk_precopy = self._use_bulk and write_only
        self._overlap_prefix = (
            self._enable_overlap
            and write_only
            and len(metadata.tails) <= 1
            and len(metadata.pool.requests) == 1
            and not torch.npu.is_current_stream_capturing()
        )
        self.transfer._read_done = {} if self._overlap_prefix else None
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
                if self._pending_prefix is not None and any(p.key in self._pending_prefix[1] for p in plans):
                    self._join_prefix()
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
        if plans:
            addresses, sizes = [], []
            for plan in plans:
                # PoolObject.ranges creates a bound PoolRange for each element of
                # an affine template. Bind only the integer addresses needed by
                # the SDK. Concrete partial or state ranges are already bound.
                parts = sorted(plan.segments, key=lambda part: part.offset)
                offset = 0
                for part in parts:
                    if part.offset != offset or part.size <= 0:
                        raise ValueError("PD key read requires a complete ordered object")
                    offset += part.size
                if offset != plan.size or not parts:
                    raise ValueError("PD key read does not cover the complete object")
                if plan.range_index is None:
                    addresses.append([part.address for part in parts])
                else:
                    addresses.append([part.address_at(plan.block_id) for part in parts])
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

    def _validate_handoff(self, request):
        if request.load_error:
            raise ValueError(request.load_error)
        if request.handoff_schema is not None:
            expected = self.transfer.describe_groups(request.store_tp)["handoff_schema"]
            if request.handoff_schema != expected:
                raise ValueError("Incompatible pool PD cache schema for producer Store TP")

    def _release_handoff(self, request):
        self._validate_handoff(request)
        if request.handoff_id:
            keys = self._plans(request, tail_only=False, writing=False, keys_only=True)
            self.handoff_releases.release(request, keys)

    def save_layer(self, name):
        if self._pending_prefix is not None and self._pending_prefix[2].done():
            # The old send queue is empty. Resume draining tail groups
            # immediately, while later layers of this step are still running.
            self._join_prefix()
        self.transfer.save_layer(name, self.tails)

    def _publish_prefix(self, sender, io, saves, tails, protections):
        # These sessions own their IO reference table and leases until the
        # native sender leaves. Do not mutate the worker's event map here.
        try:
            sender.drain()
            for _, session in saves:
                io.finish(session)
            for session in tails:
                io.finish(session)
            for request_id, keys, ttl_ms in protections:
                pin(io.backend, keys, ttl_ms)
                logger.info("Pool PD SOFT_PIN req=%s objects=%d ttl_s=%s", request_id, len(keys), ttl_ms / 1000)
            return [r.event_id for r, _ in saves if r.event_id is not None]
        finally:
            for _, session in saves:
                io.abort(session)
            for session in tails:
                io.abort(session)

    def _arm_prefix(self):
        t = self.transfer
        if not (
            self._overlap_prefix
            and len(self.tails) == len(self.handoff_requests) <= 1
            and not t.loads
            and len(t.saves) == 1
            and t.saves[0][1].plans
            and not t.io._pending_release
            and self._pending_prefix is None
        ):
            return False
        t._flush_save_group()
        t._drain_prefetch()
        if t._sender is None:
            return False
        saves = tuple(t.saves)
        tails = tuple(self.tails)
        if any(r.request_id == saves[0][0].req_id for r in self.handoff_requests):
            return False
        sessions = (saves[0][1], *tails)
        io = t.io
        keys = frozenset(plan.key for session in sessions for plan in session.plans)
        if set(io._references) != keys or any(count != 1 for count in io._references.values()):
            return False
        # Reject uncovered owners even if a future release changes bundling.
        if not t._read_done or any(
            part.owner not in t._read_done for session in sessions for p in session.plans for part in p.segments
        ):
            return False
        if self._publisher is None:
            self._publisher = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="prefix-tx", initializer=io.backend.set_device
            )
            # Surface any device initialization error before arming a wait.
            self._publisher.submit(lambda: None).result()
        next_io = copy(io)
        self._protected_reqs = frozenset([saves[0][0].req_id] + [r.request_id for r in self.handoff_requests])
        next_io._references = {}
        next_io._pending_release = set()
        # Resolve immutable protection keys on the model thread. The publisher
        # never reads state from a subsequent prepare() or calls back into it.
        protections = tuple(
            (
                request.request_id,
                self._plans(request, tail_only=False, writing=True, keys_only=True),
                int(request.handoff_ttl_s * 1000),
            )
            for request in self.handoff_requests
        )
        future = self._publisher.submit(self._publish_prefix, t._sender, io, saves, tails, protections)
        self.tails = []
        self.handoff_requests = []
        t.io = next_io
        t.saves = []
        t.step = None
        t._executing_owner = None
        t._hold_for_prefix = []
        t._guarded_reads = (future, t._read_done)
        t._read_done = None
        self._pending_prefix = (saves[0][0].req_id, keys, future)
        self._output_fence = future
        return True

    def _join_prefix(self, *, abort=False):
        if self._pending_prefix is None:
            return
        _, _, future = self._pending_prefix
        t = self.transfer
        pending = t._hold_for_prefix
        t._hold_for_prefix = None
        self._pending_prefix = None
        t._guarded_reads = None
        self._protected_reqs = frozenset()
        for event_id in future.result():
            t.completed_events[event_id] = 1
        if not abort:
            for task in pending:
                t._sender.raise_if_failed()
                t._sender.add_request(task)
            t._sender.raise_if_failed()

    def before_block_reuse(self, scheduler_output):
        if self._pending_prefix is None:
            return
        cache = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if (
            getattr(scheduler_output, "preempted_req_ids", None)
            or getattr(cache, "resumed_req_ids", None)
            or self._protected_reqs.intersection(scheduler_output.finished_req_ids)
            or not scheduler_output.total_num_scheduled_tokens
        ):
            self._join_prefix()

    def bind_prefix_output(self, output):
        future, self._output_fence = self._output_fence, None
        if future is None:
            return
        # Never return an output before publication succeeds on that rank.
        # The layer guards separately protect the source pages.
        if not hasattr(output, "take_kv_transfer_results"):
            future.result()
            return
        previous = output.take_kv_transfer_results

        def finish(result):
            future.result()
            if previous is not None:
                previous(result)

        output.take_kv_transfer_results = finish

    def finish(self):
        try:
            if self._arm_prefix():
                return
            self._join_prefix()
        except Exception:
            try:
                self.abort()
            finally:
                self.transfer.abort_step()
            raise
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
            self._join_prefix(abort=True)
        except Exception as error:
            errors.append(error)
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
            if self._publisher is not None:
                self._publisher.shutdown(wait=True)
            self.pool.shutdown()
