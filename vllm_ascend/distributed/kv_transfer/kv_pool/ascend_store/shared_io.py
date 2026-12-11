# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MemCache object sessions shared by bulk and layerwise Store execution."""

import threading
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from heapq import merge

import numpy as np
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    StoreCapacityError,
    TransferCompletionUnknown,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import PoolObject, PoolRange, PoolRangeIndex


class MemCacheAllocationError(RuntimeError):
    """The native batch allocator returned a null GVA for an object."""


class MemCacheReadLeaseError(RuntimeError):
    """The SDK returned failures for individual read leases."""

    def __init__(self, statuses: set[int]):
        self.statuses = frozenset(statuses)
        super().__init__(f"MemCache read lease failed with statuses {sorted(statuses)}")


@dataclass
class StoreIOSession:
    plans: tuple[PoolObject, ...]
    gvas: tuple[int, ...]
    writing: bool
    completed: tuple[bytearray, ...] = ()
    completed_ranges: int = 0
    released: bool = False
    closed: bool = False
    ranges_by_owner: dict[str, list[tuple[int, int, PoolRange]]] | None = None
    layer_ranges: dict[frozenset[str], list[tuple[int, int, PoolRange]]] | None = None
    logical_read_segments: int = 0
    submitted_read_segments: int = 0


class MemcacheStoreLayoutIO:
    """Execute upstream object ranges without changing their keys or byte order.

    Calls are synchronous. A session retains a lease until all native copies
    return; lease lifetime is owned by the MemCache backend TTL.
    """

    def __init__(self, backend, lease_ttl_ms: int = 600000, max_segments: int = 1024):
        if lease_ttl_ms <= 0 or max_segments <= 0:
            raise ValueError("Positive lease duration and copy batch size are required")
        self.backend = backend
        self.lease_ttl_ms = lease_ttl_ms
        self.max_segments = max_segments
        # A batch can restore the same immutable object into several requests.
        # MemCache leases belong to the client/key, not to each local session.
        self._references: dict[str, int] = {}
        self._pending_release: set[str] = set()
        self._read_bases: tuple[int, ...] = ()
        self._read_ends: tuple[int, ...] = ()

    def set_coalesced_read_regions(self, regions):
        spans = sorted((base, base + size) for base, size in regions.items() if base > 0 and size > 0)
        self._read_bases = tuple(base for base, _ in spans)
        self._read_ends = tuple(end for _, end in spans)

    def _coalesced_read_vectors(self, session, batch):
        gvas, addresses = [], []
        sizes: list[int] = []
        previous_object = -1
        previous_owner = None
        previous_offset_end = previous_address_end = registered_end = 0
        for index, _, part in batch:
            address = part.address_at(session.plans[index].block_id)
            end = address + part.size
            if (
                index == previous_object
                and part.owner == previous_owner
                and part.offset == previous_offset_end
                and address == previous_address_end
                and end <= registered_end
            ):
                sizes[-1] += part.size
            else:
                region = bisect_right(self._read_bases, address) - 1
                registered_end = self._read_ends[region] if region >= 0 else 0
                gvas.append(session.gvas[index] + part.offset)
                addresses.append(address)
                sizes.append(part.size)
            previous_object, previous_owner = index, part.owner
            previous_offset_end, previous_address_end = part.offset + part.size, end
        return gvas, addresses, sizes

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        # Allocation alone is not a hit: only published objects are readable.
        values = self.backend.batch_is_readable(keys)
        if len(values) != len(keys):
            raise RuntimeError("MemCache returned an incomplete readability response")
        return [int(value) for value in values]

    def hold_keys(self, keys: Sequence[str], lease_ttl_ms: int) -> None:
        """Acquire every requested read lease or release the successful entries."""
        if not keys:
            return
        if len(set(keys)) != len(keys):
            raise ValueError("One acquisition must contain unique object keys")
        results = self.backend.batch_add_lease(list(keys), lease_ttl_ms)
        if results is not None and len(results) == len(keys) and all(result == 0 for result in results):
            return
        statuses = dict(zip(keys, results if results is not None else (), strict=False))
        try:
            if results is None or len(results) != len(keys):
                raise RuntimeError("MemCache returned an incomplete read lease response")
            failed = {status for status in statuses.values() if status != 0}
            if failed:
                raise MemCacheReadLeaseError(failed)
        except Exception:
            self.release_keys(tuple(key for key, status in statuses.items() if status == 0))
            raise

    def release_keys(self, keys: tuple[str, ...]) -> None:
        if not keys:
            return
        try:
            result = self.backend.batch_remove_lease(sorted(keys))
        except Exception:
            logger.exception(
                "Shared pool read lease cleanup failed for %d keys; backend TTL will reclaim them", len(keys)
            )
            return
        if result != 0:
            logger.error(
                "Shared pool lease cleanup returned %s for %d keys; backend TTL will reclaim leases", result, len(keys)
            )

    def begin(self, plans: Sequence[PoolObject], *, writing: bool) -> StoreIOSession:
        plans = tuple(plans)
        keys = [plan.key for plan in plans]
        if len(set(keys)) != len(keys):
            raise ValueError("One session must contain unique object keys")
        if writing:
            exists = self.batch_is_exist(keys)
            plans = tuple(plan for plan, hit in zip(plans, exists, strict=True) if not hit)
            keys = [plan.key for plan in plans]
        if any(key in self._pending_release for key in keys):
            raise RuntimeError("Previous MemCache lease cleanup must succeed before reuse")
        if writing and any(key in self._references for key in keys):
            raise RuntimeError("An unpublished object already has an active local writer")
        fresh = [key for key in keys if key not in self._references]
        if not writing:
            self.hold_keys(fresh, self.lease_ttl_ms)
        for key in keys:
            self._references[key] = self._references.get(key, 0) + 1
        session = StoreIOSession(plans, (), writing)
        try:
            if writing:
                gvas = self.backend.batch_alloc(keys, [plan.size for plan in plans], self.lease_ttl_ms) if keys else []
            else:
                gvas = []
            if not writing and keys:
                infos = self.backend.batch_get_key_info(keys, for_load=True)
                if len(infos) != len(plans) or any(
                    info is None or info.size() != plan.size for info, plan in zip(infos, plans, strict=True)
                ):
                    raise RuntimeError("MemCache object size differs from the local StoreLayout")
                gvas = [info.gva_list()[0] for info in infos]
            if writing and len(gvas) == len(plans) and any(int(gva) == 0 for gva in gvas):
                raise MemCacheAllocationError("MemCache could not allocate all requested objects")
            if len(gvas) != len(plans) or any(not 0 < int(gva) < (1 << 64) - 1 for gva in gvas):
                raise RuntimeError("MemCache allocation/read lease failed")
            session.gvas = tuple(int(gva) for gva in gvas)
            session.completed = tuple(bytearray(len(plan.segments)) for plan in plans)
            return session
        except Exception as error:
            try:
                self.abort(session)
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise

    def prepare_layer_reads(self, session: StoreIOSession, bundles: tuple[frozenset[str], ...]) -> None:
        by_owner = {owner: bundle for bundle in bundles for owner in bundle}
        layer_ranges: dict[frozenset[str], list[tuple[int, int, PoolRange]]] = {bundle: [] for bundle in bundles}
        for object_index, plan in enumerate(session.plans):
            segments = plan.segments
            index = plan.range_index or PoolRangeIndex.from_owners(part.owner for part in segments)
            for owner, positions in index.by_owner.items():
                if (bundle := by_owner.get(owner)) is not None:
                    layer_ranges[bundle].extend((object_index, pos, segments[pos]) for pos in positions)
        for bundle, ranges in layer_ranges.items():
            if len(bundle) > 1:
                ranges.sort()
        session.layer_ranges = layer_ranges

    def _pending_ranges(
        self, session: StoreIOSession, layers: set[str] | frozenset[str] | None
    ) -> list[tuple[int, int, PoolRange]]:
        if session.closed or session.released:
            raise RuntimeError("Store session is closed or released")
        ranges: Iterable[tuple[int, int, PoolRange]] = (
            (object_index, range_index, part)
            for object_index, plan in enumerate(session.plans)
            for range_index, part in enumerate(plan.segments)
        )
        prepared = session.layer_ranges.get(frozenset(layers)) if layers is not None and session.layer_ranges else None
        if prepared is not None:
            ranges = iter(prepared)
        elif layers is not None:
            if session.ranges_by_owner is None:
                session.ranges_by_owner = {}
                for item in ranges:
                    session.ranges_by_owner.setdefault(item[2].owner, []).append(item)
            # Preserve object/range order when several owners have work.
            owner_ranges = [items for owner in layers if (items := session.ranges_by_owner.get(owner))]
            if len(owner_ranges) > 1:
                ranges = merge(*owner_ranges)
            else:
                ranges = iter(owner_ranges[0]) if owner_ranges else iter(())
        completed = session.completed
        return [item for item in ranges if not completed[item[0]][item[1]]]

    def copy_save_layer(self, sessions, owners, send):
        """Combine writes for one physical layer. Publication stays with the step owner."""
        entries: list[tuple[StoreIOSession, int, int, PoolRange]] = []
        for session in sessions:
            if not session.writing:
                raise ValueError("Expected a write session on the layer send queue")
            entries.extend((session, i, j, part) for i, j, part in self._pending_ranges(session, owners))
        for start in range(0, len(entries), self.max_segments):
            batch = entries[start : start + self.max_segments]
            result = send(
                np.fromiter(
                    (session.gvas[i] + part.offset for session, i, _, part in batch), dtype=np.uint64, count=len(batch)
                ),
                np.fromiter(
                    (part.address_at(session.plans[i].block_id) for session, i, _, part in batch),
                    dtype=np.uint64,
                    count=len(batch),
                ),
                np.fromiter((part.size for _, _, _, part in batch), dtype=np.int64, count=len(batch)),
            )
            if result != 0:
                raise RuntimeError(f"MemCache copy failed: result={result}")
            for session, i, j, _ in batch:
                session.completed[i][j] = 1
                session.completed_ranges += 1

    def copy(self, session: StoreIOSession, layers: set[str] | frozenset[str] | None = None) -> None:
        completed = session.completed
        selected = self._pending_ranges(session, layers)
        coalesce = self._read_bases and not session.writing and layers is not None
        for start in range(0, len(selected), self.max_segments):
            batch = selected[start : start + self.max_segments]
            if coalesce:
                vectors = self._coalesced_read_vectors(session, batch)
            else:
                vectors = (
                    [session.gvas[i] + part.offset for i, _, part in batch],
                    [part.address_at(session.plans[i].block_id) for i, _, part in batch],
                    [part.size for _, _, part in batch],
                )
            result = self.backend.store.batch_copy(*vectors, 0 if session.writing else 1)
            if result != 0:
                raise RuntimeError(f"MemCache copy failed: result={result}")
            for i, j, _ in batch:
                completed[i][j] = 1
            session.completed_ranges += len(batch)
            if coalesce:
                session.logical_read_segments += len(batch)
                session.submitted_read_segments += len(vectors[2])

    def finish(self, session: StoreIOSession) -> None:
        if session.closed:
            return
        try:
            expected = sum(len(plan.segments) for plan in session.plans)
            if session.completed_ranges != expected:
                raise RuntimeError("Cannot finish a partially copied Store object")
            keys = [plan.key for plan in session.plans]
            if session.writing and keys:
                results = self.backend.batch_write_finish(keys, [0] * len(keys))
                if len(results) != len(keys) or any(result != 0 for result in results):
                    raise RuntimeError("MemCache publication failed")
        except Exception as error:
            try:
                self.abort(session)
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise
        self.abort(session)

    def abort(self, session: StoreIOSession) -> None:
        if session.closed:
            return
        if not session.released:
            for plan in session.plans:
                self._references[plan.key] -= 1
                if self._references[plan.key] == 0:
                    del self._references[plan.key]
                    # WRITE_OK already consumes the native write lease. Failed
                    # writes retain their allocation lease until backend TTL;
                    # remove_lease is a read-lease API, not a write rollback.
                    if not session.writing:
                        self._pending_release.add(plan.key)
            session.released = True
        self.retry_cleanup()
        session.closed = True

    def retry_cleanup(self) -> None:
        if self._pending_release:
            # Do not WRITE_FAIL/delete: allocation may race with another writer.
            # Transfers have drained before release. Match the ordinary pool:
            # a returned cleanup failure is diagnostic, not a transfer failure.
            # Let backend TTL reclaim leftover leases. Do not retry old keys
            # after a new session may have acquired a lease for the same key.
            keys = tuple(self._pending_release)
            self.release_keys(keys)
            self._pending_release.difference_update(keys)


class MooncakeStoreLayoutIO:
    """Execute SharedPoolLayout objects directly through Mooncake multi-buffer RPCs."""

    def __init__(self, backend, *, tp_rank: int = 0) -> None:
        self.backend = backend
        self.tp_rank = tp_rank
        self._stats_lock = threading.Lock()
        self._stats: dict[str, int] = {
            "get_calls": 0,
            "get_bytes": 0,
            "get_failed": 0,
            "put_calls": 0,
            "put_bytes": 0,
            "put_failed": 0,
        }

    def get_stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def check_health(self) -> None:
        if getattr(self.backend, "_completion_unknown", False):
            raise TransferCompletionUnknown("Mooncake backend is in completion-unknown state")

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        if not keys:
            return []
        values = self.backend.batch_is_readable(keys)
        if len(values) != len(keys):
            raise RuntimeError("Mooncake returned an incomplete readability response")
        return [int(value) for value in values]

    def _build_vectors(
        self, plans: Sequence[PoolObject]
    ) -> tuple[list[str], list[list[int]], list[list[int]], list[int], int]:
        keys = [plan.key for plan in plans]
        if len(set(keys)) != len(keys):
            raise ValueError("One Mooncake batch must contain unique object keys")
        addrs: list[list[int]] = []
        sizes: list[list[int]] = []
        expected: list[int] = []
        for plan in plans:
            part_addrs = [part.address_at(plan.block_id) for part in plan.segments]
            part_sizes = [part.size for part in plan.segments]
            total = sum(part_sizes)
            if not part_addrs or total != plan.size or plan.size <= 0:
                raise ValueError(
                    f"Invalid Mooncake PoolObject plan key={plan.key}: sum(sizes)={total} != plan.size={plan.size}"
                )
            addrs.append(part_addrs)
            sizes.append(part_sizes)
            expected.append(plan.size)
        shift = self.tp_rank % len(plans)
        if shift:
            keys = keys[shift:] + keys[:shift]
            addrs = addrs[shift:] + addrs[:shift]
            sizes = sizes[shift:] + sizes[:shift]
            expected = expected[shift:] + expected[:shift]
        return keys, addrs, sizes, expected, shift

    def put_objects(self, plans: Sequence[PoolObject]) -> tuple[int, int]:
        if not plans:
            return 0, 0
        deduped: list[PoolObject] = []
        seen: set[str] = set()
        for plan in plans:
            if plan.key not in seen:
                seen.add(plan.key)
                deduped.append(plan)
        exists = self.batch_is_exist([plan.key for plan in deduped])
        missing = [plan for plan, hit in zip(deduped, exists, strict=True) if not hit]
        if not missing:
            return len(deduped), len(deduped)
        keys, addrs, sizes, expected, _ = self._build_vectors(missing)
        try:
            self.backend.put_checked(keys, addrs, sizes)
        except StoreCapacityError as exc:
            succeeded_missing = sum(code == 0 for code in exc.results)
            failed_missing = len(missing) - succeeded_missing
            written_bytes = sum(size for size, code in zip(expected, exc.results, strict=True) if code == 0)
            with self._stats_lock:
                self._stats["put_calls"] += 1
                self._stats["put_bytes"] += written_bytes
                self._stats["put_failed"] += failed_missing
            logger.warning("Mooncake shared PUT hit store capacity: %s", exc)
            return len(deduped) - failed_missing, len(deduped)
        with self._stats_lock:
            self._stats["put_calls"] += 1
            self._stats["put_bytes"] += sum(expected)
        return len(deduped), len(deduped)

    def get_objects(self, plans: Sequence[PoolObject]) -> tuple[set[str], int]:
        if not plans:
            return set(), 0
        keys, addrs, sizes, expected, shift = self._build_vectors(plans)
        counts = self.backend.get_checked(keys, addrs, sizes)
        if shift:
            unshift = len(plans) - shift
            counts = counts[unshift:] + counts[:unshift]
        failed_keys: set[str] = set()
        bytes_read = 0
        for plan, count in zip(plans, counts, strict=True):
            if count == plan.size:
                bytes_read += count
            else:
                failed_keys.add(plan.key)
        with self._stats_lock:
            self._stats["get_calls"] += 1
            self._stats["get_bytes"] += bytes_read
            self._stats["get_failed"] += len(failed_keys)
        return failed_keys, bytes_read
