from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    PoolKey,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import (
        MemcacheStoreLayoutIO,
        StoreIOSession,
    )


@dataclass(frozen=True)
class StoreLayerTask:
    """Preplanned shared-object ranges on the existing layerwise send queue.

    Sessions remain owned by the caller: publish/release only after draining.
    Each submission owns its event; it must not be rerecorded by another step.
    """

    ready: torch.npu.Event
    io: MemcacheStoreLayoutIO
    sessions: tuple[StoreIOSession, ...]
    owners: frozenset[str]


class _BlockedWrites(NamedTuple):
    request_ids: frozenset[str] = frozenset()
    block_ids: tuple[frozenset[int], ...] = ()
    gvas: frozenset[int] = frozenset()
    save_keys: frozenset[str] = frozenset()

    def including(self, owners: list[ReqMeta], num_groups: int) -> _BlockedWrites:
        blocks = [set(ids) for ids in self.block_ids] or [set() for _ in range(num_groups)]
        gvas = set(self.gvas)
        keys = set(self.save_keys)
        for req in owners:
            for dest, ids in zip(blocks, req.block_ids_by_group):
                dest.update(ids)
            # GVA deduplication gives only one owner a write address.
            # A healthy writer can share a source page with a failed request.
            transfer = req.transfer
            if transfer.save_keys:
                keys.update(transfer.save_keys)
                for targets in transfer.block_gvas_by_group_np or ():
                    gvas.update(targets[targets > 0].tolist())
                gvas.update(addr for addr in transfer.partial_save_gva_per_group if addr > 0)
        return _BlockedWrites(
            request_ids=self.request_ids.union(req.req_id for req in owners),
            block_ids=tuple(frozenset(ids) for ids in blocks),
            gvas=frozenset(gvas),
            save_keys=frozenset(keys),
        )


class LayerwiseLoadFailures:
    """Track failed GETs for one step and suppress dependent writes.

    Only failed pages are reported. Affected requests must skip writes in
    every group, including writes already queued before the failure.
    """

    def __init__(self, requests: list[ReqMeta], num_groups: int):
        self._requests = requests
        self._num_groups = num_groups
        self.invalid: tuple[set[int], ...] = ()
        self.blocked = _BlockedWrites()
        self._lock = threading.Lock()

    @property
    def affected(self) -> frozenset[str]:
        return self.blocked.request_ids

    def record(self, group: int, block_ids: Iterable[int]) -> None:
        bad = set(block_ids)
        bad.discard(NULL_BLOCK_ID)
        if not bad:
            return
        with self._lock:
            if not self.invalid:
                self.invalid = tuple(set() for _ in range(self._num_groups))
            self.invalid[group].update(bad)

            # A deduplicated GET can supply the same page to several requests.
            owners = [
                req
                for req in self._requests
                if req.req_id not in self.affected
                and group < len(req.block_ids_by_group)
                and not bad.isdisjoint(req.block_ids_by_group[group])
            ]
            if owners:
                # Publish one immutable snapshot for the sender's queued layers.
                self.blocked = self.blocked.including(owners, self._num_groups)

    def take_invalid_blocks(self) -> tuple[set[int], ...]:
        # Report once. Queued saves still need this step's write exclusions.
        with self._lock:
            invalid, self.invalid = self.invalid, ()
            return invalid


@dataclass(frozen=True)
class StoreLayerLoadTask:
    layer_id: int
    ready: torch.npu.Event | None
    io: MemcacheStoreLayoutIO
    sessions: tuple[StoreIOSession, ...]
    owners: frozenset[str]
    copy_lock: threading.Lock


# Read lease TTL (ms) for the layerwise load path. batch_add_lease acquires a
# read lease before batch_copy(G2L); the lease must cover the asynchronous
# multi-layer load time.
LAYERWISE_READ_LEASE_TTL_MS = 5 * 60 * 1000
MEMCACHE_SSD_HIT_GVA = (1 << 64) - 1


def sliding_window_pages(endpoint: int, retained_tokens: int, page_tokens: int) -> slice:
    """Return the logical page range needed at a sliding-window endpoint."""
    first = max(0, endpoint - retained_tokens) // page_tokens
    stop = (endpoint + page_tokens - 1) // page_tokens
    return slice(first, stop)


@dataclass(order=True)
class LayerPoolKey(PoolKey):
    """A key for the layer cache engine"""

    layer_id: int

    def __hash__(self):
        return hash(
            (
                self.key_metadata.model_name,
                self.key_metadata.head_or_tp_rank,
                self.key_metadata.dcp_rank,
                self.key_metadata.kv_cache_group_id,
                self.key_metadata.cache_role,
                self.key_metadata.cache_family,
                self.chunk_hash,
                self.layer_id,
            )
        )

    def to_string(self):
        return (
            f"{self.key_metadata.model_name}"
            f"@dcp:{self.key_metadata.dcp_rank}"
            f"@head_or_tp_rank:{self.key_metadata.head_or_tp_rank}"
            f"@group:{self.key_metadata.kv_cache_group_id}"
            f"@cache_role:{self.key_metadata.cache_role}"
            f"@cache_family:{self.key_metadata.cache_family}"
            f"@layer_id:{self.layer_id}"
            f"@{self.chunk_hash}"
        )


def get_partial_block_index(
    token_count: int,
    block_size: int,
    hash_count: int,
    enabled: bool,
) -> int | None:
    """Index of the trailing partial block to transfer, if any.

    Returns None when disabled, when the request carries no tokens, or when
    the token count aligns exactly with completed hash blocks.
    """
    if not enabled or token_count <= 0:
        return None
    full_blocks, remainder = divmod(token_count, block_size)
    if remainder:
        return full_blocks
    if full_blocks > hash_count:
        return full_blocks - 1
    return None


def masked_block_runs(
    mask: Sequence[bool] | None,
    start_block: int,
    end_block: int,
) -> list[tuple[int, int]]:
    """Split [start_block, end_block) into maximal runs of mask-allowed blocks.

    A None mask (or blocks at or beyond the mask length) disables filtering,
    so callers never transfer fewer blocks than the mask actually covers.
    """
    if end_block <= start_block:
        return []
    if mask is None:
        return [(start_block, end_block)]
    mask_len = len(mask)
    if start_block >= mask_len:
        return [(start_block, end_block)]
    scan_end = min(end_block, mask_len)
    # True/False map to b"\x01"/b"\x00"; bytes.find scans at C speed and
    # never raises (unlike list.index), so both dense and holey masks skip
    # the per-block Python loop.
    bits = bytes(mask[start_block:scan_end])
    runs: list[tuple[int, int]] = []
    pos = 0
    while True:
        hole = bits.find(b"\x00", pos)
        if hole == -1:
            runs.append((start_block + pos, end_block))
            return runs
        if hole > pos:
            runs.append((start_block + pos, start_block + hole))
        pos = bits.find(b"\x01", hole + 1)
        if pos == -1:
            # Remaining mask blocks are all disallowed, but blocks at or
            # beyond mask_len stay allowed.
            if end_block > mask_len:
                runs.append((mask_len, end_block))
            return runs


@dataclass
class LayerBatchReqMeta:
    req_ids: list[str]
    layer_id: int
    is_last_chunks: list[bool | None] = field(default_factory=list)
    addr_array: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    size_array: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    gvas_array: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    load_keys: list[str] = field(default_factory=list)


@dataclass
class LayerRangeReqMeta:
    req_ids: list[str]
    layer_id: int
    block_ids: list[int]
    keys: list[str]
    all_buffers: list[list[int]]
    all_sizes: list[list[int]]
    all_offsets: list[list[int]]
    load_keys: list[str] = field(default_factory=list)


@dataclass
class LayerBlockRange:
    request: ReqMeta
    start_block: int
    end_block: int
    partial_block_index: int | None = None


@dataclass
class SharedBlockData:
    """Pre-computed block data shared across all layers for the same request."""

    block_ids_arr: np.ndarray
    block_gvas_arr: np.ndarray | None
    req_ids: list[str]
    is_last_chunks: list[bool | None]
    block_keys: list[str] | None = None
    save_keys: list[str] = field(default_factory=list)
    load_keys: list[str] = field(default_factory=list)

    def without_gvas(self, blocked: frozenset[int]) -> SharedBlockData:
        """Filter write destinations without changing later layers' shared arrays."""
        assert self.block_gvas_arr is not None
        keep = ~np.isin(self.block_gvas_arr, list(blocked))
        if keep.all():
            return self
        return replace(self, block_ids_arr=self.block_ids_arr[keep], block_gvas_arr=self.block_gvas_arr[keep])


@dataclass
class LayerTransferTask:
    layer_id: int
    block_ranges: list[LayerBlockRange]
    shared_block_data: SharedBlockData | None = None
    group_id: int = 0
    layer_idx_in_group: int = 0
    # Publish newly allocated GVA keys after this task completes the final
    # actual layer copy for the batch.
    write_finish_keys: list[str] = field(default_factory=list)
    # Block-key backends use one remote object per block/rank with per-layer ranges.
    use_key_major_ranges: bool = False
    # Group-local completion differs from the physical model layer boundary.
    final_group_layer: bool = False


@dataclass
class LayerLoadTask:
    # Non-consuming waits; the step fence clears save completion after all readers.
    wait_for_save_layers: tuple[int, ...]
    transfer_tasks: list[LayerTransferTask]
    layer_id: int
    load_gate: AttentionLoadGate | None = None
    compute_boundary: torch.npu.Event | None = None
    uses_scheduler_lease: bool = False
    # Additional adjacent layers covered by the same key-major range GET.
    merged_layer_tasks: tuple[LayerTransferTask, ...] = ()
