from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    PoolKey,
    get_block_hashes,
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


def select_block_indices(
    start: int, end: int, mask: Sequence[bool] | None, *, required_ids: Sequence[int] | np.ndarray | None = None
) -> range | list[int]:
    """Keep pages beyond a short mask and require a live destination for every selected PMU page."""
    indices: range | list[int]
    if mask is None or start >= min(end, len(mask)):
        indices = range(start, end)
    else:
        mask_end = min(end, len(mask))
        if isinstance(mask, np.ndarray):
            indices = (np.flatnonzero(mask[start:mask_end]) + start).tolist()
        else:
            indices = [index for index in range(start, mask_end) if mask[index]]
        indices.extend(range(mask_end, end))
    if required_ids is not None and any(i >= len(required_ids) or required_ids[i] <= 0 for i in indices):
        raise RuntimeError("Layerwise PMU restore requires allocated destination blocks")
    return indices


def load_page_count(request: ReqMeta, page: int, unit: int, cached: int) -> int:
    """Only a coordinator-selected tail can extend a load past the last full page."""
    if request.load_spec is not None and request.load_spec.tail_key_boundaries:
        return cdiv(cached, page)
    return min(cached // page, len(request.block_hashes) * unit // page)


def load_hashes(
    request: ReqMeta, group: int, page: int, unit: int, cached: int
) -> tuple[Sequence[BlockHash | str], int]:
    """Select the stored key K for the page containing R, including K > R."""
    count = load_page_count(request, page, unit, cached)
    spec = request.load_spec
    tail_hash_count = None
    if spec is not None and spec.tail_key_boundaries:
        end = dict(spec.tail_key_boundaries).get(group, 0)
        if not 0 < cached <= end <= count * page or end % unit or end // unit > len(request.block_hashes):
            raise ValueError(f"Invalid layerwise tail key {end} for group {group} at {cached}")
        if end < count * page:
            tail_hash_count = end // unit
    return get_block_hashes(request.block_hashes, page, unit, tail_hash_count=tail_hash_count), count


def prepare_pmu_requests(requests: list[ReqMeta], num_groups: int, unit: int) -> list[ReqMeta]:
    """Keep live tables for loads and full pages. Only checkpoint saves need detached source IDs."""
    result = [r for r in requests if r.save_end_token or r.load_spec is not None]
    for req in requests:
        if not req.can_save or not req.boundary_puts:
            continue
        ids: list[list[int]] = [[] for _ in range(num_groups)]
        ends: list[list[int]] = [[] for _ in range(num_groups)]
        for group, block, end in dict.fromkeys(req.boundary_puts):
            if block <= 0 or end <= 0 or end % unit or end // unit > len(req.block_hashes):
                raise ValueError(f"Invalid layerwise save source for group {group} at {end}")
            ids[group].append(block)
            ends[group].append(end)
        result.append(
            ReqMeta(
                req.req_id,
                session_id=req.session_id,
                can_save=True,
                is_last_chunk=req.is_last_chunk,
                block_ids_by_group=ids,
                ids_source=ids,
                block_hashes=req.block_hashes,
                boundary_tokens=ends,
            )
        )
    return result


def save_hashes(request: ReqMeta, group: int, page: int, unit: int) -> tuple[Sequence[BlockHash | str], int]:
    """Return page hashes and the exclusive save end for both layerwise backends."""
    ends = request.transfer.boundary_tokens
    if ends is not None:
        return [request.block_hashes[end // unit - 1] for end in ends[group]], len(ends[group])
    return get_block_hashes(request.block_hashes, page, unit), request.save_end_token // page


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
    # A foreign read may address just one entry in a multi-entry group layer.
    # (first component, exclusive end) in the group's normal page layout.
    entry_span: tuple[int, int] | None = field(default=None, kw_only=True)
    # Byte offset of this entry within a temporary page. Public pages use the group layout.
    temporary_entry_offset: int | None = field(default=None, kw_only=True)
    # For mixed reads only. True marks a temporary page at the same index in block_gvas_arr.
    temporary_block_mask: np.ndarray | None = field(default=None, kw_only=True)
    # A current-step save address is usable only while its write lease is held.
    write_lease_deadline: float | None = field(default=None, kw_only=True)
    block_keys: list[str] | None = None
    save_keys: list[str] = field(default_factory=list)
    load_keys: list[str] = field(default_factory=list)
    # Row in the deduplicated transfer batch -> valid tokens in the final KV page.
    tail_rows: dict[int, int] = field(default_factory=dict)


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
