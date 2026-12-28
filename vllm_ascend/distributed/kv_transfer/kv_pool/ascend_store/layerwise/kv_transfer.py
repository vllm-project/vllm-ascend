from __future__ import annotations

import bisect
import json
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from typing import Any

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    Backend,
    BatchResultShapeError,
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.session_tracker import (
    LayerwiseSessionTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    NDS_ALIGN_BYTES,
    LayerBatchReqMeta,
    LayerBlockRange,
    LayerLoadTask,
    LayerRangeReqMeta,
    LayerTransferTask,
    SharedBlockData,
    StoreLayerLoadTask,
    StoreLayerTask,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import (
    ChunkedTokenDatabase,
)

_KVPOOL_RANGE_DEBUG_PREFIX = "[KVPOOL_RANGE_DEBUG]"
_NDS_ALIGN_BYTES = NDS_ALIGN_BYTES


def positive_gva_rows(
    gvas_array: np.ndarray, addr_array: np.ndarray, size_array: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Drop transfer rows whose GVA is not a valid pool address (``gva <= 0``).

    Rows with GVA 0 are blocks that were never allocated (pool full, already
    committed, masked out) or SSD-only blocks served by another path. The
    memcache SDK only skips them *after* entering the native batch copy, and on
    the G2L path a batch made of such rows drives the UDMA control queue into
    a ~10 s timeout per call. Filtering here keeps those rows out of the SDK
    entirely; valid rows are untouched. Returns ``None`` when nothing remains.
    """
    gvas = np.asarray(gvas_array)
    if gvas.size == 0:
        return None
    keep = gvas > 0
    if not bool(keep.any()):
        return None
    if bool(keep.all()):
        return gvas_array, addr_array, size_array
    return gvas_array[keep], addr_array[keep], size_array[keep]


_SLOW_COPY_LOG_SECS = 2.0
# memcache smem_bm_copy_type: host memory -> pool object (see MmcClientDefault::BatchCopy).
_MEMCACHE_COPY_H2G = 3
# Safety valves for the per-step host object staging: one cold 131k-token request
# holds ~2048 objects of ~500 KB, a step schedules up to max_num_seqs requests.
_HOST_OBJECT_CAP = 32768
_HOST_STAGING_BYTES_CAP = 16 * 1024**3


def _log_slow_native_copy(direction: str, layer_id: int, rows: int, started: float) -> None:
    elapsed = time.perf_counter() - started
    if elapsed >= _SLOW_COPY_LOG_SECS:
        logger.warning(
            "[KVPOOL] native batch_copy %s layer=%d rows=%d took %.1f s (SDK/UDMA path is stalling the layer pipeline)",
            direction,
            layer_id,
            rows,
            elapsed,
        )


def submit_layer_load_window(current, depth, layer_count, next_layer, submit):
    stop = min(current + depth + 1, layer_count)
    while next_layer < stop and submit(next_layer):
        next_layer += 1
    return next_layer


_MMC_CODE_NAMES = {
    -3020: "MMC_SSD_NOT_AVAILABLE: SSD direct route unavailable (cross-node, slot or NDS disabled)",
    -3101: "MMC_UNMATCHED_STATE",
    -3102: "MMC_UNMATCHED_KEY",
    -3106: "MMC_LEASE_EXPIRED",
    -1: "MMC_ERROR/invalid parameter",
}


def _log_range_failure(
    op: str, tp_rank: int, meta: LayerRangeReqMeta, keys: list[str], results: list[int], failed_count: int
) -> None:
    # Positive byte counts mean success for range copies. Commit requires zero.
    errors = ((key, code) for key, code in zip(keys, results, strict=True) if code < 0 or (op == "COMMIT" and code > 0))
    logger.error(
        "Mooncake %s failed tp_rank=%d layer_id=%d failed=%d/%d batch_req_ids=%s key_errors=%s",
        op,
        tp_rank,
        meta.layer_id,
        failed_count,
        len(keys),
        meta.req_ids[:3],
        list(islice(errors, 3)),
    )


def _build_range_debug_payload(
    direction: str,
    layer_id: int,
    sizes: list[list[int]],
    object_offsets: list[list[int]],
    results: list[int],
) -> dict[str, Any]:
    nested_sizes = [[int(size) for size in key_sizes] for key_sizes in sizes]
    return {
        "event": "range",
        "direction": direction,
        "layer_id": int(layer_id),
        "key_count": len(results),
        "requested_bytes": [sum(key_sizes) for key_sizes in nested_sizes],
        "sizes": nested_sizes,
        "object_offsets": [[int(offset) for offset in key_offsets] for key_offsets in object_offsets],
        "results": [int(result) for result in results],
    }


def _emit_range_debug_event(
    direction: str,
    layer_id: int,
    sizes: list[list[int]],
    object_offsets: list[list[int]],
    results: list[int],
) -> None:
    try:
        if not get_ascend_config().kv_pool_range_debug:
            return
        payload = _build_range_debug_payload(direction, layer_id, sizes, object_offsets, results)
        logger.info("%s %s", _KVPOOL_RANGE_DEBUG_PREFIX, json.dumps(payload, separators=(",", ":")))
    except Exception:
        # Debug instrumentation must never affect the transfer path.
        pass


def _emit_commit_debug_event(layer_id: int, key_count: int, results: list[int]) -> None:
    try:
        if not get_ascend_config().kv_pool_range_debug:
            return
        payload = {
            "event": "commit",
            "layer_id": int(layer_id),
            "key_count": int(key_count),
            "results": [int(result) for result in results],
        }
        logger.info("%s %s", _KVPOOL_RANGE_DEBUG_PREFIX, json.dumps(payload, separators=(",", ":")))
    except Exception:
        pass


def _circular_shift(lst: list, offset: int) -> list:
    if not lst or offset == 0:
        return lst
    return lst[offset:] + lst[:offset]


@dataclass(frozen=True)
class _LayerRevokeTask:
    keys: tuple[str, ...]


class LayerBatchBuilder:
    def __init__(
        self,
        token_database: ChunkedTokenDatabase,
        page_size_bytes: int,
        num_layers: int,
        group_id: int = 0,
        layer_byte_offset: int = 0,
    ) -> None:
        self.page_size_bytes = page_size_bytes
        self.num_layers = num_layers
        self.group_id = group_id
        self.layer_byte_offset = layer_byte_offset
        self._block_len_np = np.asarray(token_database.group_block_len[group_id], dtype=np.int64)
        self._kv_caches_base_addr_np = np.asarray(
            token_database.group_kv_caches_base_addr[group_id],
            dtype=np.int64,
        )
        group_block_stride = token_database.group_block_stride.get(group_id, token_database.group_block_len[group_id])
        self._block_stride_np = np.asarray(group_block_stride, dtype=np.int64)
        layer_cache_entry_offsets = token_database.group_layer_cache_entry_offsets.get(group_id)
        if layer_cache_entry_offsets is not None:
            self._layer_cache_entry_offsets_np = np.asarray(layer_cache_entry_offsets, dtype=np.int64)
        else:
            caches_per_layer = max(1, self._block_len_np.shape[0] // max(1, num_layers))
            self._layer_cache_entry_offsets_np = np.asarray(
                [min(layer * caches_per_layer, self._block_len_np.shape[0]) for layer in range(num_layers + 1)],
                dtype=np.int64,
            )
        self._block_ids_buf: np.ndarray | None = None
        self._block_gvas_buf: np.ndarray | None = None

    def _ensure_buf(self, capacity: int) -> tuple[np.ndarray, np.ndarray]:
        if self._block_ids_buf is None or len(self._block_ids_buf) < capacity:
            self._block_ids_buf = np.empty(capacity, dtype=np.int64)
            self._block_gvas_buf = np.empty(capacity, dtype=np.int64)
        assert self._block_ids_buf is not None and self._block_gvas_buf is not None
        return self._block_ids_buf[:capacity], self._block_gvas_buf[:capacity]

    @staticmethod
    def _dedupe_transfer_blocks(
        block_ids_arr: np.ndarray,
        block_gvas_arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if block_ids_arr.size <= 1:
            return block_ids_arr, block_gvas_arr

        block_transfer_array = np.column_stack((block_ids_arr, block_gvas_arr))
        _, unique_indices = np.unique(
            block_transfer_array,
            axis=0,
            return_index=True,
        )
        if unique_indices.size == block_ids_arr.size:
            return block_ids_arr, block_gvas_arr

        return (
            block_ids_arr[unique_indices],
            block_gvas_arr[unique_indices],
        )

    def _build_transfer_arrays(
        self,
        block_ids_arr: np.ndarray,
        base_gvas_arr: np.ndarray,
        layer_id: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base_offset = int(self._layer_cache_entry_offsets_np[layer_id])
        end_offset = int(self._layer_cache_entry_offsets_np[layer_id + 1])
        layer_base_addrs = self._kv_caches_base_addr_np[base_offset:end_offset]
        layer_block_len = self._block_len_np[base_offset:end_offset]
        layer_block_stride = self._block_stride_np[base_offset:end_offset]
        # Per-cache inner offsets within one layer's page: [0, len0, len0+len1, ...].
        layer_inner_offsets = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(layer_block_len[:-1], dtype=np.int64))
        )
        rank_layer_offset = self.layer_byte_offset + int(self._block_len_np[:base_offset].sum())
        if base_gvas_arr.size > 0 and np.any(base_gvas_arr <= 0):
            # Zero GVAs here are expected: blocks already committed in the
            # pool or excluded by masks are intentionally not allocated.
            # Real batch_alloc failures are logged as errors by the caller.
            zero_count = int(np.sum(base_gvas_arr <= 0))
            logger.debug(
                "[KVPOOL] build_transfer layer=%d detected %d zero/negative base_gvas "
                "(base_gvas_sample=%s); these blocks will be skipped in batch_copy",
                layer_id,
                zero_count,
                base_gvas_arr[:5].tolist(),
            )
        logger.debug(
            "[KVPOOL] build_transfer layer=%d page_size=%d caches_per_layer=%d "
            "rank_layer_offset=%d layer_block_len=%s layer_inner_offsets=%s "
            "base_gvas=%s",
            layer_id,
            self.page_size_bytes,
            end_offset - base_offset,
            rank_layer_offset,
            layer_block_len.tolist(),
            layer_inner_offsets.tolist(),
            base_gvas_arr.tolist(),
        )

        addr_arr = layer_base_addrs[None, :] + block_ids_arr[:, None] * layer_block_stride[None, :]
        size_arr = np.broadcast_to(layer_block_len, addr_arr.shape)
        gvas_arr = base_gvas_arr[:, None] + rank_layer_offset + layer_inner_offsets[None, :]

        return (
            addr_arr.ravel(),
            size_arr.ravel(),
            gvas_arr.ravel(),
        )

    def _require_request_arrays(
        self,
        block_range: LayerBlockRange,
        is_save: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        request = block_range.request
        block_ids_np, block_gvas_np = request.get_transfer_arrays(self.group_id, is_save)
        if block_ids_np is None or block_gvas_np is None:
            raise RuntimeError(
                f"ReqMeta {'save' if is_save else 'load'} block metadata"
                f" is not initialized for request {request.req_id}"
            )
        return block_ids_np, block_gvas_np

    def build_shared(self, task: LayerTransferTask, is_save: bool = True) -> SharedBlockData | None:
        """Pre-compute shared block data that is identical across all layers."""
        if not task.block_ranges:
            return None

        if task.use_key_major_ranges:
            return self._build_key_major_shared(task, is_save)

        total = 0
        for block_range in task.block_ranges:
            total += block_range.end_block - block_range.start_block
            if block_range.partial_block_index is not None:
                total += 1

        block_ids_arr, block_gvas_arr = self._ensure_buf(total)
        req_ids: list[str] = []
        is_last_chunks: list[bool | None] = []
        all_save_keys: list[str] = []
        all_load_keys: list[str] = []
        collected_load_keys_request_ids: set[int] = set()
        offset = 0

        for block_range in task.block_ranges:
            request = block_range.request
            req_ids.append(request.req_id)
            is_last_chunks.append(request.is_last_chunk)
            if request.transfer.save_keys:
                all_save_keys.extend(request.transfer.save_keys)
            if request.transfer.load_keys and id(request) not in collected_load_keys_request_ids:
                # Avoid collecting the same request's load_keys multiple times
                collected_load_keys_request_ids.add(id(request))
                all_load_keys.extend(request.transfer.load_keys)
            block_ids_np, block_gvas_np = self._require_request_arrays(block_range, is_save)
            gva_block_offset = request.transfer.gva_block_offset if is_save else request.transfer.load_gva_block_offset

            num_blocks = block_range.end_block - block_range.start_block
            if num_blocks > 0:
                gva_start = block_range.start_block - gva_block_offset
                gva_end = block_range.end_block - gva_block_offset
                if gva_start < 0 or gva_end > len(block_gvas_np):
                    raise RuntimeError(
                        "ReqMeta GVA metadata does not cover requested block "
                        f"range [{block_range.start_block}, {block_range.end_block}) "
                        f"with offset {gva_block_offset}"
                    )
                end = offset + num_blocks
                block_ids_arr[offset:end] = block_ids_np[block_range.start_block : block_range.end_block]
                block_gvas_arr[offset:end] = block_gvas_np[gva_start:gva_end]
                offset = end

            if block_range.partial_block_index is not None:
                partial_block_gva = None
                partial_gva_per_group = (
                    request.transfer.partial_save_gva_per_group
                    if is_save
                    else request.transfer.partial_load_gva_per_group
                )
                if task.group_id < len(partial_gva_per_group):
                    partial_block_gva = partial_gva_per_group[task.group_id]
                if partial_block_gva is None:
                    partial_block_gva = request.last_block_gva
                assert partial_block_gva is not None
                block_ids_arr[offset] = block_ids_np[block_range.partial_block_index]
                block_gvas_arr[offset] = partial_block_gva
                offset += 1

        ssd_blocks = [] if is_save else self._collect_ssd_blocks(task)

        block_ids_slice = block_ids_arr[:offset]
        block_gvas_slice = block_gvas_arr[:offset]
        valid_mask = block_gvas_slice > 0
        if not np.all(valid_mask):
            # Zero GVAs are the designed sentinel for blocks that are not
            # transfer targets this step (already committed in the pool,
            # hit-prefix blocks, or masked-out blocks). Real batch_alloc
            # failures are logged as errors by _alloc_gvas_for_save.
            skip_count = int(np.sum(~valid_mask))
            logger.debug(
                "[KVPOOL] build_shared skipping %d blocks with invalid gva (gva<=0)",
                skip_count,
            )
            block_ids_slice = block_ids_slice[valid_mask]
            block_gvas_slice = block_gvas_slice[valid_mask]

        block_ids_arr, block_gvas_arr = self._dedupe_transfer_blocks(block_ids_slice, block_gvas_slice)

        logger.debug(
            "[KVPOOL] build_shared req_ids=%s block_gvas_arr=%s block_ids_arr=%s",
            req_ids,
            block_gvas_arr.tolist(),
            block_ids_arr.tolist(),
        )
        return SharedBlockData(
            block_ids_arr=block_ids_arr,
            block_gvas_arr=block_gvas_arr,
            req_ids=req_ids,
            is_last_chunks=is_last_chunks,
            save_keys=all_save_keys,
            load_keys=all_load_keys,
            ssd_blocks=ssd_blocks,
        )

    @staticmethod
    def _task_has_ssd_plan(task: LayerTransferTask) -> bool:
        for block_range in task.block_ranges:
            plan = block_range.request.transfer.load_ssd_keys_by_group
            if plan and any(plan):
                return True
        return False

    def _collect_ssd_blocks(self, task: LayerTransferTask) -> list[tuple[str, int, int, str]]:
        """List the SSD-only blocks of a load task (NDS direct load).

        Rows are (pool key, object bytes, block_id, req_id). They carry GVA 0, so
        ``build_shared`` drops them from ``batch_copy``; the receiver reads each
        whole object into HBM staging and copies layer by layer from there.
        """
        blocks: list[tuple[str, int, int, str]] = []
        for block_range in task.block_ranges:
            request = block_range.request
            plan = request.transfer.load_ssd_keys_by_group
            group_plan = plan[self.group_id] if plan is not None and self.group_id < len(plan) else None
            if not group_plan:
                continue
            request_block_ids = self._request_block_ids(request)
            for block_idx in range(block_range.start_block, block_range.end_block):
                entry = group_plan.get(block_idx)
                if entry is None or block_idx >= len(request_block_ids):
                    continue
                block_id = int(request_block_ids[block_idx])
                if block_id < 0:
                    continue
                blocks.append((entry[0], int(entry[1]), block_id, request.req_id))
        return blocks

    def ssd_layer_layout(self, layer_idx_in_group: int) -> tuple[int, np.ndarray, np.ndarray]:
        """(entry count, per-entry object byte offsets, per-entry byte lengths) of one layer."""
        base_offset = int(self._layer_cache_entry_offsets_np[layer_idx_in_group])
        end_offset = int(self._layer_cache_entry_offsets_np[layer_idx_in_group + 1])
        layer_block_len = self._block_len_np[base_offset:end_offset]
        layer_inner_offsets = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(layer_block_len[:-1], dtype=np.int64))
        )
        object_offsets = self.layer_byte_offset + int(self._block_len_np[:base_offset].sum()) + layer_inner_offsets
        return end_offset - base_offset, object_offsets, layer_block_len

    @property
    def shard_bytes(self) -> int:
        return int(self._block_len_np.sum())

    @property
    def nds_pad_bytes(self) -> int:
        """Trailing padding (0 .. 511 B) added to the object so its length is 512B aligned.

        With DCP the object holds every rank's shard; only the rank whose shard ends at
        the object tail owns the padding (other ranks would overwrite the next shard).
        """
        pad = self.page_size_bytes - self.layer_byte_offset - self.shard_bytes
        return pad if 0 < pad < _NDS_ALIGN_BYTES else 0

    def ssd_object_size_ok(self, size: int) -> bool:
        """Whether ``size`` is a valid on-SSD object size for this builder's layout.

        An object is whole shards (one, or every DCP rank's shard) plus optional
        512B-alignment padding at its end. Anything else means the stored layout
        differs from this worker's cache layout, and scattering by offsets would
        corrupt the KV cache, so the step must fail.
        """
        shard_bytes = self.shard_bytes
        if shard_bytes <= 0 or size < self.layer_byte_offset + shard_bytes:
            return False
        return (size - self.layer_byte_offset) % shard_bytes < _NDS_ALIGN_BYTES

    def nds_pad_copies(self, gvas_array: np.ndarray, layer_idx_in_group: int) -> tuple[np.ndarray, int] | None:
        """(object GVAs of the padding region, pad length) for one layer's transfer arrays.

        ``gvas_array`` is the flattened rows x entries GVA array of one layer; the first
        entry of every row is ``object_gva + layer_byte_offset + sum(block_len[:layer])``.
        Returns ``None`` when the objects need no padding.
        """
        pad = self.nds_pad_bytes
        if pad <= 0 or gvas_array.size == 0:
            return None
        base_offset = int(self._layer_cache_entry_offsets_np[layer_idx_in_group])
        n_entries = int(self._layer_cache_entry_offsets_np[layer_idx_in_group + 1]) - base_offset
        if n_entries <= 0 or gvas_array.size % n_entries:
            return None
        layer_offset = self.layer_byte_offset + int(self._block_len_np[:base_offset].sum())
        base = np.asarray(gvas_array, dtype=np.int64).reshape(-1, n_entries)[:, 0] - layer_offset
        # Unallocated objects (GVA 0) have no pool memory to pad.
        base = base[base > 0]
        if base.size == 0:
            return None
        return base + self.layer_byte_offset + self.shard_bytes, pad

    def ssd_block_addrs(self, layer_idx_in_group: int, block_id: int) -> np.ndarray:
        """HBM addresses of every cache entry of ``block_id`` for one layer."""
        base_offset = int(self._layer_cache_entry_offsets_np[layer_idx_in_group])
        end_offset = int(self._layer_cache_entry_offsets_np[layer_idx_in_group + 1])
        return (
            self._kv_caches_base_addr_np[base_offset:end_offset]
            + block_id * self._block_stride_np[base_offset:end_offset]
        )

    @staticmethod
    def _request_block_keys(
        request: ReqMeta,
        is_save: bool,
    ) -> tuple[list[str | None], int, str | None]:
        if is_save:
            return (
                request.transfer.save_block_keys,
                request.transfer.save_key_block_offset,
                request.transfer.save_last_block_key,
            )
        return (
            request.transfer.load_block_keys,
            request.transfer.load_key_block_offset,
            request.transfer.load_last_block_key,
        )

    def _request_block_ids(self, request: ReqMeta) -> list[int]:
        block_ids = request.get_block_ids_array(self.group_id)
        if block_ids is not None:
            return block_ids.tolist()
        if self.group_id < len(request.block_ids_by_group):
            return request.block_ids_by_group[self.group_id]
        return request.block_ids

    def _build_key_major_shared(
        self,
        task: LayerTransferTask,
        is_save: bool,
    ) -> SharedBlockData:
        """Build block-key rows shared by all backend layer ranges."""
        block_ids: list[int] = []
        block_keys: list[str] = []
        req_ids: list[str] = []
        is_last_chunks: list[bool | None] = []
        all_load_keys: list[str] = []
        seen_save_keys: set[str] = set()

        for block_range in task.block_ranges:
            request = block_range.request
            req_ids.append(request.req_id)
            is_last_chunks.append(request.is_last_chunk)
            all_load_keys.extend(request.transfer.load_keys)
            request_block_ids = self._request_block_ids(request)
            if (
                block_range.start_block < 0
                or block_range.end_block < block_range.start_block
                or block_range.end_block > len(request_block_ids)
            ):
                raise RuntimeError(
                    "ReqMeta block metadata does not cover requested block range "
                    f"[{block_range.start_block}, {block_range.end_block})"
                )

            request_keys, key_block_offset, last_block_key = self._request_block_keys(request, is_save)
            key_start = block_range.start_block - key_block_offset
            key_end = block_range.end_block - key_block_offset
            if key_start < 0 or key_end > len(request_keys):
                raise RuntimeError(
                    f"ReqMeta {'save' if is_save else 'load'} block key metadata "
                    f"does not cover requested range [{block_range.start_block}, "
                    f"{block_range.end_block}) with offset {key_block_offset}"
                )

            for block_id, key in zip(
                request_block_ids[block_range.start_block : block_range.end_block],
                request_keys[key_start:key_end],
                strict=True,
            ):
                if key is None or (is_save and key in seen_save_keys):
                    continue
                block_ids.append(block_id)
                block_keys.append(key)
                if is_save:
                    seen_save_keys.add(key)

            partial_block_index = block_range.partial_block_index
            if partial_block_index is not None:
                if partial_block_index < 0 or partial_block_index >= len(request_block_ids):
                    raise RuntimeError(f"ReqMeta block metadata does not cover partial block {partial_block_index}")
                if last_block_key is not None and (not is_save or last_block_key not in seen_save_keys):
                    block_ids.append(request_block_ids[partial_block_index])
                    block_keys.append(last_block_key)
                    if is_save:
                        seen_save_keys.add(last_block_key)

        return SharedBlockData(
            block_ids_arr=np.asarray(block_ids, dtype=np.int64),
            block_gvas_arr=None,
            block_keys=block_keys,
            req_ids=req_ids,
            is_last_chunks=is_last_chunks,
            load_keys=all_load_keys,
        )

    def build_addrs(
        self,
        shared: SharedBlockData,
        layer_id: int,
    ) -> LayerBatchReqMeta | LayerRangeReqMeta:
        """Compute per-layer addresses from pre-computed shared block data."""
        if shared.block_keys is not None:
            base_offset = int(self._layer_cache_entry_offsets_np[layer_id])
            end_offset = int(self._layer_cache_entry_offsets_np[layer_id + 1])
            layer_base_addrs = self._kv_caches_base_addr_np[base_offset:end_offset]
            layer_block_len = self._block_len_np[base_offset:end_offset]
            layer_block_stride = self._block_stride_np[base_offset:end_offset]
            layer_inner_offsets = np.concatenate(
                (np.zeros(1, dtype=np.int64), np.cumsum(layer_block_len[:-1], dtype=np.int64))
            )
            layer_object_offset = int(self._block_len_np[:base_offset].sum())
            offsets = (layer_object_offset + layer_inner_offsets).tolist()
            sizes = layer_block_len.tolist()
            # Build the whole layer's address table in one NumPy operation.
            # A prefix read may carry hundreds of block IDs in this hot path.
            all_buffers = (layer_base_addrs + shared.block_ids_arr[:, None] * layer_block_stride).tolist()
            return LayerRangeReqMeta(
                req_ids=shared.req_ids,
                layer_id=layer_id,
                block_ids=shared.block_ids_arr.tolist(),
                keys=shared.block_keys,
                all_buffers=all_buffers,
                # A layer has one read-only range layout. Only buffer addresses
                # vary across blocks. Keep the row order aligned with the keys.
                all_sizes=[sizes] * len(all_buffers),
                all_offsets=[offsets] * len(all_buffers),
                load_keys=shared.load_keys,
            )

        assert shared.block_gvas_arr is not None
        addr_array, size_array, gvas_array = self._build_transfer_arrays(
            shared.block_ids_arr, shared.block_gvas_arr, layer_id
        )

        return LayerBatchReqMeta(
            req_ids=shared.req_ids,
            layer_id=layer_id,
            is_last_chunks=shared.is_last_chunks,
            addr_array=addr_array,
            size_array=size_array,
            gvas_array=gvas_array,
            load_keys=shared.load_keys,
        )

    def build(
        self,
        task: LayerTransferTask,
        is_save: bool = True,
    ) -> LayerBatchReqMeta | LayerRangeReqMeta | None:
        """Full build: shared data + per-layer addresses (backward compat)."""
        shared = self.build_shared(task, is_save)
        if shared is None:
            return None
        return self.build_addrs(shared, task.layer_idx_in_group)


class KVCacheStoreLayerSendingThreadBase(KVTransferThread):
    """Track pending layer saves by request ID across layerwise threads."""

    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int = 1,
        ready_event: threading.Event | None = None,
        name: str = "KVCacheStoreLayerSendingThreadBase",
    ):
        super().__init__(m_store, token_database, block_size, tp_rank, dcp_size, ready_event, name=name)
        self.stored_requests: defaultdict[str, int] = defaultdict(int)

    def add_stored_request(self, req_id: str) -> None:
        with self.done_task_lock:
            self.stored_requests[req_id] += 1

    def dec_stored_request(self, req_id: str) -> int | None:
        with self.done_task_lock:
            if req_id in self.stored_requests:
                self.stored_requests[req_id] -= 1
                return self.stored_requests[req_id]
            return None

    def try_finish_and_delete_stored_request(self, req_id: str) -> bool:
        with self.done_task_lock:
            if req_id in self.stored_requests and self.stored_requests[req_id] == 0:
                del self.stored_requests[req_id]
                return True
            return False


class KVCacheStoreLayerSendingThread(KVCacheStoreLayerSendingThreadBase):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int,
        page_size_bytes: int,
        ready_event: threading.Event,
        num_layers: int,
        layer_save_finished_events: list[threading.Event],
        sync_save_events: list[torch.npu.Event],
        group_builders: list[LayerBatchBuilder] | None = None,
        put_started_keys: set[str] | None = None,
        put_started_keys_lock: threading.Lock | None = None,
        session_tracker: LayerwiseSessionTracker | None = None,
        raise_on_transfer_failure: bool = True,
        invalid_block_ids: set[int] | None = None,
        invalid_block_ids_lock: threading.Lock | None = None,
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheStoreLayerSendingThread",
        )
        self.final_layer_id = num_layers - 1
        self.layer_save_finished_events = layer_save_finished_events
        self.sync_save_events = sync_save_events
        self.write_results: dict[str, int] = {}
        self._put_started_keys = put_started_keys if put_started_keys is not None else set()
        self._put_started_keys_lock = put_started_keys_lock or threading.Lock()
        self._session_tracker = session_tracker
        self.raise_on_transfer_failure = raise_on_transfer_failure
        self._invalid_block_ids = invalid_block_ids if invalid_block_ids is not None else set()
        self._invalid_block_ids_lock = invalid_block_ids_lock or threading.Lock()
        self._active_put_keys: set[str] | None = None
        self._group_put_keys: dict[int, set[str] | None] = {}
        # NDS padding: source buffer (registered, zeroed) for the 512B-alignment tail
        # of layerwise objects; 0 disables the pad writes.
        self._nds_pad_src_addr = 0
        self.nds_pad_stats: dict[str, int] = {}
        # Host-assembled object writes: instead of one native HBM->DRAM copy per
        # (object, cache entry, layer) row, every layer is gathered D2H into a host
        # copy of the object and the finished object is written to the pool with a
        # single H2G row. The native copy costs ~1.7-10 ms per row regardless of size
        # (measured on 128), so 384 rows x 38 layers take minutes; one row per object
        # takes milliseconds. Only valid for objects written by one rank (dcp_size 1).
        self._host_put = False
        self._host_kv_ranges: list[tuple[int, int, torch.Tensor]] = []
        self._host_range_starts: list[int] = []
        self._host_objects: dict[int, np.ndarray] = {}
        self._host_staged_bytes = 0
        self._host_stream: torch.npu.Stream | bool | None = None  # False: use the current stream
        self.host_put_stats = {"objects": 0, "layers": 0, "d2h_rows": 0, "flush_ms": 0.0}
        self.group_builders: list[LayerBatchBuilder] | None = group_builders
        if group_builders:
            self.layer_batch_builder = group_builders[0]
        elif group_builders is None:
            self.layer_batch_builder = LayerBatchBuilder(
                token_database,
                page_size_bytes,
                num_layers,
                group_id=0,
            )
        # An explicitly empty builder list is for StoreLayerTask: its ranges
        # are already planned and must not be reinterpreted by a legacy layout.

    def delete_finished_stored_request(self, req_id: str):
        with self.done_task_lock:
            if req_id in self.stored_requests:
                del self.stored_requests[req_id]

    def build_shared_data(self, task: LayerTransferTask) -> SharedBlockData | None:
        """Pre-compute block rows shared by every layer in the task."""
        if self.group_builders is not None:
            builder = self.group_builders[task.group_id]
        else:
            builder = self.layer_batch_builder
        return builder.build_shared(task, is_save=True)

    def add_revoke_request(self, keys: list[str]) -> None:
        deduplicated_keys = tuple(dict.fromkeys(keys))
        if deduplicated_keys:
            self.add_request(_LayerRevokeTask(deduplicated_keys))

    def _remove_started_keys(self, keys: list[str]) -> None:
        with self._put_started_keys_lock:
            self._put_started_keys.difference_update(keys)

    def _revoke_range_keys(self, keys: list[str]) -> None:
        keys = list(dict.fromkeys(keys))
        if not keys:
            return
        try:
            results = require_aligned_batch_results("batch_revoke", keys, self.m_store.batch_revoke(keys))
            if any(result != 0 for result in results):
                logger.error("Layerwise backend revoke failed keys=%s results=%s", keys, results)
        except Exception as exc:
            logger.error("Layerwise backend revoke raised keys=%s error=%s", keys, exc)
        finally:
            self._remove_started_keys(keys)
            if self._session_tracker is not None:
                self._session_tracker.revoke_put_keys(keys)

    def _handle_range_request(self, req_meta: LayerRangeReqMeta, final_group_layer: bool | None = None) -> None:
        layer_id = req_meta.layer_id
        if self._active_put_keys is None or layer_id == 0:
            self._active_put_keys = set(req_meta.keys)
        assert self._active_put_keys is not None
        active_indices = [index for index, key in enumerate(req_meta.keys) if key in self._active_put_keys]
        active_keys = [req_meta.keys[index] for index in active_indices]
        if active_keys:
            self.sync_save_events[layer_id].synchronize()
            active_buffers = [req_meta.all_buffers[index] for index in active_indices]
            active_sizes = [req_meta.all_sizes[index] for index in active_indices]
            active_offsets = [req_meta.all_offsets[index] for index in active_indices]
            buffers, sizes, offsets = self._normalize_transfer_ranges(
                active_keys, active_buffers, active_sizes, active_offsets
            )
            malformed = False
            try:
                results = require_aligned_batch_results(
                    "batch_copy_put", active_keys, self.m_store.batch_copy_put(active_keys, buffers, sizes, offsets)
                )
            except BatchResultShapeError as exc:
                logger.error("Invalid batch_copy_put results at layer %d: %s", layer_id, exc)
                malformed = True
                results = [-1] * len(active_keys)
            _emit_range_debug_event("save", layer_id, active_sizes, active_offsets, results)
            failed_keys = [key for key, result in zip(active_keys, results, strict=True) if result < 0]
            if failed_keys:
                if not malformed:
                    _log_range_failure("PUT", self.tp_rank, req_meta, active_keys, results, len(failed_keys))
                self._revoke_range_keys(failed_keys)
                self._active_put_keys.difference_update(failed_keys)

        if not (layer_id == self.final_layer_id if final_group_layer is None else final_group_layer):
            return
        active_keys = [key for key in req_meta.keys if key in self._active_put_keys]
        if active_keys:
            malformed = False
            try:
                commit_results = require_aligned_batch_results(
                    "batch_commit", active_keys, self.m_store.batch_commit(active_keys)
                )
                _emit_commit_debug_event(layer_id, len(active_keys), commit_results)
            except BatchResultShapeError as exc:
                logger.error("Invalid batch_commit results at layer %d: %s", layer_id, exc)
                malformed = True
                commit_results = [-1] * len(active_keys)
            except Exception:
                self._revoke_range_keys(active_keys)
                raise
            failed_keys = [key for key, result in zip(active_keys, commit_results, strict=True) if result != 0]
            if failed_keys:
                if not malformed:
                    _log_range_failure("COMMIT", self.tp_rank, req_meta, active_keys, commit_results, len(failed_keys))
                self._revoke_range_keys(failed_keys)
            committed_keys = [key for key, result in zip(active_keys, commit_results, strict=True) if result == 0]
            if self._session_tracker is not None:
                self._session_tracker.commit_put_keys(committed_keys)
            self._remove_started_keys(active_keys)
        self._active_put_keys = None

    def _handle_range_layer_tasks(self, transfer_tasks: list[LayerTransferTask]) -> None:
        layer_id = transfer_tasks[0].layer_id
        try:
            for task in transfer_tasks:
                shared = task.shared_block_data
                if shared is None:
                    raise RuntimeError("Layerwise range save requires shared block metadata")
                builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
                req_meta = builder.build_addrs(shared, task.layer_idx_in_group)
                if not isinstance(req_meta, LayerRangeReqMeta):
                    raise TypeError(f"Expected layerwise range metadata, got {type(req_meta).__name__}")
                req_meta.layer_id = layer_id
                self._active_put_keys = self._group_put_keys.get(task.group_id)
                try:
                    self._handle_range_request(req_meta, task.final_group_layer or layer_id == self.final_layer_id)
                finally:
                    self._group_put_keys[task.group_id] = self._active_put_keys
                for req_id in req_meta.req_ids:
                    self.dec_stored_request(req_id)
                    if self.try_finish_and_delete_stored_request(req_id):
                        self.set_finished_request(req_id)
        except Exception as exc:
            self._fatal_error = exc
            # All started objects belong to the failed forward step, including
            # groups whose first physical layer has not been visited yet.
            with self._put_started_keys_lock:
                keys_to_revoke = list(self._put_started_keys)
            self._revoke_range_keys(keys_to_revoke)
            self._group_put_keys.clear()
            raise
        finally:
            self.layer_save_finished_events[layer_id].set()
            transfer_tasks.clear()
            self.request_queue.task_done()

    def _handle_request(  # type: ignore[override]
        self, request: list[LayerTransferTask] | _LayerRevokeTask | StoreLayerTask
    ):
        if isinstance(request, StoreLayerTask):
            try:
                request.ready.synchronize()
                request.io.copy_save_layer(request.sessions, request.owners, self._send_layer_vectors)
            except Exception as error:
                # Publish failure before task_done wakes a draining caller.
                self._fatal_error = error
                raise
            finally:
                self.request_queue.task_done()
            return
        if isinstance(request, _LayerRevokeTask):
            try:
                self._revoke_range_keys(list(request.keys))
            finally:
                self.request_queue.task_done()
            return
        if not request:
            self.request_queue.task_done()
            return
        if request[0].use_key_major_ranges:
            self._handle_range_layer_tasks(request)
            return
        layer_id = request[0].layer_id
        try:
            if not self._copy_gva_layers(request):
                self.save_disabled.set()
                if self.raise_on_transfer_failure:
                    self._mark_failed_requests([br.request for task in request for br in task.block_ranges])
                # WRITE_FAIL removes the key even if batch_alloc returned
                # an existing allocation. Leave unpublished writes for eviction
                # after their lease expires instead of deleting shared keys.
                self.write_results.clear()
                for task in request:
                    task.write_finish_keys.clear()
        except Exception as exc:
            self._fatal_error = exc
            raise
        finally:
            for task in request:
                req_ids = [br.request.req_id for br in task.block_ranges]
                if not req_ids and task.shared_block_data is not None:
                    req_ids = task.shared_block_data.req_ids
                for req_id in req_ids:
                    self.dec_stored_request(req_id)
                    if self.try_finish_and_delete_stored_request(req_id):
                        self.set_finished_request(req_id)
            self.layer_save_finished_events[layer_id].set()
            request.clear()
            self.request_queue.task_done()

    def configure_nds_padding(self, pad_src_addr: int) -> None:
        """Enable the padding writes; ``pad_src_addr`` is a registered zeroed HBM buffer."""
        self._nds_pad_src_addr = int(pad_src_addr)

    def configure_host_put(self, kv_ranges: list[tuple[int, int, torch.Tensor]]) -> None:
        """Enable host-assembled object writes (see ``_host_put``).

        ``kv_ranges`` are (start, end, flat uint8 view) of every registered KV cache
        tensor, as handed to the receiver for NDS staging.
        """
        self._host_put = False
        self._host_drop_objects()
        builders = list(self.group_builders) if self.group_builders else [self.layer_batch_builder]
        # Every KV cache group allocates its own objects (base GVA, size); only DCP
        # splits one object into per-rank shards (layer_byte_offset != 0), which a
        # per-rank host copy would overwrite at flush time.
        offsets = sorted({builder.layer_byte_offset for builder in builders})
        if kv_ranges and offsets != [0]:
            logger.warning(
                "[NDS] host-assembled object writes disabled: groups=%d layer_byte_offset=%s", len(builders), offsets
            )
            return
        self._host_kv_ranges = sorted(kv_ranges, key=lambda item: item[0])
        self._host_range_starts = [start for start, _, _ in self._host_kv_ranges]
        self._host_put = bool(self._host_kv_ranges)
        if self._host_put:
            logger.info(
                "[NDS] host-assembled object writes enabled: kv_ranges=%d (one H2G row per object)",
                len(self._host_kv_ranges),
            )

    def _host_drop_objects(self) -> None:
        """Forget every staged object (failed/aborted step: nothing was published)."""
        self._host_objects.clear()
        self._host_staged_bytes = 0

    def _host_kv_slice(self, addr: int, length: int) -> torch.Tensor | None:
        index = bisect.bisect_right(self._host_range_starts, addr) - 1
        if index < 0:
            return None
        start, end, flat = self._host_kv_ranges[index]
        if addr + length > end:
            return None
        return flat[addr - start : addr - start + length]

    @staticmethod
    def _host_object_bytes(builder: LayerBatchBuilder) -> int:
        return builder.layer_byte_offset + builder.shard_bytes + builder.nds_pad_bytes

    def _host_put_layer(self, transfer_tasks: list[LayerTransferTask]) -> int:
        """Gather this layer's slices of every allocated object into host object copies."""
        copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        try:
            return self._host_gather_layer(transfer_tasks, copies)
        except Exception:
            # Never let the new path kill the sending thread: fail this layer like a
            # failed batch_copy and keep the native path for the rest of the run.
            logger.exception("[NDS] host object gather failed; falling back to native copies")
            self._host_put = False
            self._host_drop_objects()
            return -1

    def _host_gather_layer(
        self, transfer_tasks: list[LayerTransferTask], copies: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> int:
        """Body of ``_host_put_layer``: fill ``copies`` with (host view, HBM view) pairs."""
        for task in transfer_tasks:
            shared = task.shared_block_data
            # Tasks with nothing allocated this layer are routine (every block
            # already in the pool); the native path skips them via empty arrays.
            if shared is None or shared.block_gvas_arr is None or shared.block_gvas_arr.size == 0:
                continue
            builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
            req_meta = builder.build_addrs(shared, task.layer_idx_in_group)
            if not isinstance(req_meta, LayerBatchReqMeta):
                raise TypeError(f"Expected GVA layer metadata, got {type(req_meta).__name__}")
            if req_meta.gvas_array.size == 0:
                continue
            object_bytes = self._host_object_bytes(builder)
            gvas = np.asarray(req_meta.gvas_array).reshape(len(shared.block_gvas_arr), -1)
            addrs = np.asarray(req_meta.addr_array).reshape(gvas.shape)
            sizes = np.asarray(req_meta.size_array).reshape(gvas.shape)
            for row, base in enumerate(shared.block_gvas_arr.tolist()):
                if base <= 0:
                    continue
                host = self._host_objects.get(base)
                if host is None:
                    if (
                        len(self._host_objects) >= _HOST_OBJECT_CAP
                        or self._host_staged_bytes + object_bytes > _HOST_STAGING_BYTES_CAP
                    ):
                        logger.error(
                            "[NDS] host object staging full: objects=%d bytes=%d; step fails",
                            len(self._host_objects),
                            self._host_staged_bytes,
                        )
                        return -1
                    host = self._host_objects[base] = np.zeros(object_bytes, dtype=np.uint8)
                    self._host_staged_bytes += object_bytes
                for entry in range(gvas.shape[1]):
                    offset = int(gvas[row, entry]) - base
                    size = int(sizes[row, entry])
                    if size <= 0 or offset < 0 or offset + size > host.size:
                        logger.error(
                            "[NDS] host object layout mismatch: base=%d offset=%d size=%d object=%d",
                            base,
                            offset,
                            size,
                            host.size,
                        )
                        return -1
                    source = self._host_kv_slice(int(addrs[row, entry]), size)
                    if source is None:
                        logger.error(
                            "[NDS] HBM address 0x%x (%d B) is outside the registered KV ranges",
                            int(addrs[row, entry]),
                            size,
                        )
                        return -1
                    copies.append((torch.from_numpy(host[offset : offset + size]), source))
        if copies:
            # A dedicated stream: a copy on the worker's current stream would wait
            # for the compute already queued there and serialize compute and save.
            stream = self._host_copy_stream()
            if stream is None:
                for destination, source in copies:
                    destination.copy_(source)
            else:
                try:
                    with torch.npu.stream(stream):
                        for destination, source in copies:
                            destination.copy_(source, non_blocking=True)
                    stream.synchronize()
                except Exception:
                    # e.g. the runtime rejects async copies into pageable memory:
                    # redo this layer synchronously and never use the stream again.
                    logger.exception("[NDS] async D2H gather failed; falling back to synchronous copies")
                    self._host_stream = False
                    for destination, source in copies:
                        destination.copy_(source)
        gathered = len(copies)
        self.host_put_stats["layers"] += 1
        self.host_put_stats["d2h_rows"] += gathered
        return 0

    def _host_copy_stream(self) -> torch.npu.Stream | None:
        """The dedicated D2H stream, ``None`` for host tensors or when creation failed."""
        if self._host_stream is None:
            device = self._host_kv_ranges[0][2].device
            if device.type == "npu":
                try:
                    with torch.npu.device(device):
                        self._host_stream = torch.npu.Stream(device=device)
                except Exception:
                    logger.exception("[NDS] D2H stream creation failed; gathering on the current stream")
                    self._host_stream = False
            else:
                self._host_stream = False
        return self._host_stream or None

    def _host_put_flush(self, transfer_tasks: list[LayerTransferTask]) -> bool:
        """Write every finished host object into its pool object with one H2G row each.

        Runs once per step, in the final layer's call: every object staged so far
        (all KV cache groups) has all of its layers gathered by now.
        """
        if not any(task.write_finish_keys for task in transfer_tasks):
            return True
        bases = list(self._host_objects)
        if not bases:
            return True
        objects = [self._host_objects.pop(base) for base in bases]
        self._host_staged_bytes -= sum(obj.size for obj in objects)
        started = time.perf_counter()
        try:
            res = self._batch_copy(
                np.asarray(bases, dtype=np.int64),
                np.asarray([obj.ctypes.data for obj in objects], dtype=np.int64),
                np.asarray([obj.size for obj in objects], dtype=np.int64),
                _MEMCACHE_COPY_H2G,
            )
        except Exception:
            logger.exception("[NDS] host object write raised; objects not published")
            return False
        self.host_put_stats["objects"] += len(objects)
        self.host_put_stats["flush_ms"] += (time.perf_counter() - started) * 1000.0
        self._log_slow_copy("host-put(H2G)", -1, len(objects), started)
        if res != 0:
            logger.error("[NDS] host object write failed: objects=%d res=%d", len(objects), res)
            return False
        if not self.nds_pad_stats.get("logged") and objects:
            self.nds_pad_stats["logged"] = 1
            logger.info(
                "[NDS] host-assembled object write: first batch of %d object(s) (%d B each)",
                len(objects),
                objects[0].size,
            )
        return True

    def _copy_nds_padding(self, transfer_tasks: list[LayerTransferTask]) -> bool:
        """Zero the 512B-alignment tail of every object published in this step.

        The tail is never read back, but the object must be fully written so no stale
        pool memory is persisted to SSD. Objects that need no padding are skipped.
        """
        if not self._nds_pad_src_addr:
            return True
        pad_gvas: list[np.ndarray] = []
        pad_len = 0
        for task in transfer_tasks:
            if not task.write_finish_keys or task.shared_block_data is None:
                continue
            builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
            req_meta = builder.build_addrs(task.shared_block_data, task.layer_idx_in_group)
            pad = builder.nds_pad_copies(req_meta.gvas_array, task.layer_idx_in_group)
            if pad is None:
                continue
            gvas, pad_len = pad
            pad_gvas.append(gvas)
        if not pad_gvas:
            return True
        gvas_array = np.concatenate(pad_gvas)
        res = self._batch_copy(gvas_array, [self._nds_pad_src_addr] * gvas_array.size, [pad_len] * gvas_array.size, 0)
        if res != 0:
            logger.error("NDS object padding copy failed: objects=%d pad=%d res=%s", gvas_array.size, pad_len, res)
            return False
        self.nds_pad_stats["objects"] = self.nds_pad_stats.get("objects", 0) + int(gvas_array.size)
        if not self.nds_pad_stats.get("logged"):
            self.nds_pad_stats["logged"] = 1
            logger.info(
                "[NDS] object padding: first pad write of %d bytes for %d object(s) (512B-aligned objects for NDS)",
                pad_len,
                int(gvas_array.size),
            )
        return True

    def _send_layer_vectors(self, gvas, addresses, sizes):
        return self._batch_copy(gvas, addresses, sizes, 0)

    _log_slow_copy = staticmethod(_log_slow_native_copy)

    def _copy_gva_layers(self, transfer_tasks: list[LayerTransferTask]) -> bool:
        if self.save_disabled.is_set():
            return False
        physical_layer = transfer_tasks[0].layer_id
        has_any_save = False
        all_gvas = []
        all_addrs = []
        all_sizes = []
        all_save_keys: list[str] = []
        write_finish_keys: list[str] = []
        for task in transfer_tasks:
            shared = task.shared_block_data
            if shared is None:
                continue
            has_any_save = True
            builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
            req_meta = builder.build_addrs(shared, task.layer_idx_in_group)
            if not isinstance(req_meta, LayerBatchReqMeta):
                raise TypeError(f"Expected GVA layer metadata, got {type(req_meta).__name__}")
            all_save_keys.extend(shared.save_keys)
            write_finish_keys.extend(task.write_finish_keys)
            all_gvas.append(req_meta.gvas_array)
            all_addrs.append(req_meta.addr_array)
            all_sizes.append(req_meta.size_array)
        if has_any_save:
            self.sync_save_events[physical_layer].synchronize()
            gvas_array = np.concatenate(all_gvas) if len(all_gvas) > 1 else all_gvas[0]
            addr_array = np.concatenate(all_addrs) if len(all_addrs) > 1 else all_addrs[0]
            size_array = np.concatenate(all_sizes) if len(all_sizes) > 1 else all_sizes[0]
            if getattr(self, "_host_put", False):
                started = time.perf_counter()
                res = self._host_put_layer(transfer_tasks)
                self._log_slow_copy("save(D2H gather)", physical_layer, 0, started)
                if res != 0:
                    self._host_put = False  # fall back to the native per-row copies
                    self._host_drop_objects()
            else:
                rows = positive_gva_rows(gvas_array, addr_array, size_array)
                if rows is not None:
                    started = time.perf_counter()
                    res = self._batch_copy(rows[0], rows[1], rows[2], 0)
                    self._log_slow_copy("save(L2G)", physical_layer, len(rows[0]), started)
                else:
                    # Every row is unallocated (nothing to store this layer).
                    res = 0
            if res != 0:
                return False
            if self.save_disabled.is_set():
                self._host_drop_objects()
                return False
            if all_save_keys:
                save_keys = list(dict.fromkeys(all_save_keys))
                for key in save_keys:
                    self.write_results[key] = self.write_results.get(key, 0) or res
            if write_finish_keys:
                # Host-assembled objects are already padded with zeros in host memory.
                if getattr(self, "_host_put", False):
                    if not self._host_put_flush(transfer_tasks):
                        return False
                elif not self._copy_nds_padding(transfer_tasks):
                    return False
            if write_finish_keys:
                finish_keys = list(dict.fromkeys(write_finish_keys))
                if any(self.write_results.pop(key, None) != 0 for key in finish_keys):
                    logger.error("Memcache publication lacks successful copies: keys=%s", finish_keys)
                    return False
                # A failed publication response does not prove WRITE_OK failed
                # remotely. Never compensate it with WRITE_FAIL (key removal).
                for task in transfer_tasks:
                    task.write_finish_keys.clear()
                finish_results = self.m_store.batch_write_finish(finish_keys, [0] * len(finish_keys))
                if (
                    finish_results is None
                    or len(finish_results) != len(finish_keys)
                    or any(result != 0 for result in finish_results)
                ):
                    logger.error("Memcache write publication failed: keys=%s results=%s", finish_keys, finish_results)
                    return False
        return True


class KVCacheStoreLayerRecvingThread(KVTransferThread):
    def __init__(
        self,
        m_store: Backend,
        token_database: ChunkedTokenDatabase,
        block_size: int | list[int],
        tp_rank: int,
        dcp_size: int,
        page_size_bytes: int,
        ready_event: threading.Event,
        layer_load_finished_events: list[threading.Event],
        layer_save_finished_events: list[threading.Event],
        sync_save_events: list[torch.npu.Event],
        num_layers: int,
        group_builders: list[LayerBatchBuilder] | None = None,
        external_slot_release_waiter: Callable[[int], None] | None = None,
        save_failure_checker: Callable[[], None] | None = None,
        invalid_block_ids: set[int] | None = None,
        invalid_block_ids_lock: threading.Lock | None = None,
        load_abort_event: threading.Event | None = None,
        load_session_lock: threading.Lock | None = None,
    ):
        super().__init__(
            m_store,
            token_database,
            block_size,
            tp_rank,
            dcp_size,
            ready_event,
            name="KVCacheStoreLayerRecvingThread",
        )
        self.layer_load_finished_events = layer_load_finished_events
        self.layer_save_finished_events = layer_save_finished_events
        self.sync_save_events = sync_save_events
        self.final_layer_id = num_layers - 1
        self.external_slot_release_waiter = external_slot_release_waiter
        self.save_failure_checker = save_failure_checker
        self._invalid_block_ids = invalid_block_ids if invalid_block_ids is not None else set()
        self._invalid_block_ids_lock = invalid_block_ids_lock or threading.Lock()
        self._load_abort_event = load_abort_event or threading.Event()
        self._load_session_lock = load_session_lock or threading.Lock()
        self._active_load_indices: set[int] | None = None
        self._group_load_indices: dict[int, tuple[SharedBlockData, set[int] | None]] = {}
        # NDS direct-load state; only active after configure_nds_staging().
        self._nds_staging_flat: torch.Tensor | None = None
        self._nds_staging_addr = 0
        self._nds_staging_bytes = 0
        self._nds_range_starts: list[int] = []
        self._nds_kv_ranges: list[tuple[int, int, torch.Tensor]] = []
        self._nds_copy_stream: torch.npu.Stream | None = None
        self._nds_copy_event: torch.npu.Event | None = None
        # (key, block_id) rows already placed into the KV caches for the current step.
        self._nds_placed_step: int | None = None
        self._nds_placed_rows: set[tuple[str, int]] = set()
        self.nds_stats = {"steps": 0, "waves": 0, "objects": 0, "bytes": 0, "failed_objects": 0, "entries": 0}
        # Vectorized staging -> KV cache scatter (see _nds_scatter_objects).
        self._nds_vector_scatter = True
        self._nds_aranges: dict[int, torch.Tensor] = {}
        self.group_builders: list[LayerBatchBuilder] | None = group_builders
        if group_builders:
            self.layer_batch_builder = group_builders[0]
        elif group_builders is None:
            self.layer_batch_builder = LayerBatchBuilder(
                token_database,
                page_size_bytes,
                num_layers,
                group_id=0,
            )

    def configure_nds_staging(self, staging: torch.Tensor, kv_ranges: list[tuple[int, int, torch.Tensor]]) -> None:
        """Enable NDS direct loads: whole SSD objects land in ``staging`` (HBM, uint8).

        ``kv_ranges`` are (start, end, flat uint8 view) of every registered KV cache
        tensor; copies address them by byte, so any cache entry layout works.
        """
        self._nds_staging_flat = staging
        self._nds_staging_addr = staging.data_ptr()
        self._nds_staging_bytes = staging.numel()
        self._nds_kv_ranges = sorted(kv_ranges, key=lambda item: item[0])
        self._nds_range_starts = [start for start, _, _ in self._nds_kv_ranges]
        self._nds_copy_stream = torch.npu.Stream()
        self._nds_copy_event = torch.npu.Event()
        logger.info(
            "[NDS] layerwise direct load enabled: staging=%d bytes at 0x%x, kv_ranges=%d",
            self._nds_staging_bytes,
            self._nds_staging_addr,
            len(self._nds_kv_ranges),
        )

    _log_slow_copy = staticmethod(_log_slow_native_copy)

    def _nds_kv_slice(self, addr: int, length: int) -> torch.Tensor | None:
        """Flat uint8 view of ``length`` bytes at HBM byte address ``addr``."""
        index = bisect.bisect_right(self._nds_range_starts, addr) - 1
        if index < 0:
            return None
        start, end, flat = self._nds_kv_ranges[index]
        if addr + length > end:
            return None
        return flat[addr - start : addr - start + length]

    def _nds_pack_wave(self, pending: dict[str, int]) -> list[tuple[str, int]]:
        """Pick as many pending objects (key -> bytes) as fit the staging buffer.

        Objects are stacked with 512-byte alignment; a single object larger than
        the whole buffer is still returned so the caller reports it explicitly.
        """
        wave: list[tuple[str, int]] = []
        used = 0
        for key, size in pending.items():
            offset = (used + _NDS_ALIGN_BYTES - 1) // _NDS_ALIGN_BYTES * _NDS_ALIGN_BYTES
            if wave and offset + size > self._nds_staging_bytes:
                continue
            wave.append((key, size))
            used = offset + size
        return wave

    def _nds_read_wave(self, wave: list[tuple[str, int]]) -> dict[str, int]:
        """Read whole SSD-only objects into staging; key -> offset or -1."""
        offsets: dict[str, int] = {}
        used = 0
        keys: list[str] = []
        addrs: list[int] = []
        sizes: list[int] = []
        for key, size in wave:
            offset = (used + _NDS_ALIGN_BYTES - 1) // _NDS_ALIGN_BYTES * _NDS_ALIGN_BYTES
            offsets[key] = offset
            used = offset + size
            keys.append(key)
            addrs.append(self._nds_staging_addr + offset)
            sizes.append(size)
        codes = self.m_store.batch_get_into_hbm(keys, addrs, sizes)
        if codes is None or len(codes) != len(keys):
            codes = [-1] * len(keys)
        for key, code in zip(keys, codes, strict=True):
            code = int(code)
            if code != 0:
                offsets[key] = -1
                self.nds_stats["failed_objects"] = self.nds_stats.get("failed_objects", 0) + 1
                logger.error("[NDS] direct read failed key=%s code=%d (%s)", key, code, _MMC_CODE_NAMES.get(code, ""))
        self.nds_stats["objects"] = self.nds_stats.get("objects", 0) + len(keys) - sum(1 for c in codes if int(c) != 0)
        self.nds_stats["bytes"] = self.nds_stats.get("bytes", 0) + sum(sizes)
        return offsets

    def _nds_arange(self, length: int, device: torch.device) -> torch.Tensor:
        aranges = getattr(self, "_nds_aranges", None)
        if aranges is None:
            aranges = self._nds_aranges = {}
        aranges = self._nds_aranges
        cached = aranges.get(length)
        if cached is None:
            if len(aranges) > 64:
                aranges.clear()
            cached = aranges[length] = torch.arange(length, dtype=torch.int64, device=device)
        return cached

    def _nds_scatter_objects(
        self,
        builder: LayerBatchBuilder,
        blocks: list[tuple[str, int, int, str]],
        offsets: dict[str, int],
        placed: set[tuple[str, int]],
    ) -> bool:
        """Vectorized placement: one gather + one indexed store per (layer, cache entry).

        The per-row ``copy_`` loop costs ~60 us per (object, layer, entry) call, i.e.
        ~1 s for a 900-object prefix; here every object of one (layer, entry) is
        moved by two indexed tensor ops.
        """
        staging = self._nds_staging_flat
        device = staging.device
        rows = [(offsets[key], block_id) for key, _size, block_id, _req_id in blocks if offsets.get(key, -1) >= 0]
        if not rows:
            return True
        placed.update((key, block_id) for key, _size, block_id, _req_id in blocks if offsets.get(key, -1) >= 0)
        bases = np.asarray([base for base, _ in rows], dtype=np.int64)
        block_ids = np.asarray([block for _, block in rows], dtype=np.int64)
        num_layers = len(builder._layer_cache_entry_offsets_np) - 1
        for layer_idx in range(num_layers):
            n_entries, object_offsets, entry_lens = builder.ssd_layer_layout(layer_idx)
            first = int(builder._layer_cache_entry_offsets_np[layer_idx])
            layer_base_addrs = builder._kv_caches_base_addr_np[first : first + n_entries]
            layer_block_stride = builder._block_stride_np[first : first + n_entries]
            addrs = layer_base_addrs[None, :] + block_ids[:, None] * layer_block_stride[None, :]  # (N, E)
            for entry in range(n_entries):
                length = int(entry_lens[entry])
                if length <= 0:
                    continue
                src_off = bases + int(object_offsets[entry])
                dst = addrs[:, entry]
                arange = self._nds_arange(length, device)
                src_idx = torch.from_numpy(src_off).to(device)[:, None] + arange[None, :]
                values = staging[src_idx]  # (N, length) gather
                # Every destination of one (layer, entry) is base + block_id * stride
                # inside one cache tensor, so all rows share one registered range.
                found = False
                for range_start, range_end, flat in self._nds_kv_ranges:
                    if not (range_start <= dst[0] and dst[0] + length <= range_end):
                        continue
                    found = bool(np.all((dst >= range_start) & (dst + length <= range_end)))
                    if found:
                        dst_idx = torch.from_numpy(dst - range_start).to(device)[:, None] + arange[None, :]
                        flat[dst_idx] = values
                        self.nds_stats["entries"] = self.nds_stats.get("entries", 0) + len(rows)
                    break
                if not found:
                    logger.error("[NDS] KV cache address outside registered tensors; failing the layer load")
                    return False
        return True

    def _nds_place_objects(
        self,
        jobs: list[tuple[LayerBatchBuilder, list[tuple[str, int, int, str]]]],
        offsets: dict[str, int],
    ) -> bool:
        """Scatter every placed object from staging into all layers of its blocks.

        A layerwise object holds all layers of one (group, block), so one read
        serves the whole group; the per-layer HBM copies are byte-addressed and
        therefore independent of the cache entry dtype.
        """
        assert self._nds_copy_stream is not None and self._nds_copy_event is not None
        staging = self._nds_staging_flat
        bad_addr = False
        placed: set[tuple[str, int]] = set()
        if staging.device.type == "npu" and getattr(self, "_nds_vector_scatter", True):
            bad_addr = False
            try:
                with torch.npu.device(staging.device), torch.npu.stream(self._nds_copy_stream):
                    for builder, blocks in jobs:
                        bad_addr |= not self._nds_scatter_objects(builder, blocks, offsets, placed)
                self._nds_copy_event.record(self._nds_copy_stream)
                self._nds_copy_event.synchronize()
            except Exception:
                # e.g. an unsupported indexed op on this runtime: redo the wave with
                # the per-row copies (they rewrite every entry) and never use it again.
                logger.exception("[NDS] vectorized scatter failed; falling back to per-row copies")
                self._nds_vector_scatter = False
                placed.clear()
            else:
                if bad_addr:
                    logger.error("[NDS] KV cache address outside registered tensors; failing the layer load")
                    return False
                self._nds_placed_rows.update(placed)
                return True
        with torch.npu.device(staging.device), torch.npu.stream(self._nds_copy_stream):
            for builder, blocks in jobs:
                num_layers = len(builder._layer_cache_entry_offsets_np) - 1
                for layer_idx in range(num_layers):
                    n_entries, object_offsets, entry_lens = builder.ssd_layer_layout(layer_idx)
                    for key, _size, block_id, _req_id in blocks:
                        base = offsets.get(key)
                        if base is None or base < 0:
                            continue
                        placed.add((key, block_id))
                        addrs = builder.ssd_block_addrs(layer_idx, block_id)
                        for entry in range(n_entries):
                            length = int(entry_lens[entry])
                            if length <= 0:
                                continue
                            src_offset = base + int(object_offsets[entry])
                            src = staging[src_offset : src_offset + length]
                            dst = self._nds_kv_slice(int(addrs[entry]), length)
                            if dst is None:
                                bad_addr = True
                                continue
                            dst.copy_(src, non_blocking=True)
                            self.nds_stats["entries"] = self.nds_stats.get("entries", 0) + 1
            self._nds_copy_event.record(self._nds_copy_stream)
        self._nds_copy_event.synchronize()
        if bad_addr:
            logger.error("[NDS] KV cache address outside registered tensors; failing the layer load")
            return False
        self._nds_placed_rows.update(placed)
        return True

    def _nds_copy_layer(
        self, data: LayerLoadTask, task_metas: list[tuple[LayerTransferTask, Any]], layer_id: int
    ) -> bool:
        """Serve this step's SSD-only blocks from staging (NDS read + HBM->HBM copy).

        The memcache SDK reads whole objects only, and a layerwise object holds
        every layer of a block, so on the first layer that needs them the objects
        are read in staging-sized waves and scattered into *all* layers at once.
        Later layers of the same step find the keys placed and return at once.
        """
        if getattr(self, "_nds_staging_flat", None) is None:
            # NDS direct load disabled (or staging allocation failed): no-op.
            return True
        if self._nds_placed_step != data.step_seq:
            self._nds_placed_step = data.step_seq
            self._nds_placed_rows = set()
        jobs: list[tuple[LayerBatchBuilder, list[tuple[str, int, int, str]]]] = []
        pending: dict[str, int] = {}  # objects to read (deduplicated by key)
        num_rows = 0
        for task, _req_meta in task_metas:
            builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
            # Only tasks planned with SSD-only keys carry a non-empty plan; when the
            # feature is off (or a request has no SSD-only block) this stays None/empty
            # and nothing is read, so the non-NDS path is untouched.
            if not builder._task_has_ssd_plan(task):
                continue
            shared = task.shared_block_data
            if shared is None:
                # ``_copy_gva_layers`` builds per-task metadata without a shared
                # object for single-request tasks; derive the SSD rows the same way.
                shared = builder.build_shared(task, is_save=False)
            if shared is None or not shared.ssd_blocks:
                continue
            # Rows are (key, bytes, block_id, req_id): the same key may map to
            # different block_ids for different requests, so track per row.
            rows = [row for row in shared.ssd_blocks if (row[0], row[2]) not in self._nds_placed_rows]
            bad_layout = [key for key, size, _b, _r in rows if not builder.ssd_object_size_ok(int(size))]
            if bad_layout:
                logger.error(
                    "[NDS] layer %d: %d SSD-only object(s) have a size that does not match this worker's "
                    "object layout (shard_bytes=%d, layer_byte_offset=%d, first key=%s size=%d)",
                    layer_id,
                    len(bad_layout),
                    int(builder._block_len_np.sum()),
                    builder.layer_byte_offset,
                    bad_layout[0],
                    int(dict((r[0], r[1]) for r in rows)[bad_layout[0]]),
                )
                return False
            if rows:
                jobs.append((builder, rows))
                num_rows += len(rows)
                for key, size, _block_id, _req_id in rows:
                    pending[key] = int(size)
        if not pending:
            return True
        oversized = [key for key, size in pending.items() if size > self._nds_staging_bytes]
        if oversized:
            logger.error(
                "[NDS] layer %d: %d SSD-only object(s) exceed the %d-byte staging buffer (first key=%s); "
                "increase memcache_nds_staging_mb",
                layer_id,
                len(oversized),
                self._nds_staging_bytes,
                oversized[0],
            )
            return False
        started = time.perf_counter()
        total_bytes = sum(pending.values())
        num_objects = len(pending)
        waves = 0
        read_ms = 0.0
        place_ms = 0.0
        while pending:
            wave = self._nds_pack_wave(pending)
            t_read = time.perf_counter()
            offsets = self._nds_read_wave(wave)
            read_ms += (time.perf_counter() - t_read) * 1000.0
            waves += 1
            if any(offset < 0 for offset in offsets.values()):
                logger.error(
                    "[NDS] layer %d: %d/%d SSD-only object(s) unavailable; failing the layer load",
                    layer_id,
                    sum(1 for offset in offsets.values() if offset < 0),
                    len(wave),
                )
                return False
            t_place = time.perf_counter()
            placed_ok = self._nds_place_objects(jobs, offsets)
            place_ms += (time.perf_counter() - t_place) * 1000.0
            if not placed_ok:
                return False
            for key, _size in wave:
                del pending[key]
        self.nds_stats["steps"] = self.nds_stats.get("steps", 0) + 1
        self.nds_stats["waves"] = self.nds_stats.get("waves", 0) + waves
        logger.info(
            "[NDS] layer %d: %d block row(s) / %d SSD-only object(s), %d bytes in %d wave(s) "
            "placed for all layers in %.1f ms (read %.1f ms, scatter %.1f ms), stats=%s",
            layer_id,
            num_rows,
            num_objects,
            total_bytes,
            waves,
            (time.perf_counter() - started) * 1000,
            read_ms,
            place_ms,
            self.nds_stats,
        )
        return True

    def build_shared_data(self, task: LayerTransferTask) -> SharedBlockData | None:
        """Pre-compute block rows shared by every layer in the task."""
        if self.group_builders is not None:
            builder = self.group_builders[task.group_id]
        else:
            builder = self.layer_batch_builder
        return builder.build_shared(task, is_save=False)

    def _mark_invalid_transfer_task_blocks(self, transfer_tasks: list[LayerTransferTask]) -> None:
        block_ids: set[int] = set()
        for task in transfer_tasks:
            for block_range in task.block_ranges:
                request_block_ids = (
                    block_range.request.block_ids_by_group[task.group_id]
                    if task.group_id < len(block_range.request.block_ids_by_group)
                    else block_range.request.block_ids
                )
                start = max(0, block_range.start_block)
                end = min(block_range.end_block, len(request_block_ids))
                block_ids.update(request_block_ids[start:end])
                partial_index = block_range.partial_block_index
                if partial_index is not None and 0 <= partial_index < len(request_block_ids):
                    block_ids.add(request_block_ids[partial_index])
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(block_ids)

    def _mark_invalid_range_indices(self, req_meta: LayerRangeReqMeta, indices: list[int]) -> None:
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(req_meta.block_ids[index] for index in indices)

    def _handle_range_request(self, req_meta: LayerRangeReqMeta, shared: SharedBlockData) -> None:
        layer_id = req_meta.layer_id
        if self._active_load_indices is None or layer_id == 0:
            self._active_load_indices = set(range(len(req_meta.keys)))
        assert self._active_load_indices is not None
        # Read the abort flag once: this comprehension covers every key of the
        # layer, so an is_set() per key is pure overhead in the receive thread.
        active_indices: range | list[int]
        if self._load_abort_event.is_set():
            active_indices = []
            active_keys = []
        elif len(self._active_load_indices) == len(req_meta.keys):
            # The shared row ordering is fixed for the group in this step.
            # Keep all rows together until a failed read removes an index.
            active_indices = range(len(req_meta.keys))
            active_keys = req_meta.keys
            active_buffers = req_meta.all_buffers
            active_sizes = req_meta.all_sizes
            active_offsets = req_meta.all_offsets
        else:
            active_indices = [index for index in range(len(req_meta.keys)) if index in self._active_load_indices]
            active_keys = [req_meta.keys[index] for index in active_indices]
            active_buffers = [req_meta.all_buffers[index] for index in active_indices]
            active_sizes = [req_meta.all_sizes[index] for index in active_indices]
            active_offsets = [req_meta.all_offsets[index] for index in active_indices]
        if active_keys:
            buffers, sizes, offsets = self._normalize_transfer_ranges(
                active_keys, active_buffers, active_sizes, active_offsets
            )
            # Session cleanup on the worker thread must wait for an
            # in-flight range read. Recheck abort under the same lock so
            # a queued batch cannot start after cleanup closed the session.
            malformed = False
            try:
                with self._load_session_lock:
                    if self._load_abort_event.is_set():
                        return
                    batch_results = self.m_store.batch_copy_get(active_keys, buffers, sizes, offsets)
                results = require_aligned_batch_results("batch_copy_get", active_keys, batch_results)
            except BatchResultShapeError as exc:
                logger.error("Invalid batch_copy_get results at layer %d: %s", layer_id, exc)
                malformed = True
                results = [-1] * len(active_keys)
            _emit_range_debug_event("load", layer_id, active_sizes, active_offsets, results)
            failed_indices = [index for index, result in zip(active_indices, results, strict=True) if result < 0]
            if failed_indices:
                if not malformed:
                    _log_range_failure("GET", self.tp_rank, req_meta, active_keys, results, len(failed_indices))
                self._mark_invalid_range_indices(req_meta, failed_indices)
                self._active_load_indices.difference_update(failed_indices)

        if layer_id == self.final_layer_id:
            for req_id, is_last_chunk in zip(req_meta.req_ids, shared.is_last_chunks, strict=True):
                if is_last_chunk:
                    self.set_finished_request(req_id)
            self._active_load_indices = None

    def _wait_for_reuse_saves(self, data: LayerLoadTask) -> bool:
        for source in data.wait_for_save_layers:
            if not self._wait_for_event(self.layer_save_finished_events[source], self.save_failure_checker):
                return False
            if self.save_failure_checker is not None:
                self.save_failure_checker()
            # Saves record this event at the layer end, after compute has read
            # the cache. Even a source with no PUT tasks must finish that work
            # before a future layer can overwrite its shared buffer.
            self.sync_save_events[source].synchronize()
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(source)
        return True

    def _handle_range_layer_task(self, data: LayerLoadTask) -> None:
        layer_id = data.layer_id
        try:
            if data.compute_boundary is not None:
                data.compute_boundary.synchronize()
            if not self._wait_for_reuse_saves(data):
                return

            if data.load_gate is not None:
                if not self._wait_for_event(data.load_gate):
                    return
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            for task in data.transfer_tasks:
                shared = task.shared_block_data
                if shared is None:
                    raise RuntimeError("Layerwise range load requires shared block metadata")
                builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
                req_meta = builder.build_addrs(shared, task.layer_idx_in_group)
                if not isinstance(req_meta, LayerRangeReqMeta):
                    raise TypeError(f"Expected layerwise range metadata, got {type(req_meta).__name__}")
                if data.merged_layer_tasks:
                    # The shared metadata fixes the key order. Extend each
                    # key's destination ranges with the following layers.
                    sizes = req_meta.all_sizes[0].copy()
                    offsets = req_meta.all_offsets[0].copy()
                    for next_task in data.merged_layer_tasks:
                        assert next_task.shared_block_data is shared
                        next_meta = builder.build_addrs(shared, next_task.layer_idx_in_group)
                        if not isinstance(next_meta, LayerRangeReqMeta):
                            raise TypeError(f"Expected layerwise range metadata, got {type(next_meta).__name__}")
                        for buffers, next_buffers in zip(req_meta.all_buffers, next_meta.all_buffers, strict=True):
                            buffers.extend(next_buffers)
                        sizes.extend(next_meta.all_sizes[0])
                        offsets.extend(next_meta.all_offsets[0])
                    req_meta.all_sizes = [sizes] * len(req_meta.keys)
                    req_meta.all_offsets = [offsets] * len(req_meta.keys)
                req_meta.layer_id = layer_id
                # Resident and shared layers can select different requests within one group.
                previous = self._group_load_indices.get(task.group_id)
                self._active_load_indices = previous[1] if previous is not None and previous[0] is shared else None
                self._handle_range_request(req_meta, shared)
                if task.final_group_layer:
                    self._group_load_indices.pop(task.group_id, None)
                else:
                    self._group_load_indices[task.group_id] = (shared, self._active_load_indices)
        except Exception as exc:
            self._fatal_error = exc
            if self._active_load_indices is not None:
                self._active_load_indices.clear()
            self._mark_invalid_transfer_task_blocks(data.transfer_tasks)
            self._load_abort_event.set()
            raise
        finally:
            for task in data.merged_layer_tasks:
                self.layer_load_finished_events[task.layer_id].set()
            if not self.layer_load_finished_events[layer_id].is_set():
                self.layer_load_finished_events[layer_id].set()
            self.request_queue.task_done()

    def _handle_request(  # type: ignore[override]
        self, data: LayerLoadTask | StoreLayerLoadTask
    ):
        if isinstance(data, StoreLayerLoadTask):
            try:
                if data.ready is not None:
                    data.ready.synchronize()
                with data.copy_lock:
                    for session in data.sessions:
                        data.io.copy(session, data.owners)
            except Exception as exc:
                self._fatal_error = exc
                raise
            finally:
                self.layer_load_finished_events[data.layer_id].set()
                self.request_queue.task_done()
            return
        if data.transfer_tasks and data.transfer_tasks[0].use_key_major_ranges:
            self._handle_range_layer_task(data)
            return
        try:
            if not self._copy_gva_layers(data):
                self.load_disabled.set()
                self._mark_failed_requests([br.request for task in data.transfer_tasks for br in task.block_ranges])
        except Exception as exc:
            self._fatal_error = exc
            raise
        finally:
            self.layer_load_finished_events[data.layer_id].set()
            self.request_queue.task_done()

    def _copy_gva_layers(self, data: LayerLoadTask) -> bool:
        # Layerwise threads only run when the worker-side
        # protocol gate is on; every store call below sits on the Backend ABC.
        transfer_tasks = data.transfer_tasks
        layer_id = data.layer_id
        load_gate = data.load_gate
        if not self._wait_for_reuse_saves(data):
            return False

        if self.load_disabled.is_set():
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            return False

        if len(transfer_tasks) == 0:
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            assert not self.layer_load_finished_events[layer_id].is_set()
            logger.debug("Layer load event set: layer %d", layer_id)
            return True

        # Build req_meta for all tasks first; if all are None, early return.
        task_metas: list[tuple[LayerTransferTask, LayerBatchReqMeta]] = []
        for task in transfer_tasks:
            shared = task.shared_block_data
            builder = self.group_builders[task.group_id] if self.group_builders else self.layer_batch_builder
            if shared is not None:
                built_meta = builder.build_addrs(shared, task.layer_idx_in_group)
                if not isinstance(built_meta, LayerBatchReqMeta):
                    raise TypeError(f"Expected GVA layer metadata, got {type(built_meta).__name__}")
                req_meta: LayerBatchReqMeta | None = built_meta
            else:
                candidate_meta = builder.build(task, is_save=False)
                if candidate_meta is not None and not isinstance(candidate_meta, LayerBatchReqMeta):
                    raise TypeError(f"Expected GVA layer metadata, got {type(candidate_meta).__name__}")
                req_meta = candidate_meta
            if req_meta is not None:
                task_metas.append((task, req_meta))

        if not task_metas:
            if self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(layer_id)
            assert not self.layer_load_finished_events[layer_id].is_set()
            logger.debug("Layer load event set: layer %d", layer_id)
            return True

        if load_gate is not None:
            if not self._wait_for_event(load_gate):
                return False

        all_req_ids: set[str] = set()
        last_chunk_req_ids: set[str] = set()
        all_gvas = []
        all_addrs = []
        all_sizes = []
        for task, req_meta in task_metas:
            for req_id, is_last_chunk in zip(req_meta.req_ids, req_meta.is_last_chunks):
                all_req_ids.add(req_id)
                if is_last_chunk:
                    last_chunk_req_ids.add(req_id)
            all_gvas.append(req_meta.gvas_array)
            all_addrs.append(req_meta.addr_array)
            all_sizes.append(req_meta.size_array)

        gvas_array = np.concatenate(all_gvas) if len(all_gvas) > 1 else all_gvas[0]
        addr_array = np.concatenate(all_addrs) if len(all_addrs) > 1 else all_addrs[0]
        size_array = np.concatenate(all_sizes) if len(all_sizes) > 1 else all_sizes[0]
        if self.external_slot_release_waiter is not None:
            self.external_slot_release_waiter(layer_id)
        # SSD-only / unallocated rows (GVA 0) are served by _nds_copy_layer or
        # skipped; never hand them to the SDK (see positive_gva_rows).
        rows = positive_gva_rows(gvas_array, addr_array, size_array)
        if rows is not None:
            started = time.perf_counter()
            res = self._batch_copy(rows[0], rows[1], rows[2], 1, uses_scheduler_lease=data.uses_scheduler_lease)
            self._log_slow_copy("load(G2L)", layer_id, len(rows[0]), started)
        else:
            res = 0
        if layer_id <= 2 or res != 0:
            logger.debug(
                "load_thread: layer=%d groups=%d blocks=%d pool_rows=%d res=%d",
                layer_id,
                len(all_gvas),
                len(gvas_array),
                0 if rows is None else len(rows[0]),
                res,
            )
        if res != 0:
            return False
        # SSD-only blocks (GVA 0, excluded above) are read via NDS into staging.
        if not self._nds_copy_layer(data, task_metas, layer_id):
            return False

        if layer_id == self.final_layer_id:
            for req_id in all_req_ids:
                if req_id in last_chunk_req_ids:
                    self.set_finished_request(req_id)
        assert not self.layer_load_finished_events[layer_id].is_set(), f"thread: {layer_id} load failed "
        logger.debug("Layer load event set: layer %d", layer_id)
        # transfer_tasks aliases KVPoolWorker.layer_load_tasks[layer_id]. Do
        # not mutate the worker-owned list from this asynchronous thread. The
        # worker replaces all per-layer lists at the beginning of every step.
        return True
