# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan selected Main-KV loads for each prefill batch on the host."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    MEMCACHE_SSD_HIT_GVA,
    LayerTransferTask,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.spec import (
    MAX_HISTORY_TOKENS,
    MAX_TABLE_COLUMNS,
    SelectedWorkspaceSpec,
    SparseColumnDescriptor,
)
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.store import (
    ColumnMasks,
    SelectedBlockData,
    SelectedLayerBatchBuilder,
)

# Per-step request selection and native load trimming.
GvaExporterFn = Callable[[NDArray[np.uint64], NDArray[np.uint64], int, bool], NDArray[np.uint64]]


class HostRequests(NamedTuple):
    """Kernel arguments in batch order. Starts and lengths are in tokens."""

    indices: list[int]
    histories: list[int]
    starts: list[int]
    queries: list[int]
    total_tokens: int
    max_hist_pages: int


class PreparedStep(NamedTuple):
    """Trimmed layerwise loads, omitted block UVA mappings, and host kernel spans for one step."""

    loads: list[list[LayerTransferTask]]
    ids: NDArray[np.int64]
    va_addrs: NDArray[np.uint64]
    domain: int
    host: HostRequests


def build_main_col_masks(
    bld: SelectedLayerBatchBuilder,
    entries: Sequence[SparseColumnDescriptor],
) -> ColumnMasks:
    """Freeze each layer's main-column pattern once for all steps and shared load ranges."""
    masks: dict[int, NDArray[np.bool_]] = {}
    for entry in entries:
        lid = entry.layer_idx_in_group
        mask = masks.get(lid)
        if mask is None:
            mask = np.zeros(bld.num_layer_columns(lid), dtype=np.bool_)
            masks[lid] = mask
        mask[list(entry.col_indices)] = True
    return MappingProxyType({lid: mask.tobytes() for lid, mask in masks.items()})


def _history_gvas(
    req: ReqMeta,
    history: int,
    group: int,
    block_size: int,
) -> NDArray[np.uint64] | None:
    load, transfer = req.load_spec, req.transfer
    if load is None or not load.can_load or load.pool_hit_tokens < history or transfer.load_gva_block_offset != 0:
        return None
    tables = transfer.load_block_gvas_by_group_np
    count = (history + block_size - 1) // block_size
    if not tables or group >= len(tables):
        return None
    table = np.asarray(tables[group])
    if table.ndim != 1 or table.size < count:
        return None
    gvas = table[:count].astype(np.uint64, copy=False)
    partial = transfer.partial_load_gva_per_group
    if history % block_size and not gvas[-1] and (load.pool_hit_tokens - 1) // block_size == count - 1:
        if group < len(partial) and partial[group] > 0:
            gvas = gvas.copy()
            gvas[-1] = partial[group]
    return gvas


def _trim_shared_loads(
    loads: list[list[LayerTransferTask]],
    entries: Sequence[SparseColumnDescriptor],
    masks: ColumnMasks,
    ids: NDArray[np.int64],
    gvas: NDArray[np.uint64],
    omitted: NDArray[np.bool_],
) -> list[list[LayerTransferTask]] | None:
    """The native worker combines all block ranges into one task per layer and group."""
    replacements: dict[int, SelectedBlockData] = {}
    out = loads.copy()
    for entry in entries:
        layer = entry.local_layer
        found = False
        for i, task in enumerate(loads[layer]):
            if task.group_id != entry.group_id:
                continue
            shared = task.shared_block_data
            if (
                found
                or task.layer_idx_in_group != entry.layer_idx_in_group
                or shared is None
                or shared.block_gvas_arr is None
            ):
                return None
            found = True
            key = id(shared)
            if key not in replacements:
                blocks, sources = shared.block_ids_arr, shared.block_gvas_arr
                if blocks.ndim != 1 or sources.shape != blocks.shape:
                    return None
                positions = np.searchsorted(ids, blocks).clip(max=ids.size - 1)
                matched = ids[positions] == blocks
                # Repeated destinations must agree on their source. Protected
                # history also needs complete coverage by the native transfer.
                history = positions[matched]
                covered = np.zeros(ids.size, dtype=np.bool_)
                covered[history] = True
                if not covered.all() or not np.array_equal(
                    sources[matched].astype(np.uint64, copy=False), gvas[history]
                ):
                    return None
                replacements[key] = SelectedBlockData.with_omission(shared, matched & omitted[positions], masks)
            out[layer] = loads[layer].copy()
            out[layer][i] = replace(task, shared_block_data=replacements[key])
        if not found:
            return None
    return out


@dataclass(frozen=True)
class StepPlanner:
    """Fixed geometry and selection policy shared by all batches of a runtime."""

    entries: tuple[SparseColumnDescriptor, ...]
    main_col_masks: ColumnMasks
    workspace: SelectedWorkspaceSpec
    required_span: int
    min_history_ratio: float
    min_history_tokens: int

    def _classify_batch(
        self, scheduler_output: Any, input_batch: Any
    ) -> tuple[list[tuple[ReqMeta, int, bool]], list[int]] | None:
        """Align request IDs once. All subsequent selections use the original attention row."""
        meta = getattr(scheduler_output, "kv_connector_metadata", None)
        if meta is not None and not hasattr(meta, "requests"):
            children = getattr(meta, "metadata", None)
            meta = children[0] if isinstance(children, (tuple, list)) and len(children) == 1 else None
        if meta is None or input_batch is None:
            return None

        ids = input_batch.req_ids
        n = len(ids)
        if not 0 < n <= self.workspace.max_requests or n != len(meta.requests):
            return None
        scheduled = scheduler_output.num_scheduled_tokens
        by_id = {req.req_id: req for req in meta.requests}
        if len(by_id) != n or len(scheduled) != n:
            return None
        starts = [int(v) for v in input_batch.query_start_loc_np[: n + 1]]
        if len(starts) != n + 1 or starts[0] != 0 or not 0 < starts[-1] <= self.workspace.query_capacity:
            return None

        rows = []
        for i, rid in enumerate(ids):
            req = by_id.pop(rid, None)
            query = starts[i + 1] - starts[i]
            history = int(input_batch.num_computed_tokens_np[i])
            if (
                req is None
                or query <= 0
                or history < 0
                or scheduled.get(rid) != query
                or history + query != req.target_token_len
            ):
                return None
            # is_last_chunk describes the last savable block, which may
            # precede the true prefill endpoint by a partial page.
            target, end = req.target_token_len, int(input_batch.prefill_len_np[i])
            selected = (
                history > 0
                and self.min_history_tokens <= history <= MAX_HISTORY_TOKENS
                and history / target >= self.min_history_ratio
                and target <= end
            )
            rows.append((req, history, selected))
        return (rows, starts) if any(selected for _, _, selected in rows) else None

    def prepare(
        self,
        scheduler_output: Any,
        input_batch: Any,
        worker: Any,
        leased: dict[int, int],
        exporter: GvaExporterFn,
    ) -> PreparedStep | None:
        """Plan exclusive history loads without changing native tasks or acquiring a ring slot."""
        batch = self._classify_batch(scheduler_output, input_batch)
        if batch is None:
            return None
        rows, starts = batch
        entry = self.entries[0]
        gid, block_size = entry.group_id, entry.sched_block_tokens
        loads, saves = worker.layer_load_tasks, worker.layer_save_tasks
        # Keep four block classes on native full-page SDMA instead of omitting their Main-KV columns:
        #   (1) blocks queued for layerwise save (must be complete in HBM before store writeback),
        #   (2) blocks referenced by other KV cache groups,
        #   (3) each request's unaligned tail page and new-token pages (blocks[history // block_size :]), and
        #   (4) prefix blocks shared by >1 request in this batch (referenced[counts > 1]).
        # Non-omitted blocks keep a 0 address in object_bases so inplace_copy skips them as already full in HBM.
        saved = {
            id(shared): shared.block_ids_arr
            for layer in saves
            for task in layer
            if task.group_id == gid and (shared := task.shared_block_data) is not None
        }
        protected = list(saved.values())
        references, candidates = [], []
        for row, (req, history, selected) in enumerate(rows):
            # Every request protects its shared pages, other groups and partial tail.
            transfer = req.transfer
            if transfer.ids_source is not None:
                # Return value intentionally discarded: this call only forces lazy materialization of
                # transfer.block_ids_by_group_np across all KV groups (the return value itself may fall
                # back to group 0 when gid is out of range).
                transfer.get_block_ids_array(gid)
            groups = transfer.block_ids_by_group_np
            if not groups or gid >= len(groups):
                return None
            pages = (req.target_token_len + block_size - 1) // block_size
            table = np.asarray(groups[gid])
            if table.ndim != 1 or table.size < pages:
                return None
            blocks = table[:pages].astype(np.int64, copy=False)
            if np.any(blocks <= 0) or np.any(blocks >= worker.num_blocks):
                return None
            references.append(np.unique(blocks))
            protected.extend(other for group, other in enumerate(groups) if group != gid and len(other))
            protected.append(blocks[history // block_size :])
            if not selected:
                continue
            gvas = _history_gvas(req, history, gid, block_size)
            if gvas is not None and all(
                0 < g < MEMCACHE_SSD_HIT_GVA and leased.get(g, 0) >= self.required_span for g in map(int, gvas)
            ):
                candidates.append((row, blocks[: gvas.size], gvas))

        if not candidates:
            return None
        indices, histories, sources = zip(*candidates)
        ids, first, inverse = np.unique(np.concatenate(histories), return_index=True, return_inverse=True)
        all_gvas = np.concatenate(sources)
        gvas = all_gvas[first]
        if not np.array_equal(all_gvas, gvas[inverse]):
            return None  # One physical block cannot have two source objects.

        referenced, counts = np.unique(np.concatenate(references), return_counts=True)
        protected.append(referenced[counts > 1])
        omitted = ~np.isin(ids, np.concatenate(protected))
        num_omitted = np.count_nonzero(omitted)
        if not num_omitted:
            return None

        # Only omitted blocks need a device mapping. Protected blocks still need
        # their native source and a zero base, even if they share an exported GVA.
        all_omitted = num_omitted == ids.size
        unique, source_index = np.unique(gvas[omitted], return_inverse=True)
        sizes = np.fromiter((leased[int(g)] for g in unique), dtype=np.uint64, count=unique.size)
        mapped = np.asarray(exporter(unique, sizes, self.required_span, True))
        if mapped.dtype != np.uint64 or mapped.shape != unique.shape:
            return None
        addresses = mapped[source_index]
        if all_omitted and mapped.all():
            active = list(indices)
        else:
            # A missing direct read puts its entire request back on SDMA.
            failed = np.zeros_like(omitted)
            failed[omitted] = addresses == 0
            used = np.zeros_like(omitted)
            active = []
            boundaries = np.cumsum([len(h) for h in histories[:-1]], dtype=np.intp)
            for i, pos in zip(indices, np.split(inverse, boundaries), strict=True):
                if omitted[pos].any() and not failed[pos].any():
                    active.append(i)
                    used[pos] = True
            if not active:
                return None
            if len(active) != len(indices):
                addresses = addresses[used[omitted]]
                ids, gvas, omitted = ids[used], gvas[used], omitted[used]

        selected_rows, selected_starts, queries = [], [], []
        for i in active:
            _, history, _ = rows[i]
            query = starts[i + 1] - starts[i]
            if min(history, self.workspace.topk_width * query) > self.workspace.union_capacity:
                return None
            selected_rows.append(history)
            selected_starts.append(starts[i])
            queries.append(query)
        max_pages = (max(selected_rows) + entry.page_rows - 1) // entry.page_rows
        if max_pages > MAX_TABLE_COLUMNS:
            return None
        host = HostRequests(active, selected_rows, selected_starts, queries, starts[-1], max_pages)

        # The block-table domain includes protected pages from the complete history.
        trimmed = _trim_shared_loads(loads, self.entries, self.main_col_masks, ids, gvas, omitted)
        if trimmed is None:
            return None
        return PreparedStep(trimmed, ids[omitted], addresses, int(ids[-1]) + 1, host)
