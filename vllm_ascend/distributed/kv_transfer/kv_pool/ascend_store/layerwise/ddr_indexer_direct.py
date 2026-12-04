# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-decoupled lossless Host-DDR UVA -> Paged HBM direct loader for layerwise sparse Indexer caches.

Activated via ``kv_connector_extra_config["layerwise_ddr_indexer_direct"] = True`` on synchronous GVA
MemCache ``AscendStoreConnector``. Discovers ``SPARSE_INDEXER`` columns through
``sparse_column_layout.py`` without touching attention implementations, ``NPUWorker``, or ``AscendConfig``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.direct_gva_step_controller import (
    RING_DEPTH,
    DirectGvaStepController,
    HookState,
    bind_default_gva_exporter,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    OmittedColumns,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.sparse_column_layout import (
    SparseColumnDescriptor,
    SparseColumnRole,
    build_role_col_masks,
    discover_layer_sparse_columns,
)

MEMCACHE_SSD_HIT_GVA = (1 << 64) - 1
IdxExporterFn = Callable[..., NDArray[np.uint64]]


def _tensor_byte_interval(
    t: torch.Tensor, stride_bytes: int | None = None, page_bytes: int | None = None
) -> tuple[int, int, int]:
    s_ptr = int(t.untyped_storage().data_ptr())
    lo = int(t.data_ptr()) - s_ptr
    if t.numel() == 0:
        return (s_ptr, lo, lo)
    if stride_bytes is not None and page_bytes is not None and t.ndim >= 1 and int(t.shape[0]) > 0:
        span = (int(t.shape[0]) - 1) * int(stride_bytes) + int(page_bytes)
    else:
        max_elem = sum(max(0, int(sz) - 1) * max(0, int(st)) for sz, st in zip(t.shape, t.stride()))
        span = (max_elem + 1) * int(t.element_size())
    return (s_ptr, lo, lo + max(1, span))


def _entry_byte_intervals(entry: SparseColumnDescriptor) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        _tensor_byte_interval(t, int(entry.dst_block_strides[c]), int(entry.page_bytes[c]))
        for c, t in enumerate(entry.caches)
    )


def _intervals_overlap(a: Sequence[tuple[int, int, int]], b: Sequence[tuple[int, int, int]]) -> bool:
    return any(sa == sb and max(la, lb) < min(ha, hb) for sa, la, ha in a for sb, lb, hb in b)


def load_default_indexer_exporter(worker: Any = None, ops: Any = None) -> IdxExporterFn:
    return bind_default_gva_exporter(worker, ops=ops, default_allow_unmapped=True)


@dataclass
class _IdxRingSlot:
    host_ids: torch.Tensor
    host_bases: torch.Tensor
    dev_ids: torch.Tensor
    dev_bases: torch.Tensor
    loaded_evs: dict[int, Any]
    consumed_evs: dict[int, Any]
    h2d_ev: Any
    entry_ev: Any
    compute_done: Any
    ddr_done: Any
    ddr_fence: Any = None


@dataclass
class _ActiveIdxStep:
    ring: _IdxRingSlot
    dev_ids: torch.Tensor
    dev_bases: torch.Tensor
    slices_by_layer: dict[int, tuple[int, int]]
    active_layers: tuple[int, ...]
    prev_compute_done: Any
    failed: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)
    launched: set[int] = field(default_factory=set)
    waited: set[int] = field(default_factory=set)
    consumed: set[int] = field(default_factory=set)
    slots_ready: set[int] = field(default_factory=set)


def _make_idx_ring_slot(
    cap: int, layers: Sequence[int], dev: torch.device, h2d: Any, ev_cls: Callable[[], Any]
) -> _IdxRingSlot:
    pin = dev.type != "cpu"
    hi = torch.empty(max(1, cap), dtype=torch.int32, pin_memory=pin)
    hb = torch.empty(max(1, cap), dtype=torch.uint64, pin_memory=pin)
    with torch.npu.stream(h2d):
        di = torch.empty(max(1, cap), dtype=torch.int32, device=dev)
        db = torch.empty(max(1, cap), dtype=torch.uint64, device=dev)
    ld = {lid: ev_cls() for lid in layers}
    cs = {lid: ev_cls() for lid in layers}
    return _IdxRingSlot(hi, hb, di, db, ld, cs, ev_cls(), ev_cls(), ev_cls(), ev_cls())


class DdrIndexerDirectLoader(DirectGvaStepController):
    """Lossless Host-DDR UVA -> Paged HBM direct loader for ``SPARSE_INDEXER`` layerwise columns."""

    _abort_thread_err = "KV transfer thread did not exit during DDR indexer direct abort"
    step: _ActiveIdxStep | None = None

    def __init__(
        self,
        worker: Any,
        *,
        entries: Sequence[SparseColumnDescriptor],
        device: Any,
        exporter: IdxExporterFn | None = None,
        ops: Any = None,
    ) -> None:
        from vllm_ascend.utils import enable_custom_op

        if not entries:
            raise ValueError("DdrIndexerDirectLoader requires at least one SPARSE_INDEXER descriptor")
        if ops is None and enable_custom_op() is False:
            raise RuntimeError("DdrIndexerDirectLoader requires compiled vllm_ascend_C custom ops")
        self.ops = ops or torch.ops._C_ascend
        if not hasattr(self.ops, "ddr_indexer_load"):
            raise RuntimeError("DdrIndexerDirectLoader requires ddr_indexer_load custom op")
        self.entries = tuple(entries)
        self.device = torch.device(device)

        by_layer: dict[int, list[SparseColumnDescriptor]] = {}
        for e in self.entries:
            by_layer.setdefault(e.local_layer, []).append(e)
        if any(len(v) != 1 for v in by_layer.values()):
            raise ValueError("DdrIndexerDirectLoader expects at most one SPARSE_INDEXER entry per local_layer")
        self.entry_by_layer: dict[int, SparseColumnDescriptor] = {k: v[0] for k, v in sorted(by_layer.items())}
        self.ordered_layers = tuple(self.entry_by_layer.keys())

        recv = worker.kv_recv_thread
        by_gid: dict[int, list[SparseColumnDescriptor]] = {}
        for e in self.entries:
            by_gid.setdefault(e.group_id, []).append(e)
        self._col_masks_by_gid: dict[int, dict[int, NDArray[np.bool_]]] = {}
        self._span_by_gid: dict[int, int] = {}
        for gid, g_entries in by_gid.items():
            bld = recv.group_builders[gid] if recv.group_builders else recv.layer_batch_builder
            self._col_masks_by_gid[gid] = build_role_col_masks(bld, g_entries)
            self._span_by_gid[gid] = max(
                off + e.sched_block_rows * rb for e in g_entries for off, rb in zip(e.src_offsets, e.row_bytes)
            )

        entry_intervals = {lid: _entry_byte_intervals(self.entry_by_layer[lid]) for lid in self.ordered_layers}
        self._alias_preds: dict[int, tuple[int, ...]] = {}
        self._aliased_layers: set[int] = set()
        for idx, lid in enumerate(self.ordered_layers):
            preds = tuple(
                prev_lid
                for prev_lid in self.ordered_layers[:idx]
                if _intervals_overlap(entry_intervals[prev_lid], entry_intervals[lid])
            )
            if preds:
                self._alias_preds[lid] = preds
                self._aliased_layers.add(lid)
                self._aliased_layers.update(preds)
        self._followers_by_pred: dict[int, list[int]] = {}
        for lid, preds in self._alias_preds.items():
            for p in preds:
                self._followers_by_pred.setdefault(p, []).append(lid)

        self.worker = worker
        self._validate_cross_role_sharing(entry_intervals)
        self.prefetch_depth = max(1, min(int(worker.num_prefetch_layers), 2))
        self.exporter = exporter if exporter is not None else load_default_indexer_exporter(worker, ops)

        self._h2d_stream = torch.npu.Stream(device=self.device)
        self._idx_stream = torch.npu.Stream(device=self.device)
        init_cap = max(16, int(worker.num_blocks))
        ring = [
            _make_idx_ring_slot(init_cap, self.ordered_layers, self.device, self._h2d_stream, torch.npu.Event)
            for _ in range(RING_DEPTH)
        ]
        super().__init__(worker, ring)

    def _validate_cross_role_sharing(self, entry_intervals: dict[int, tuple[tuple[int, int, int], ...]]) -> None:
        kv_caches = getattr(self.worker, "kv_caches", None) or {}
        if not isinstance(kv_caches, dict) or not kv_caches:
            return
        pf_map = self.worker.prefetch_layer_map
        as_tup = self.worker._as_cache_tuple
        ext_fn = getattr(self.worker, "_extract_physical_layer_index", extract_layer_index)
        g2l = getattr(self.worker, "_global_to_local_layer", None) or {}
        idx_names = {e.layer_name for e in self.entries}
        for name, raw in kv_caches.items():
            if name in idx_names:
                continue
            other_iv = tuple(
                _tensor_byte_interval(t) for t in as_tup(raw) if isinstance(t, torch.Tensor) and t.numel() > 0
            )
            if not other_iv:
                continue
            try:
                phys = int(ext_fn(name))
                other_lid = int(g2l[phys]) if phys in g2l else (None if g2l else phys)
            except Exception:
                other_lid = None
            for lid, idx_iv in entry_intervals.items():
                if not _intervals_overlap(other_iv, idx_iv):
                    continue
                fenced = (
                    other_lid is not None
                    and other_lid != lid
                    and (
                        (other_lid in (pf_map.get(lid) or ()))
                        if other_lid < lid
                        else (lid in (pf_map.get(other_lid) or ()))
                    )
                )
                if not fenced:
                    raise ValueError(
                        f"Cross-role HBM cache overlap between {name!r} and SPARSE_INDEXER layer {lid} "
                        "without prefetch_layer_map fence"
                    )

    def _ensure_ring_capacity(self, ring: _IdxRingSlot, needed: int) -> None:
        old_cap = ring.dev_bases.numel()
        if old_cap >= needed:
            return
        cap = max(needed, old_cap * 2)
        pin = self.device.type != "cpu"
        empty = torch.empty(0, dtype=torch.int32)
        ring.host_ids = ring.host_bases = empty
        ring.dev_ids = ring.dev_bases = empty
        ring.host_ids = torch.empty(cap, dtype=torch.int32, pin_memory=pin)
        ring.host_bases = torch.empty(cap, dtype=torch.uint64, pin_memory=pin)
        with torch.npu.stream(self._h2d_stream):
            ring.dev_ids = torch.empty(cap, dtype=torch.int32, device=self.device)
            ring.dev_bases = torch.empty(cap, dtype=torch.uint64, device=self.device)

    def on_before_prepare_step(self, _metadata: Any) -> None:
        if self._closed:
            raise RuntimeError("DdrIndexerDirectLoader is closed")
        self.fence_aborted_step()
        if self.is_poisoned:
            raise RuntimeError("DdrIndexerDirectLoader is poisoned after a mid-step failure")

    def on_after_prepare_step(self, _metadata: Any) -> bool:
        """Claim local UVA-mapped SPARSE_INDEXER blocks for this step and submit async H2D."""
        if self._closed or self.is_poisoned:
            raise RuntimeError("DdrIndexerDirectLoader is closed or poisoned")
        prev_done_carry = self._prev_compute_done
        try:
            if (
                getattr(self.worker, "dspark_prefix_cache", None) is not None
                or self.worker.external_slot_release_waiter is not None
            ):
                return False
            with self.worker._invalid_block_ids_lock:
                if self.worker._invalid_block_ids:
                    return False
            leased = self.worker._step_leased_gva_meta
            if not leased:
                return False
            loads = self.worker.layer_load_tasks
            nb = int(self.worker.num_blocks)

            sh_records: dict[
                int, tuple[SharedBlockData, int, NDArray[np.int32], NDArray[np.uint64], NDArray[np.bool_]]
            ] = {}
            layer_sh_id: dict[int, int] = {}
            for lid, entry in self.entry_by_layer.items():
                if lid >= len(loads):
                    continue
                grp_tasks = [t for t in loads[lid] if t.group_id == entry.group_id]
                if not grp_tasks:
                    continue
                if len(grp_tasks) != 1:
                    return False
                t = grp_tasks[0]
                sh = t.shared_block_data
                if sh is None or t.use_key_major_ranges or sh.block_keys is not None or sh.block_gvas_arr is None:
                    return False
                oid = id(sh)
                if oid not in sh_records:
                    bi, bg = np.asarray(sh.block_ids_arr), np.asarray(sh.block_gvas_arr)
                    if bi.ndim != 1 or bg.ndim != 1 or bi.shape != bg.shape:
                        return False
                    if bi.size == 0:
                        continue
                    if np.any(bi <= 0) or np.any(bi >= nb):
                        return False
                    gvas_u64 = bg.astype(np.uint64, copy=False)
                    span = self._span_by_gid[entry.group_id]
                    sizes_list: list[int] = []
                    for raw_g in gvas_u64:
                        g_int = int(raw_g)
                        le = leased.get(g_int)
                        if le is None or not (0 < g_int < MEMCACHE_SSD_HIT_GVA and int(le) >= span):
                            return False
                        sizes_list.append(int(le))
                    sizes_u64 = np.asarray(sizes_list, dtype=np.uint64)
                    va_addrs = self.exporter(gvas_u64, sizes_u64, span, True)
                    if va_addrs.shape != gvas_u64.shape:
                        return False
                    local_mask = va_addrs != 0
                    sh_records[oid] = (
                        sh,
                        entry.group_id,
                        bi[local_mask].astype(np.int32),
                        va_addrs[local_mask],
                        local_mask,
                    )
                elif sh_records[oid][1] != entry.group_id:
                    return False
                layer_sh_id[lid] = oid

            packed_ids: list[NDArray[np.int32]] = []
            packed_addrs: list[NDArray[np.uint64]] = []
            slices_by_oid: dict[int, tuple[int, int]] = {}
            cursor = 0
            for oid, (_sh, _gid, loc_ids, loc_addrs, local_mask) in sh_records.items():
                if not np.any(local_mask):
                    continue
                end = cursor + int(loc_ids.size)
                slices_by_oid[oid] = (cursor, end)
                packed_ids.append(loc_ids)
                packed_addrs.append(loc_addrs)
                cursor = end

            slices_by_layer = {lid: slices_by_oid[oid] for lid, oid in layer_sh_id.items() if oid in slices_by_oid}
            if not slices_by_layer:
                return False
            cat_ids, cat_addrs = np.concatenate(packed_ids), np.concatenate(packed_addrs)
        except Exception as exc:
            logger.warning_once("DDR indexer direct declined step and fell back to native SDMA load: %s", exc)
            return False

        ring = self._acquire_ring_slot()
        self._ensure_ring_capacity(ring, cursor)
        hi, di = ring.host_ids[:cursor], ring.dev_ids[:cursor]
        hb, db = ring.host_bases[:cursor], ring.dev_bases[:cursor]
        hi.numpy()[:], hb.numpy()[:] = cat_ids, cat_addrs
        with torch.npu.stream(self._h2d_stream):
            di.copy_(hi, non_blocking=True)
            db.copy_(hb, non_blocking=True)
            ring.h2d_ev.record(self._h2d_stream)
        ring.entry_ev.record(torch.npu.current_stream())

        for oid, (sh, gid, _loc_ids, _loc_addrs, local_mask) in sh_records.items():
            if oid in slices_by_oid:
                sh.omitted_entries.append(
                    OmittedColumns(block_mask=local_mask, column_mask_by_group_layer=self._col_masks_by_gid[gid])
                )

        active_layers = tuple(lid for lid in self.ordered_layers if lid in slices_by_layer)
        self.step = _ActiveIdxStep(
            ring=ring,
            dev_ids=di,
            dev_bases=db,
            slices_by_layer=slices_by_layer,
            active_layers=active_layers,
            prev_compute_done=prev_done_carry,
        )
        self._state = HookState.READY
        return True

    def _pred_save_pending(self, preds: Sequence[int]) -> bool:
        saves = self.worker.layer_save_tasks
        save_evs = self.worker.layer_save_finished_events
        for p in preds:
            if p < len(saves) and saves[p]:
                if save_evs is None or p >= len(save_evs) or not bool(save_evs[p].is_set()):
                    return True
        return False

    def _can_launch_layer(self, step: _ActiveIdxStep, lid: int) -> bool:
        if lid in step.launched or lid not in step.slices_by_layer:
            return False
        has_ext = self.worker.external_slot_release_waiter is not None
        if (
            (lid in self.worker.prefetch_layer_map or has_ext)
            and lid not in step.slots_ready
            and not self._is_recv_layer_ready(lid, check_ext_waiter=True)
        ):
            return False
        preds = self._alias_preds.get(lid, ())
        if any(p not in step.consumed for p in preds):
            return False
        return not (preds and lid not in step.slots_ready and self._pred_save_pending(preds))

    def _launch_layer(self, step: _ActiveIdxStep, lid: int) -> None:
        if lid in step.launched or lid not in step.slices_by_layer:
            return
        entry = self.entry_by_layer[lid]
        s_idx, e_idx = step.slices_by_layer[lid]
        preds = self._alias_preds.get(lid, ())
        with torch.npu.stream(self._idx_stream):
            if not step.launched:
                self._idx_stream.wait_event(step.ring.h2d_ev)
                self._idx_stream.wait_event(step.ring.entry_ev)
                if step.prev_compute_done is not None:
                    self._idx_stream.wait_event(step.prev_compute_done)
            for p in preds:
                self._idx_stream.wait_event(step.ring.consumed_evs[p])
            self.ops.ddr_indexer_load(
                step.dev_ids[s_idx:e_idx],
                step.dev_bases[s_idx:e_idx],
                list(entry.caches),
                list(entry.src_offsets),
                list(entry.page_bytes),
                list(entry.dst_block_strides),
                entry.block_scale,
            )
            step.ring.loaded_evs[lid].record(self._idx_stream)
            step.launched.add(lid)
            if len(step.launched) == len(step.active_layers):
                step.ring.ddr_done.record(self._idx_stream)

    def _pump_prefetch(self, step: _ActiveIdxStep, anchor_pos: int) -> None:
        limit = min(len(step.active_layers), anchor_pos + 1 + self.prefetch_depth)
        for pos in range(anchor_pos, limit):
            lid = step.active_layers[pos]
            if self._can_launch_layer(step, lid):
                self._launch_layer(step, lid)

    def _mark_consumed(self, step: _ActiveIdxStep, lid: int, stream: Any) -> None:
        with step.lock:
            if step.failed or self.step is not step or lid in step.consumed:
                return
            step.ring.consumed_evs[lid].record(stream)
            step.consumed.add(lid)
            if lid == step.active_layers[-1] and len(step.waited) == len(step.active_layers):
                step.ring.compute_done.record(stream)
            for foll in self._followers_by_pred.get(lid, ()):
                if foll in step.slices_by_layer:
                    f_pos = step.active_layers.index(foll)
                    cur_pos = next(
                        (i for i, a in enumerate(step.active_layers) if a not in step.waited), len(step.active_layers)
                    )
                    if f_pos <= cur_pos + self.prefetch_depth and self._can_launch_layer(step, foll):
                        self._launch_layer(step, foll)
            if lid in step.slices_by_layer:
                self._pump_prefetch(step, step.active_layers.index(lid) + 1)

    def _wait_pred_saves_ready(self, preds: Sequence[int]) -> None:
        if not preds:
            return
        saves = self.worker.layer_save_tasks
        save_evs = self.worker.layer_save_finished_events
        sync_evs = self.worker.sync_save_events
        send = self.worker.kv_send_thread
        if send is not None:
            send.raise_if_failed()
        for p in preds:
            if p < len(saves) and saves[p]:
                if save_evs is None or p >= len(save_evs):
                    raise RuntimeError(f"Missing layer_save_finished_events[{p}] for aliased indexer save fence")
                while not save_evs[p].wait(timeout=1.0):
                    if send is not None:
                        send.raise_if_failed()
                if send is not None:
                    send.raise_if_failed()
                if sync_evs is not None and p < len(sync_evs):
                    sync_evs[p].synchronize()

    def on_layer_load_ready(self, local_layer: int) -> None:
        if (step := self.step) is None:
            if self._has_uncommitted_or_aborted_step:
                raise RuntimeError("DDR indexer direct step has failed")
            return
        try:
            self._wait_pred_saves_ready(self._alias_preds.get(local_layer, ()))
            stream = torch.npu.current_stream()
            with step.lock:
                if step.failed:
                    raise RuntimeError("DDR indexer direct step has failed")
                step.slots_ready.add(local_layer)
                for prev_lid in self.ordered_layers:
                    if prev_lid >= local_layer:
                        break
                    if (prev_lid in step.waited or prev_lid in self._aliased_layers) and prev_lid not in step.consumed:
                        self._mark_consumed(step, prev_lid, stream)
                if local_layer not in step.slices_by_layer:
                    return
                pos = step.active_layers.index(local_layer)
                if local_layer not in step.launched:
                    self._launch_layer(step, local_layer)
                self._pump_prefetch(step, pos)
                step.waited.add(local_layer)
            stream.wait_event(step.ring.loaded_evs[local_layer])
        except BaseException:
            self._fail_step(step)
            raise

    def on_layer_compute_done(self, local_layer: int) -> None:
        if (step := self.step) is None:
            if self._has_uncommitted_or_aborted_step:
                raise RuntimeError("DDR indexer direct step has failed")
            return
        try:
            with step.lock:
                if step.failed:
                    raise RuntimeError("DDR indexer direct step has failed")
                if local_layer in step.slices_by_layer:
                    if local_layer not in step.waited:
                        raise RuntimeError(f"DDR indexer layer {local_layer} completed before load ready")
                elif local_layer not in self._aliased_layers:
                    return
                self._mark_consumed(step, local_layer, torch.npu.current_stream())
        except BaseException:
            self._fail_step(step)
            raise

    def _finalize_pending_step_before_fence(self) -> None:
        step = self.step
        if step is None:
            return
        with step.lock:
            if not step.failed and len(step.waited) == len(step.active_layers):
                cur = torch.npu.current_stream()
                for lid in self._aliased_layers | set(step.active_layers):
                    if lid not in step.consumed:
                        step.ring.consumed_evs[lid].record(cur)
                        step.consumed.add(lid)
                step.ring.compute_done.record(cur)
                self._completed_fence = (step.ring, step.ring.compute_done)
                self.step = None


def ddr_indexer_direct_enabled(extra_config: dict[str, Any] | None) -> bool:
    """Parse ``layerwise_ddr_indexer_direct`` strictly as ``bool``."""
    if not extra_config or "layerwise_ddr_indexer_direct" not in extra_config:
        return False
    flag = extra_config["layerwise_ddr_indexer_direct"]
    if flag is None:
        return False
    if type(flag) is not bool:
        raise ValueError("layerwise_ddr_indexer_direct must be a boolean")
    return flag


def validate_ddr_indexer_direct_config(
    vllm_config: Any,
    extra_config: dict[str, Any] | None,
    *,
    use_layerwise: bool,
    use_kvpp: bool = False,
) -> bool:
    """Validate ``layerwise_ddr_indexer_direct`` preconditions at connector/worker startup."""
    if not ddr_indexer_direct_enabled(extra_config):
        return False
    assert extra_config is not None
    backend = str(extra_config.get("backend", "mooncake")).strip().lower()
    if not use_layerwise or backend != "memcache" or extra_config.get("load_async", False) is not False:
        raise ValueError(
            "layerwise_ddr_indexer_direct requires synchronous GVA MemCache layerwise AscendStore "
            "(backend='memcache', use_layerwise=True, load_async=False)"
        )
    if not use_kvpp and vllm_config is not None and hasattr(vllm_config, "additional_config"):
        from vllm_ascend.ascend_config import KVPPConfig

        use_kvpp = KVPPConfig.from_vllm_config(vllm_config).size > 1
    pc = getattr(vllm_config, "parallel_config", None)
    if use_kvpp or (
        pc is not None
        and (
            getattr(pc, "pipeline_parallel_size", 1) != 1
            or getattr(pc, "decode_context_parallel_size", 1) != 1
            or getattr(pc, "prefill_context_parallel_size", 1) != 1
        )
    ):
        raise ValueError("layerwise_ddr_indexer_direct requires PP=1, DCP=1, PCP=1, and KVPP disabled")
    return True


def maybe_init_ddr_indexer_direct(
    worker: Any,
    *,
    force_enable: bool = False,
    exporter: IdxExporterFn | None = None,
    ops: Any = None,
) -> DdrIndexerDirectLoader | None:
    """Attach ``DdrIndexerDirectLoader`` to ``worker`` when requested in ``kv_connector_extra_config``."""
    extra = getattr(worker, "_extra_config", None) or {}
    cfg_enabled = ddr_indexer_direct_enabled(extra)
    if not (force_enable or cfg_enabled):
        return None
    if getattr(worker, "ddr_indexer_loader", None) is not None:
        return worker.ddr_indexer_loader
    if getattr(worker, "dspark_prefix_cache", None) is not None or worker.external_slot_release_waiter is not None:
        raise ValueError(
            "layerwise_ddr_indexer_direct requires standalone GVA layerwise worker without external slot waiters"
        )
    if ops is None and get_ascend_device_type() != AscendDeviceType.A3:
        raise ValueError("layerwise_ddr_indexer_direct currently requires an A3 build")
    entries = discover_layer_sparse_columns(
        worker,
        worker.kv_cache_config,
        roles=frozenset({SparseColumnRole.SPARSE_INDEXER}),
    )
    if not entries:
        raise ValueError("layerwise_ddr_indexer_direct found no cacheable SPARSE_INDEXER entries in KVCacheConfig")
    loader = DdrIndexerDirectLoader(
        worker,
        entries=entries,
        device=entries[0].caches[0].device,
        exporter=exporter,
        ops=ops,
    )
    worker.attach_direct_step_hook(loader)
    worker.ddr_indexer_loader = loader
    logger.info(
        "Layerwise DDR Indexer direct loader initialized on %d layers (aliasing_layers=%d, prefetch_depth=%d)",
        len(entries),
        len(loader._alias_preds),
        loader.prefetch_depth,
    )
    return loader
