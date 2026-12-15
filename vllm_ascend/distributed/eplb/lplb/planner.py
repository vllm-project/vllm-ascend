#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""LPLB planner: routing-time split of duplicated-expert traffic.

Per layer per step the router's logical expert ids are rewritten right
before the ``log2phy`` static lookup:

    count (lplb_route_prepare) -> optional histogram all-reduce
    -> one fused op that solves the split weights and maps every id

Two solver arms, selected once at startup (``lplb_route_solver``):

- ``"lp"``: the LP interior-point route kernel over the dup=2 edge view.
  Requires the layer's placement to admit the kernel topology (EP size
  in {8, 16}, orientable edge graph); the plan is built from the
  virtual-topology views of ``npu_solve.py`` plus the LP coefficient
  plan of ``matrix_plan.py``.
- ``"relief"``: the multi-replica integer move-half kernel over
  arbitrary K in [1, ``lplb_max_dup``] placements; the plan is built
  straight from the placement CSR (``relief.build_relief_plan_multi``),
  so it also serves placements the lp topology cannot map.

Everything runs on the NPU kernels registered as
``torch.ops._C_ascend.lplb_*``; there is no torch fallback solver.
A layer whose plan cannot be built (or a kernel error at runtime, with
``lplb_fail_fast=false``) keeps the static ``log2phy`` binding -- the
router then behaves exactly like LPLB-off for that layer.  With
``lplb_fail_fast=true`` (verification windows) runtime errors raise
instead of degrading silently.

Host-side cost discipline: the hot path does no device-to-host sync
(counters are device tensors read only by the background stats thread;
per-call wall-clock timing is two perf_counter calls).
"""

import contextlib
import threading
import time

import torch
import torch.distributed as dist
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.distributed.eplb.lplb.matrix_plan import build_matrix_plan
from vllm_ascend.distributed.eplb.lplb.npu_solve import (
    _KERNEL_GEOMETRY,
    NpuMapView,
    NpuSolveView,
    build_map_view,
    build_npu_view,
    kernel_available,
)
from vllm_ascend.distributed.eplb.lplb.relief import build_relief_plan_multi
from vllm_ascend.distributed.eplb.lplb.tables import (
    FALLBACK_RATIO,
    LayerTables,
    build_layer_tables,
    reduce_to_mappable,
    slots_per_rank_of,
)

# Rebuild-cost logging granularity: aggregate over the typical MoE layer
# count before emitting one line.
_REBUILD_LOG_EVERY = 26

# Throttling interval (seconds) of the periodic stats summary.  Outside
# debug mode this is the only visibility into gate rejections / solver
# health, and it runs on a background thread so the forward path never
# pays the device sync or the log write.
_STAT_LOG_INTERVAL_S = 60.0


class LplbPlanner:
    """LPLB state holder and per-step redirect.  Owned by the EPLB
    adaptor and reached through the module-level singleton below."""

    def __init__(self, eplb_config) -> None:
        self.min_tokens: int = eplb_config.lplb_min_tokens
        self.tables: dict[int, LayerTables] = {}
        self.device: torch.device | None = None
        # debug: per-call timing / correctness logs (adds NPU sync points,
        # verification only)
        self.debug: bool = bool(getattr(eplb_config, "lplb_debug", False))
        self._time_sum = {"count": 0.0, "ar": 0.0, "solve": 0.0, "map": 0.0, "total": 0.0}
        self._time_n = 0
        # host wall-clock of the redirect entry->exit (sync-free, always on):
        # the per-layer host cost added by enabling LPLB.
        self._host_sum_ms = 0.0
        self._host_n = 0
        self._host_max_ms = 0.0
        self.gate_reject: dict[str, int] = {}  # fallback/reject reason -> count
        # table-rebuild host cost: aggregated per MoE-layer-count batch
        # (a minute-scale event; ~20ms/layer on the host)
        self._rebuild_host_n = 0
        self._rebuild_host_ms = 0.0
        self._rebuild_host_max_ms = 0.0
        self.count_calls: int = 0  # count executions (exposed via metrics)
        self._last_stat_log = 0.0
        # fail-fast: with true, runtime kernel errors raise instead of
        # degrading to static binding -- verification windows only;
        # production keeps the fallback resilience.
        self.fail_fast: bool = bool(getattr(eplb_config, "lplb_fail_fast", False))
        self._fallback_warned: set[str] = set()  # reasons already warned once
        # solver arm and its parameters (see module docstring)
        self._route_solver = str(getattr(eplb_config, "lplb_route_solver", "lp"))
        if self._route_solver not in ("lp", "relief"):
            raise ValueError(f"Unknown LPLB route solver: {self._route_solver}")
        self._relief_passes = int(getattr(eplb_config, "lplb_relief_passes", 3))
        if self._route_solver == "relief" and self._relief_passes < 1:
            raise ValueError("Relief requires positive pass count")
        # instance cap of the relief arm; the kernel table format hard-caps
        # K at 4, groups above the cap get subset-selected at plan time
        max_dup_cfg = int(getattr(eplb_config, "lplb_max_dup", 4))
        self._relief_max_dup = max(2, min(4, max_dup_cfg))
        if max_dup_cfg > 4:
            logger.warning("[lplb] lplb_max_dup=%d clamped to 4 (kernel hard cap)", max_dup_cfg)
        # solve-kernel refinement start (1 = refine every step, 5 = only the
        # last step, ~40% cheaper solve)
        self._refine_from: int = min(5, max(1, int(getattr(eplb_config, "lplb_refine_from", 1))))
        # in-tree operator availability (compiles to nothing on non-910b
        # SoCs; the planner then keeps every layer on static binding)
        self._kernels_ready = kernel_available()
        self._has_route = self._kernels_ready and hasattr(torch.ops._C_ascend, "lplb_route")
        self._has_relief_multi = self._kernels_ready and hasattr(
            torch.ops._C_ascend, "lplb_relief_finish_multi"
        )
        if not self._kernels_ready:
            if self.fail_fast:
                raise RuntimeError(
                    "[lplb] fail_fast=true but the LPLB operators are not registered"
                )
            logger.warning(
                "[lplb] LPLB operators unavailable on this build; every layer keeps "
                "static replica binding"
            )
        elif self._route_solver == "relief" and not self._has_relief_multi:
            if self.fail_fast:
                raise RuntimeError(
                    "[lplb] fail_fast=true: route solver 'relief' selected but "
                    "lplb_relief_finish_multi is unavailable"
                )
            logger.warning(
                "[lplb] route solver 'relief' selected but lplb_relief_finish_multi is "
                "unavailable; affected layers keep static replica binding"
            )
        elif self._route_solver == "lp" and not self._has_route:
            if self.fail_fast:
                raise RuntimeError(
                    "[lplb] fail_fast=true: route solver 'lp' selected but lplb_route "
                    "is unavailable"
                )
            logger.warning(
                "[lplb] route solver 'lp' selected but lplb_route is unavailable; "
                "affected layers keep static replica binding"
            )
        # per-layer native plans (rebuilt at placement refresh)
        self._native_route_tables: dict[int, tuple] = {}
        self._relief_plans: dict[int, tuple] = {}
        # load-aware pruning signal: the latest global histogram per layer
        # (device tensor reference, zero-copy; tolist only at rebuild time).
        # Only global views (post all-reduce) are cached -- a local histogram
        # is not a valid load signal.
        self._last_hist: dict[int, torch.Tensor] = {}
        self.pruned_replica_groups = 0  # groups subset-selected at K > max_dup
        self.pruned_load_aware = 0  # groups selected with the load signal
        self._relief_calls = 0
        self._native_route_calls = 0
        self._npu_solve_calls = 0  # host-side call count (pairs with _npu_avail)
        self.npu_views: dict[int, NpuSolveView] = {}
        self.npu_map_views: dict[int, NpuMapView] = {}
        self._fused_tabs: dict[int, tuple] = {}  # layer_id -> (view, wk_src32, wk_idx32, ow_slot32)
        self._map_bufs: dict[int, dict] = {}  # persistent map buffers (see _ensure_map_bufs)
        self._wk_buffer: torch.Tensor | None = None  # [max N_LOGICAL] int32 solve input reuse
        self._ar_buffer: torch.Tensor | None = None  # [n_logical] int32 all-reduce reuse
        self._npu_avail: torch.Tensor | None = None  # int32 scalar, in-place kernel health
        self._last_debug: dict = {}
        self._n_sms: int = 24  # count/map kernel segmentation (single die, 24 AI cores)
        # Periodic stats summary on a background thread: the device sync and
        # log write must never land on the forward critical path (profiler
        # traces showed the throttled in-path variant stalling every rank).
        self._stats_thread = threading.Thread(
            target=self._stats_logger_loop, name="lplb-stats-logger", daemon=True
        )
        self._stats_thread.start()

    # ---------------- properties / stats ----------------

    @property
    def out_of_scope_experts(self) -> int:
        return sum(t.n_out_of_scope for t in self.tables.values())

    @property
    def out_of_scope_relief_experts(self) -> int:
        """Relief-arm out-of-scope metric: experts with K > max_dup."""
        return sum(t.n_out_of_scope_relief for t in self.tables.values())

    @property
    def replica_groups(self) -> int:
        return sum(t.n_replica_groups for t in self.tables.values())

    @property
    def max_replica_k(self) -> int:
        return max((t.max_k for t in self.tables.values()), default=0)

    def maybe_log_stats(self) -> None:
        """Periodic stats summary (throttled).  Kept for low-frequency
        external callers; the forward path relies on the background
        thread."""
        now = time.monotonic()
        if now - self._last_stat_log < _STAT_LOG_INTERVAL_S:
            return
        self._last_stat_log = now
        self._log_stats_once()

    def _stats_logger_loop(self) -> None:
        """Background slow loop: emit the summary when due.  Device syncs
        and log writes only ever block this thread."""
        next_stat = time.monotonic() + _STAT_LOG_INTERVAL_S
        while True:
            time.sleep(1.0)
            try:
                now = time.monotonic()
                if now < next_stat:
                    continue
                next_stat = now + _STAT_LOG_INTERVAL_S
                self._last_stat_log = now
                self._log_stats_once()
            except Exception:
                # the stats poller is an observation side lane
                logger.warning("[lplb] stats logger iteration failed", exc_info=True)

    def _log_stats_once(self) -> None:
        """Read the counters and emit one summary line: gate-reject
        distribution, solver health, out-of-scope experts, host cost."""
        kernel_info = ""
        if self._npu_avail is not None:
            kernel_fail = self._npu_solve_calls - int(self._npu_avail.item())
            kernel_info = f" kernel_solve={self._npu_solve_calls} kernel_avail_fail={kernel_fail}"
        logger.info(
            "[lplb] stats: count=%d%s out_of_scope=%d gate_reject=%s%s "
            "host_avg=%.3fms host_max=%.3fms host_calls=%d",
            self.count_calls,
            kernel_info,
            self.out_of_scope_experts,
            self.gate_reject,
            (
                f" relief_groups={self.replica_groups} max_k={self.max_replica_k}"
                f" out_of_scope_relief={self.out_of_scope_relief_experts}"
                f" pruned_groups={self.pruned_replica_groups}"
                f" pruned_load_aware={self.pruned_load_aware}"
            )
            if self._route_solver == "relief"
            else "",
            self._host_sum_ms / max(self._host_n, 1),
            self._host_max_ms,
            self._host_n,
        )
        if self._time_n:
            ts = self._time_sum
            logger.info(
                "[lplb] dbg-segments: calls=%d count=%.3fms ar=%.3fms solve=%.3fms "
                "map=%.3fms total=%.3fms (avg, synced-clock metric)",
                self._time_n,
                ts["count"] / self._time_n,
                ts["ar"] / self._time_n,
                ts["solve"] / self._time_n,
                ts["map"] / self._time_n,
                ts["total"] / self._time_n,
            )

    def metrics(self) -> dict[str, float]:
        """Monitoring metrics (host syncs inside; low-frequency callers only)."""
        n = max(self._time_n, 1)
        return {
            "out_of_scope_experts": self.out_of_scope_experts,
            "out_of_scope_relief_experts": self.out_of_scope_relief_experts,
            "pruned_replica_groups": self.pruned_replica_groups,
            "pruned_load_aware": self.pruned_load_aware,
            "relief_groups": self.replica_groups,
            "max_replica_k": self.max_replica_k,
            "relief_max_dup": self._relief_max_dup,
            "gate_reject": dict(self.gate_reject),
            "count_calls": self.count_calls,
            "avg_count_ms": self._time_sum["count"] / n,
            "avg_ar_ms": self._time_sum["ar"] / n,
            "avg_solve_ms": self._time_sum["solve"] / n,
            "avg_map_ms": self._time_sum["map"] / n,
            "avg_total_ms": self._time_sum["total"] / n,
            "timed_calls": self._time_n,
            "avg_host_ms": self._host_sum_ms / max(self._host_n, 1),
            "max_host_ms": self._host_max_ms,
            "host_calls": self._host_n,
        }

    # ---------------- low frequency: table building ----------------

    def build_all_layers(self, moe_layers: list) -> None:
        """Build the per-layer tables from each layer's initial placement
        at init and move them to the device."""
        first = moe_layers[0]
        self.device = first.log2phy.device
        self._ar_buffer = torch.zeros(first.log2phy.numel(), dtype=torch.int32, device=self.device)
        self._wk_buffer = torch.zeros(
            max(g["n_logical"] for g in _KERNEL_GEOMETRY.values()),
            dtype=torch.int32,
            device=self.device,
        )
        self._npu_avail = torch.zeros(1, dtype=torch.int32, device=self.device)
        n_inactive = 0
        for layer_id, layer in enumerate(moe_layers):
            global_map = getattr(layer, "global_expert_map", None)
            if global_map is None:
                logger.warning("[lplb] layer %s has no global_expert_map, LPLB inactive", layer_id)
                n_inactive += 1
                continue
            self.update_layer_tables(
                layer_id,
                global_map,
                layer.get_log2phy_map(),
                l2p_full=getattr(layer, "lplb_l2p_full", None),
                slots_per_rank=getattr(layer, "lplb_slots_per_rank", None),
            )
        logger.info(
            "[lplb] planner built: %s active / %s total layers, out_of_scope_experts=%s",
            len(self.tables) - n_inactive,
            len(moe_layers),
            self.out_of_scope_experts,
        )

    def _prune_replicas(
        self,
        phys: list[int],
        ranks: list[int],
        layer_id: int,
        e: int,
        tok: int = 0,
        rank_base: list[float] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Subset selection for K > max_dup groups (instead of degrading the
        whole group to static binding: a K>cap group collapsed to one
        replica concentrates all its traffic on one rank).

        The kernel table format hard-caps K at 4; an over-cap group keeps
        ``max_dup`` of its replicas in the table and the rest receive no
        traffic for this layer (legal: any replica can serve any token of
        the expert).

        Selection strategy (load-aware is a parity requirement, not an
        optimization -- round-robin selection leaves ~50% step-time on the
        table on skewed workloads):
        - load-greedy (rank_base given): pick the ``cap`` lightest ranks by
          static load + already-selected group shares;
        - round-robin fallback (no signal yet, e.g. the first build):
          equidistant picks from a (layer_id+e)-rotated start.
        Both deduplicate by rank first (smallest physical id wins).
        Returns (phys, ranks).
        """
        pairs = sorted(zip(phys, ranks))
        by_rank: dict[int, int] = {}
        for phy, rk in pairs:
            by_rank.setdefault(rk, phy)
        uniq = sorted(by_rank)  # ascending rank == ascending physical id
        n, cap = len(uniq), self._relief_max_dup
        if n <= cap:
            sel = uniq
        elif rank_base is not None and tok > 0:
            sel = sorted(sorted(uniq, key=lambda r: rank_base[r])[:cap])
            for r in sel:
                rank_base[r] += tok / cap
        else:
            start, step = (layer_id + e) % n, max(1, n // cap)
            picked: list[int] = []
            i = start
            while len(picked) < cap:
                cand = uniq[i % n]
                if cand not in picked:
                    picked.append(cand)
                i += step
            sel = sorted(picked)
        self.pruned_replica_groups += 1
        return [by_rank[r] for r in sel], sel

    def _relief_group_lists(
        self,
        tables,
        layer_id: int,
    ) -> tuple[list[list[int]], list[list[int]], int, int]:
        """Build the (rank_lists, phy_lists) consumed by
        ``build_relief_plan_multi`` from the placement CSR.

        Pure host-side pipeline.  Load-aware pruning: over-cap
        groups are greedy by descending hist traffic (big groups first
        grab the light ranks); a selected group adds tok/cap to the rank
        load estimate.  K=1 experts contribute their static host traffic
        to the baseline; 2<=K<=cap groups are balanced at runtime by the
        relief solver and stay out of the selection estimate.
        """
        hist = self._last_hist.get(layer_id)
        sel_over: dict[int, tuple[list[int], list[int]]] = {}
        if hist is not None and len(hist) == tables.n_logical and tables.max_k > self._relief_max_dup:
            try:
                h = hist.tolist()
            except Exception:  # device sync failure etc.: no signal, all round-robin
                h = None
            if h is not None:
                starts = tables.replica_start.tolist()
                ranks_all = tables.replica_rank.tolist()
                rank_base = [0.0] * tables.ep_size
                over = []
                for e in range(tables.n_logical):
                    k = starts[e + 1] - starts[e]
                    if k == 1:
                        rank_base[ranks_all[starts[e]]] += h[e]
                    elif k > self._relief_max_dup:
                        over.append(e)
                for e in sorted(over, key=lambda x: -h[x]):
                    lo, hi = starts[e], starts[e + 1]
                    sel_over[e] = self._prune_replicas(
                        tables.replica_phy[lo:hi].tolist(),
                        ranks_all[lo:hi],
                        layer_id,
                        e,
                        tok=h[e],
                        rank_base=rank_base,
                    )
                if over:
                    self.pruned_load_aware += len(over)
        rank_lists: list[list[int]] = []
        phy_lists: list[list[int]] = []
        entries = 0
        moves = 0
        for e in range(tables.n_logical):
            lo = int(tables.replica_start[e])
            hi = int(tables.replica_start[e + 1])
            if e in sel_over:
                phys, ranks = sel_over[e]
            else:
                ranks = tables.replica_rank[lo:hi].tolist()
                phys = tables.replica_phy[lo:hi].tolist()
                if hi - lo > self._relief_max_dup:
                    phys, ranks = self._prune_replicas(phys, ranks, layer_id, e)
            entries += len(ranks)
            moves += len(ranks) * (len(ranks) - 1) // 2
            rank_lists.append(ranks)
            phy_lists.append(phys)
        return rank_lists, phy_lists, entries, moves

    def _prepare_native_route(self, layer_id, tables, view, map_view, local_slots=None):
        """Build the per-layer plan of the selected solver arm (or clear
        the stale one when the layer cannot be served natively)."""
        self._native_route_tables.pop(layer_id, None)
        self._relief_plans.pop(layer_id, None)
        if self.device is None or self.device.type != "npu" or tables is None:
            return
        if self._route_solver == "relief":
            # The relief arm is decoupled from the dup=2 view machinery:
            # the plan is built straight from the placement CSR, so
            # placements the lp topology cannot map still balance.
            if (
                not self._has_relief_multi
                or not (0 < tables.n_logical <= 512 and tables.n_logical % 8 == 0)
                or tables.ep_size not in (8, 16)
                or tables.n_replica_groups == 0
                or local_slots is None
            ):
                return
            rank_lists, phy_lists, entries, moves = self._relief_group_lists(tables, layer_id)
            plan, tbl, n_weights = build_relief_plan_multi(
                rank_lists, phy_lists, tables.ep_size, self._relief_max_dup
            )
            self._relief_plans[layer_id] = (
                plan.contiguous().to(self.device),
                tbl.contiguous().to(self.device),
                tables.ep_size,
                n_weights,
                entries,
                moves,
            )
            return
        if (
            not self._has_route
            or view is None
            or map_view is None
            or not (0 < tables.n_logical <= 512 and tables.n_logical % 8 == 0)
            or tables.ep_size not in (8, 16)
            or view.dup != 2
            or sorted(view.ratio_idx.tolist()) != list(range(tables.ep_size * view.dup))
        ):
            return
        fake = map_view.log2fake
        rank, lane = fake // 32, fake % 32
        home = map_view.out_translate[rank * 34 + lane]
        split = lane < 2
        replica = home.clone()
        replica[split] = map_view.out_translate[
            map_view.o2r[rank[split], lane[split]].long() * 34 + 32 + lane[split]
        ]
        slot = torch.where(split, rank * 2 + lane, -1)
        table = torch.stack((home, replica, slot)).int()
        v = (
            table,
            view.wk_src.int(),
            view.wk_idx.int(),
            view.wk_scale,
            view.r2o,
            view.phy2log,
            map_view.ow_idx[torch.argsort(view.ratio_idx)].int(),
        )
        v = (*v, build_matrix_plan(view.r2o))
        self._native_route_tables[layer_id] = tuple(t.contiguous().to(self.device) for t in v)

    def update_layer_tables(
        self,
        layer_id: int,
        global_expert_map: torch.Tensor,
        log2phy: torch.Tensor | None = None,
        heat: torch.Tensor | None = None,
        l2p_full: torch.Tensor | None = None,
        slots_per_rank: int | None = None,
    ) -> None:
        """Rebuild one layer's tables at a placement refresh (host-side
        build, then moved to the device; a minute-scale event).

        log2phy defaults to the layer module's current value (same source
        as the dispatch link, keeping them consistent).  heat: the
        per-logical-expert heat of the EPLB replacement (identical on all
        ranks), used as the weight of the legal-edge subset extraction --
        when the placement is not orientable, cold edges are dropped (dead
        copies) so the kernel view stays valid for any EPLB placement.
        l2p_full / slots_per_rank: the multi-replica placement truth and
        the explicit per-rank slot count -- required by the relief arm
        (the [R, E] map cannot express intra-rank duplicate slots);
        missing values fail fast instead of silently corrupting the
        routing table.
        """
        _t_rebuild_start = time.perf_counter()
        if self._route_solver == "relief":
            if l2p_full is None or slots_per_rank is None:
                raise RuntimeError(
                    "[lplb] relief solver requires l2p_full + slots_per_rank "
                    f"(layer={layer_id}): the [R,E] placement map cannot express "
                    "intra-rank duplicate slots"
                )
            local_slots = slots_per_rank
        else:
            # Only the complete placement yields the physical stride when
            # inactive replicas are dropped.
            local_slots = None
        # slots_per_rank must come from the pre-drop map: dropping edges
        # erases rank-0 cells and a post-hoc count under-reports.  The
        # relief arm uses the explicit truth (local_slots); the lp arm
        # keeps the inferred metric.
        stride = (
            local_slots
            if local_slots is not None
            else (slots_per_rank if slots_per_rank is not None else slots_per_rank_of(global_expert_map))
        )
        # The relief arm skips the orientability reduction (dropping
        # edges would destroy balancing candidates): the multi-replica
        # plan is built from the raw placement.
        reduced_map, n_dropped, n_total = (
            reduce_to_mappable(global_expert_map, log2phy, heat)
            if log2phy is not None and self._route_solver != "relief"
            else (global_expert_map, 0, 0)
        )
        if n_dropped:
            logger.info(
                "[lplb] layer=%s placement not orientable -> edge subset: dropped "
                "%d/%d edges (dead copies, static binding)",
                layer_id,
                n_dropped,
                n_total,
            )
            global_expert_map = reduced_map
        tables = build_layer_tables(
            global_expert_map,
            log2phy,
            stride,
            relief_max_dup=self._relief_max_dup,
            l2p_full=l2p_full,
        )
        if tables.n_edges == 0 and not (self._route_solver == "relief" and tables.n_replica_groups > 0):
            # no in-scope edges: the layer degrades to pure static binding
            # (except the relief arm with replica groups -- splitting does
            # not go through the edge table, K>=2 groups can still split)
            self._native_route_tables.pop(layer_id, None)
            self._relief_plans.pop(layer_id, None)
            self.tables.pop(layer_id, None)
            self.npu_views.pop(layer_id, None)
            self.npu_map_views.pop(layer_id, None)
            logger.info(
                "[lplb] layer=%s tables rebuilt: edges=0 out_of_scope=%d -> static binding",
                layer_id,
                tables.n_out_of_scope,
            )
            return
        # rebuild host-cost tracking (aggregated): the table build is a
        # main-process stall of ~20ms/layer at every placement refresh
        self._rebuild_host_n += 1
        _layer_ms = (time.perf_counter() - _t_rebuild_start) * 1000.0
        self._rebuild_host_ms += _layer_ms
        self._rebuild_host_max_ms = max(self._rebuild_host_max_ms, _layer_ms)
        if self._rebuild_host_n >= _REBUILD_LOG_EVERY:
            logger.info(
                "[lplb] rebuild host cost: %d layers, avg %.2fms/layer (max %.2fms)",
                self._rebuild_host_n,
                self._rebuild_host_ms / self._rebuild_host_n,
                self._rebuild_host_max_ms,
            )
            self._rebuild_host_n = 0
            self._rebuild_host_ms = 0.0
            self._rebuild_host_max_ms = 0.0
        if self._route_solver == "relief":
            # the relief arm needs no dup=2 view machinery (count goes
            # through route_prepare, solve+map through relief_finish_multi);
            # under mixed placements the views are usually unmappable anyway
            view = None
            map_view = None
        else:
            view = build_npu_view(tables)
            map_view = build_map_view(tables, view) if view is not None else None
        self._prepare_native_route(layer_id, tables, view, map_view, local_slots)
        if self.device is not None:
            tables = tables.to_device(self.device)
            if view is not None:
                view = view.to_device(self.device)
            if map_view is not None:
                map_view = map_view.to_device(self.device)
        self.tables[layer_id] = tables
        self._map_bufs.pop(layer_id, None)  # edge count/shape changed: rebuild buffers
        if view is not None:
            self.npu_views[layer_id] = view
        else:
            self.npu_views.pop(layer_id, None)
        if map_view is not None:
            self.npu_map_views[layer_id] = map_view
        else:
            self.npu_map_views.pop(layer_id, None)
        logger.info(
            "[lplb] layer=%s tables rebuilt: edges=%d out_of_scope=%d npu_view=%s npu_map=%s%s",
            layer_id,
            tables.n_edges,
            tables.n_out_of_scope,
            "on" if view is not None else "off",
            "on" if map_view is not None else "off",
            (
                f" relief_groups={tables.n_replica_groups} max_k={tables.max_k}"
                f" out_of_scope_relief={tables.n_out_of_scope_relief}"
                f" (max_dup={self._relief_max_dup})"
                f" hist_signal={'on' if layer_id in self._last_hist else 'off'}"
            )
            if self._route_solver == "relief"
            else "",
        )

    # ---------------- high frequency: redirect ----------------

    def redirect(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        need_all_reduce: bool,
        ep_group,
    ) -> torch.Tensor | None:
        """count -> solve -> map; returns physical ids, or None to fall
        back to the static log2phy lookup.

        Host end-to-end timing (sync-free, always on): entry->exit
        wall-clock = the per-layer host cost added by LPLB.  Excludes the
        device's async tail and does not perturb the execution order
        (two perf_counter calls, ~0.2us).  ``topk_ids`` holds logical ids
        [T, K] straight from the router.
        """
        h0 = time.perf_counter()
        try:
            return self._redirect_impl(layer_id, topk_ids, need_all_reduce, ep_group)
        finally:
            d = (time.perf_counter() - h0) * 1e3
            self._host_sum_ms += d
            self._host_n += 1
            if d > self._host_max_ms:
                self._host_max_ms = d

    def _on_kernel_fallback(self, reason: str) -> None:
        """Unified exit of runtime kernel fallbacks: count + first WARNING
        with stack + fail-fast.  The first fallback logs with a stack
        (afterwards only counted) so a window gate can flag it red from
        either the counter or the log line; with lplb_fail_fast=true the
        current exception is re-raised (no silent degradation).  Call only
        inside an except block."""
        self.gate_reject[reason] = self.gate_reject.get(reason, 0) + 1
        if reason not in self._fallback_warned:
            self._fallback_warned.add(reason)
            logger.warning(
                "[lplb] kernel path fallback %s (first occurrence; later ones only "
                "counted; fail_fast=true raises)",
                reason,
                exc_info=True,
            )
        if self.fail_fast:
            raise

    def _redirect_impl(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        need_all_reduce: bool,
        ep_group,
    ) -> torch.Tensor | None:
        tables = self.tables.get(layer_id)
        if tables is None:
            return None
        relief_multi = self._relief_plans.get(layer_id) if self._route_solver == "relief" else None
        if (
            relief_multi is not None
            and self._has_relief_multi
            and not self.debug
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and 0 < topk_ids.numel() <= 2147483647 // 499
            and self._n_sms == 24
        ):
            # relief arm: count (route_prepare) then solve + map in one
            # fused op; mixed K=1..4 layers ride the same plan, K=1
            # columns stay static inside the table
            plan, tbl8, ep_size, n_weights, entries, moves = relief_multi
            hist, prefix = torch.ops._C_ascend.lplb_route_prepare(topk_ids, tables.n_logical)
            if need_all_reduce:
                dist.all_reduce(hist, group=getattr(ep_group, "device_group", ep_group))
                # global hist -> load-aware pruning signal (reference cache,
                # zero-copy; the device tensor is only tolist'ed at rebuild).
                # Local hists (need_all_reduce=False) are not cached: they
                # are not a full-rank view and would bias the signal.
                self._last_hist[layer_id] = hist
            out, _weights = torch.ops._C_ascend.lplb_relief_finish_multi(
                topk_ids,
                prefix,
                hist,
                tbl8,
                plan,
                self._npu_avail,
                ep_size,
                n_weights,
                entries,
                moves,
                self._relief_passes,
            )
            self.count_calls += 1
            self._relief_calls += 1
            self._npu_solve_calls += 1
            self._native_route_calls += 1
            return out
        route_tables = self._native_route_tables.get(layer_id)
        if (
            route_tables is not None
            and self._has_route
            and not self.debug
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and 0 < topk_ids.numel() <= 2147483647 // 499
            and self._n_sms == 24
        ):
            args = (*route_tables[:-1], self._npu_avail, self._refine_from, route_tables[-1])
            if need_all_reduce:
                hist, prefix = torch.ops._C_ascend.lplb_route_prepare(topk_ids, tables.n_logical)
                dist.all_reduce(hist, group=getattr(ep_group, "device_group", ep_group))
                out, ow = torch.ops._C_ascend.lplb_route_finish(topk_ids, prefix, hist, *args)
            else:
                out, ow = torch.ops._C_ascend.lplb_route(topk_ids, *args)
            self.count_calls += 1
            self._npu_solve_calls += 1
            self._native_route_calls += 1
            return out
        # Per-op path (debug observability, or layers the unified route
        # cannot serve but whose views exist).  count -> solve -> map one
        # op at a time; any error degrades this call to static binding.
        flat = topk_ids.reshape(-1).to(torch.int64)
        if flat.numel() == 0:
            return None
        t0 = self._tick()
        view = self.npu_views.get(layer_id)
        map_view = self.npu_map_views.get(layer_id)
        if view is None or map_view is None:
            return None  # no kernel topology for this layer: static binding
        # count: the kernel counts in the fake logical space; translate back
        # through the inverse permutation (a gather)
        try:
            fake_flat = map_view.log2fake[flat]
            total_256, matrix = torch.ops._C_ascend.lplb_count_idx(
                fake_flat,
                self._n_sms,
                256,  # block_dim: the segmentation parameter, not N_LOGICAL
            )
            hist = total_256[map_view.log2fake].to(torch.int32)
        except Exception:
            self._on_kernel_fallback("npu_count_error")
            return None
        self.count_calls += 1
        w_hist = hist
        t_ar0 = self._tick()
        if need_all_reduce:
            w_hist = self._ar_buffer[: hist.numel()].copy_(hist)
            # ep_group is a vllm GroupCoordinator patch; torch.distributed
            # only accepts the underlying registered ProcessGroup
            # (device_group, HCCL).  The collective must be entered by all
            # EP ranks of the group at the same layer -- the DP-attention
            # combination that could desynchronize it is rejected at startup.
            dist.all_reduce(w_hist, group=getattr(ep_group, "device_group", ep_group))
        t1 = self._tick()

        # solve: the fused variant replaces "wk build + solve + o_weight
        # fill/scatter" with one op (bit-exact against the per-op chain);
        # debug mode stays on the per-op variant for observability
        fused = not self.debug
        ratio_edges: torch.Tensor | None = None
        if fused:
            try:
                bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
                self._solve_npu_fused(layer_id, view, map_view, w_hist, bufs["ow"])
            except Exception:
                self._on_kernel_fallback("npu_fused_error")
                fused = False
                # recover the per-op input from the o_weight buffer
                # (view-space ratios incl. the 0.5 fallback)
                bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
                ow = bufs["ow"]
                ratio_edges = torch.where(view.flip, 1.0 - ow[map_view.ow_idx], ow[map_view.ow_idx])
        else:
            ratio_edges = self._solve_npu(view, w_hist)
        ratio: torch.Tensor | None = None
        if self.debug:
            ratio = torch.zeros(tables.n_logical, dtype=torch.float32, device=flat.device)
            ratio[tables.edge_expert] = ratio_edges
        t2 = self._tick()

        # map: exact integer splitting with deterministic dispersion
        out = self._map_stage(
            layer_id, tables, flat, hist, ratio_edges, view, map_view, fake_flat, matrix, fused=fused
        )
        if out is None:
            return None
        t3 = self._tick()
        if self.debug:
            self._log_call(layer_id, topk_ids, tables, ratio, hist, out, t0, t_ar0, t1, t2, t3)
        return out.reshape(topk_ids.shape).to(topk_ids.dtype)

    def _ensure_map_bufs(self, layer_id: int, tables: "LayerTables", device) -> dict:
        """Persistent map buffers (ratio/ow): lazily rebuilt when the table
        shapes change.  Removes the alloc+Fill stall points of per-call
        zeros/full in the map stage (a blocking alloc can drain the device
        queue in slow phases)."""
        bufs = self._map_bufs.get(layer_id)
        if (
            bufs is None
            or bufs["ratio"].numel() != tables.n_logical
            or bufs["ow"].numel() != tables.ep_size * 2
            or bufs["ratio"].device != device
        ):
            bufs = {
                "ratio": torch.zeros(tables.n_logical, dtype=torch.float32, device=device),
                "ow": torch.full((tables.ep_size * 2,), FALLBACK_RATIO, dtype=torch.float32, device=device),
            }
            self._map_bufs[layer_id] = bufs
        return bufs

    def _map_stage(
        self,
        layer_id: int,
        tables: LayerTables,
        flat: torch.Tensor,
        hist: torch.Tensor,
        ratio_edges: torch.Tensor | None,
        view,
        map_view,
        fake_flat: torch.Tensor | None,
        matrix: torch.Tensor | None,
        fused: bool = False,
    ) -> torch.Tensor | None:
        """map: exact integer splitting, deterministic dispersion.

        The kernel's dispersion (cnt*499+41) % total degenerates to a
        499 quantum when 499 divides the population (an inherited quirk
        of the reference implementation, reproduced faithfully); the
        debug self-check tolerance accounts for it.
        """
        if fused and map_view is not None:
            try:
                o_weight = self._map_bufs[layer_id]["ow"]
                mapped_physical = torch.ops._C_ascend.lplb_map_idx_translated(
                    fake_flat,
                    o_weight.view(1, tables.ep_size, 2),
                    matrix,
                    map_view.o2r,
                    map_view.phy2log,
                    self._n_sms,
                    256,  # block_dim, same as count
                    map_view.out_translate,
                )
                return mapped_physical
            except Exception:
                self._on_kernel_fallback("npu_map_error")
                fused = False
                bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
                ow = bufs["ow"]
                # o_weight is view-space (incl. the 0.5 fallback); translate
                # back to the tables origin direction to rebuild the ratios
                ratio_edges = torch.where(view.flip, 1.0 - ow[map_view.ow_idx], ow[map_view.ow_idx])
        bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
        ratio = bufs["ratio"]
        ratio.zero_()
        ratio[tables.edge_expert] = ratio_edges
        try:
            o_weight = bufs["ow"]
            o_weight.fill_(FALLBACK_RATIO)
            view_ratio = torch.where(view.flip, 1.0 - ratio_edges, ratio_edges)
            o_weight[map_view.ow_idx] = view_ratio
            mapped_physical = torch.ops._C_ascend.lplb_map_idx_translated(
                fake_flat,
                o_weight.view(1, tables.ep_size, 2),
                matrix,
                map_view.o2r,
                map_view.phy2log,
                self._n_sms,
                256,  # block_dim, same as count
                map_view.out_translate,
            )
            return mapped_physical
        except Exception:
            self._on_kernel_fallback("npu_map_error")
            return None

    # ---------------- debug timing and logs ----------------

    def _tick(self) -> float:
        """Debug clock tick.  NPU ops are async, so sync before reading;
        zero overhead outside debug mode."""
        if not self.debug:
            return 0.0
        if self.device is not None and self.device.type != "cpu":
            with contextlib.suppress(Exception):
                torch.npu.synchronize()
        return time.perf_counter()

    def _log_call(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        t: LayerTables,
        ratio: torch.Tensor,
        hist: torch.Tensor,
        out_flat: torch.Tensor,
        t0: float,
        t_ar0: float,
        t1: float,
        t2: float,
        t3: float,
    ) -> None:
        """Per-call log + map self-check (per-edge actual/expected origin
        split)."""
        # self-check: histogram the output by physical id and verify the
        # per-edge split exactly.  Kernel-map mode: the (cnt*499+41)%n
        # dispersion degenerates to a 499 quantum when 499|n, so the
        # tolerance widens to min(n,499)+1
        kernel_map = layer_id in self.npu_map_views
        phys_space = int(max(t.phy_orig.max(), t.phy_copy.max(), t.log2phy_static.max())) + 1
        hist_out = torch.bincount(out_flat.to(torch.int64), minlength=phys_space)
        expect_orig = torch.round(ratio[t.edge_expert] * hist[t.edge_expert].float()).to(torch.int64)
        actual_orig = hist_out[t.phy_orig[t.edge_expert].to(torch.int64)]
        if kernel_map:
            tol = torch.clamp(hist[t.edge_expert].to(torch.int64), max=499) + 1
            n_mismatch = int(((expect_orig - actual_orig).abs() > tol).sum())
        else:
            n_mismatch = int((expect_orig != actual_orig).sum())
        in_scope_tok = int(hist[t.in_scope].sum())

        # dual-path histogram + per-token in-scope count: separates count
        # chain bugs (hdiff != 0) from routing collapse (hdiff == 0 but
        # concentrated)
        ref_hist = torch.bincount(topk_ids.reshape(-1).to(torch.int64), minlength=t.n_logical)
        hist_diff = int((hist.to(torch.int64) - ref_hist).abs().sum())
        _k = min(6, t.n_logical)
        _hv, _hi = torch.topk(hist, k=_k)
        _rv, _ri = torch.topk(ref_hist, k=_k)
        hist_top = ",".join(f"E{i}:{v}" for i, v in zip(_hi.tolist(), _hv.tolist()))
        ref_top = ",".join(f"E{i}:{v}" for i, v in zip(_ri.tolist(), _rv.tolist()))
        pt = t.in_scope[topk_ids.to(torch.int64)].sum(dim=1)
        pt_min, pt_max = int(pt.min()), int(pt.max())
        pt_at_min, pt_n = int((pt == pt_min).sum()), int(pt.numel())

        edge_ratio = ratio[t.edge_expert].tolist()
        ratio_str = ",".join(f"{v:.2f}" for v in edge_ratio)
        logger.info(
            "[lplb] layer=%s T=%s K=%s | count %.3fms ar %.3fms solve %.3fms map %.3fms "
            "total %.3fms | edges=%s in_scope_tok=%s map_mismatch=%s ratio=[%s] | "
            "hdiff=%s hist=[%s] ref=[%s] pt=%s..%s(%s/%s)",
            layer_id,
            topk_ids.shape[0],
            topk_ids.shape[1],
            (t_ar0 - t0) * 1e3,
            (t1 - t_ar0) * 1e3,
            (t2 - t1) * 1e3,
            (t3 - t2) * 1e3,
            (t3 - t0) * 1e3,
            t.n_edges,
            in_scope_tok,
            n_mismatch,
            ratio_str,
            hist_diff,
            hist_top,
            ref_top,
            pt_min,
            pt_max,
            pt_at_min,
            pt_n,
        )
        if n_mismatch > 0:
            logger.warning(
                "[lplb] layer=%s map split imprecise: %s edges deviate from expected",
                layer_id,
                n_mismatch,
            )
        self._time_sum["count"] += (t_ar0 - t0) * 1e3
        self._time_sum["ar"] += (t1 - t_ar0) * 1e3
        self._time_sum["solve"] += (t2 - t1) * 1e3
        self._time_sum["map"] += (t3 - t2) * 1e3
        self._time_sum["total"] += (t3 - t0) * 1e3
        self._time_n += 1

    def _solve_npu(self, view: NpuSolveView, w_hist: torch.Tensor) -> torch.Tensor:
        """LP solve kernel; returns the per-edge origin ratios [E] (fp32).

        The kernel already floors unavailable groups to 0.5 in-place (the
        probs are the final ratios) and accumulates the available group
        count into self._npu_avail in-place (read by the stats thread;
        the hot path stays sync-free).
        """
        self._npu_solve_calls += 1
        wk = self._wk_buffer
        wk.zero_()
        wk[view.wk_idx] = (w_hist[view.wk_src] * view.wk_scale).to(torch.int32)
        n_log = _KERNEL_GEOMETRY[view.r2o.shape[0]]["n_logical"]
        probs, _ = torch.ops._C_ascend.lplb_solve(
            wk[:n_log].view(1, view.r2o.shape[0], n_log // view.r2o.shape[0]),
            view.r2o,
            view.phy2log,
            self._npu_avail,
            self._refine_from,
        )
        # kernel ratios are view-space (view origin direction); flip edges
        # back to the tables origin direction
        p = probs.view(-1)[view.ratio_idx]
        return torch.where(view.flip, 1.0 - p, p)

    def _solve_npu_fused(
        self, layer_id: int, view: NpuSolveView, map_view, w_hist: torch.Tensor, o_weight: torch.Tensor
    ) -> None:
        """Fused solve: one op replaces "wk build + solve + o_weight
        fill/scatter".  Arithmetic is bit-exact against the per-op chain;
        o_weight lands directly in view space (the map op's input
        semantic) and no ratio intermediate is built.  The table
        conversions (int64->int32, ow_slot reorder) run once per view
        rebuild and cache in self._fused_tabs.  Errors propagate to the
        caller, which falls back to the per-op path."""
        self._npu_solve_calls += 1
        tabs = self._fused_tabs.get(layer_id)
        if tabs is None or tabs[0] is not view:
            e = view.r2o.shape[0] * view.dup
            slots = view.ratio_idx.tolist()
            if sorted(slots) != list(range(e)):
                # probability slots not a bijection onto the edges: the
                # fused scatter is undefined, use the per-op path
                raise ValueError(f"ratio_idx is not a permutation of [0, {e}); fused solve unavailable")
            inv = torch.argsort(view.ratio_idx)
            tabs = (
                view,
                view.wk_src.to(torch.int32),
                view.wk_idx.to(torch.int32),
                map_view.ow_idx[inv].to(torch.int32),
            )
            self._fused_tabs[layer_id] = tabs
        _, wk_src, wk_idx, ow_slot = tabs
        n_log = _KERNEL_GEOMETRY[view.r2o.shape[0]]["n_logical"]
        torch.ops._C_ascend.lplb_solve_fused(
            w_hist,
            wk_src,
            wk_idx,
            view.wk_scale,
            view.r2o,
            view.phy2log,
            self._npu_avail,
            ow_slot,
            o_weight,
            n_log // view.r2o.shape[0],
            self._refine_from,
        )


# ---------------- module singleton and gated entry ----------------

_PLANNER: LplbPlanner | None = None


def get_lplb_planner() -> LplbPlanner | None:
    return _PLANNER


def init_lplb_planner(eplb_config, moe_layers: list) -> LplbPlanner:
    """Called by the EPLB adaptor at init (level-1 validation happens in
    the config / adaptor)."""
    global _PLANNER
    planner = LplbPlanner(eplb_config)
    planner.build_all_layers(moe_layers)
    _PLANNER = planner
    return planner


def _is_graph_capturing() -> bool:
    """ACL graph capture detection (eager path only)."""
    try:
        res = torch.npu.is_current_stream_capturing()
        # In CPU-UT processes some test module may replace torch.npu with
        # a bare MagicMock whose call returns a truthy Mock and would trip
        # the gate for the whole suite.  The real call returns a bool.
        return isinstance(res, bool) and res
    except Exception:
        return False


def lplb_redirect(layer, topk_ids: torch.Tensor, in_profile_run: bool) -> torch.Tensor | None:
    """Branch entry of ``routed_experts._select_experts``.  None = fall
    back to the log2phy path.

    Gates (level 1 validated at init): level 2 profile run / level 3
    graph capture / level 4 token threshold.  Rejections count into
    planner.gate_reject; debug mode logs each one.
    """
    planner = _PLANNER
    if planner is None:
        return None
    reason = None
    if in_profile_run:
        reason = "profile_run"
    elif topk_ids.shape[0] < planner.min_tokens:
        reason = "min_tokens"
    elif _is_graph_capturing():
        reason = "graph_capture"
    if reason is not None:
        planner.gate_reject[reason] = planner.gate_reject.get(reason, 0) + 1
        if planner.debug:
            logger.debug(
                "[lplb] gate reject layer=%s reason=%s T=%s",
                getattr(layer, "eplb_layer_index", "?"),
                reason,
                topk_ids.shape[0],
            )
        return None
    try:
        comm_type = getattr(_EXTRA_CTX, "moe_comm_type", None)
    except AssertionError:
        # no forward context (called outside the forward path): treat as
        # zero-communication
        comm_type = None
    need_all_reduce = comm_type in (MoECommType.MC2, MoECommType.ALLTOALL, MoECommType.FUSED_MC2)
    ep_group = None
    if need_all_reduce:
        ep_group = getattr(layer.moe_config, "ep_group", None)
        if ep_group is None:
            planner.gate_reject["no_ep_group"] = planner.gate_reject.get("no_ep_group", 0) + 1
            return None
    return planner.redirect(layer.eplb_layer_index, topk_ids, need_all_reduce, ep_group)
