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
"""LPLB: routing-time load balancing for duplicated experts"""

import contextlib
from dataclasses import dataclass

import torch
import torch.distributed as dist
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType


@dataclass
class LayerTables:
    """Per-layer placement truth. Rebuilt rarely, read often."""

    n_logical: int
    ep_size: int

    replica_start: torch.Tensor  # [n_logical+1] int32 CSR offsets; T = replica_start[-1]
    replica_rank: torch.Tensor  # [T] int32 owning rank of each instance, ascending physical id per expert
    replica_phy: torch.Tensor  # [T] int32 global physical id of each instance
    max_k: int  # max instance count over all experts
    n_replica_groups: int  # number of experts with >= 2 instances

    def to_device(self, device: torch.device, staging: dict[str, torch.Tensor] | None = None) -> "LayerTables":
        moved = {}
        for name, value in vars(self).items():
            if not torch.is_tensor(value):
                moved[name] = value
            elif staging is not None and device.type != "cpu":
                # Non-blocking DMA from this layer's pinned staging buffer.
                stage = _stage_host(staging, name, value, pin=True)
                stage.copy_(value)
                moved[name] = stage.to(device, non_blocking=True)
            else:
                moved[name] = value.to(device)
        return LayerTables(**moved)


def _host_view(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # Host tensors pass straight through (no D2H); device ones pay one copy.
    if tensor.device.type == "cpu":
        return tensor if tensor.dtype == dtype else tensor.to(dtype)
    return tensor.to(dtype).cpu()


def _stage_host(
    staging: dict[str, torch.Tensor],
    key: str,
    ref: torch.Tensor,
    pin: bool,
) -> torch.Tensor:
    # One host buffer per (owner, key); pinning falls back to pageable on CPU-only hosts.
    stage = staging.get(key)
    if stage is None or stage.shape != ref.shape or stage.dtype != ref.dtype:
        stage = torch.empty(ref.shape, dtype=ref.dtype)
        if pin:
            with contextlib.suppress(RuntimeError):
                stage = stage.pin_memory()
        staging[key] = stage
    return stage


def build_layer_tables(
    ep_size: int,
    log2phy_static: torch.Tensor,
    slots_per_rank: int,
    l2p_full: torch.Tensor,
) -> LayerTables:
    """Build the per-layer instance CSR from the placement truth (``l2p_full``)"""
    log2phy_static = _host_view(log2phy_static, torch.int32)
    l2p_cpu = _host_view(l2p_full, torch.int64)
    n_logical = log2phy_static.numel()
    if l2p_cpu.ndim != 2 or l2p_cpu.shape[0] != n_logical:
        raise ValueError(f"l2p_full shape {tuple(l2p_cpu.shape)} incompatible with n_logical={n_logical}")

    replica_start = [0]
    replica_rank: list[int] = []
    replica_phy: list[int] = []
    n_replica_groups = 0
    max_k = 0

    for e in range(n_logical):
        phys = sorted(int(v) for v in l2p_cpu[e].tolist() if v >= 0)
        if phys:
            pairs = [(phy, phy // slots_per_rank) for phy in phys]
        else:
            static_phy = int(log2phy_static[e].item())
            pairs = [(static_phy, static_phy // slots_per_rank)]
        replica_phy.extend(phy for phy, _ in pairs)
        replica_rank.extend(rank for _, rank in pairs)
        replica_start.append(replica_start[-1] + len(pairs))
        max_k = max(max_k, len(pairs))
        if len(pairs) >= 2:
            n_replica_groups += 1

    return LayerTables(
        n_logical=n_logical,
        ep_size=ep_size,
        replica_start=torch.tensor(replica_start, dtype=torch.int32),
        replica_rank=torch.tensor(replica_rank, dtype=torch.int32),
        replica_phy=torch.tensor(replica_phy, dtype=torch.int32),
        max_k=max_k,
        n_replica_groups=n_replica_groups,
    )


def build_relief_plan_multi(
    rank_lists, phy_lists, ep_size: int, max_dup: int = 4
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build the multi-replica Relief plan straight from a placement"""
    experts = len(rank_lists)
    if len(phy_lists) != experts or experts == 0 or ep_size <= 0 or not 1 <= max_dup <= 4:
        raise ValueError("expected matching rank/phy lists over a non-empty EP group")
    start = [0]
    ranks = []
    slots = []
    pairs = []
    table = [[-1] * experts for _ in range(8)]
    n_weights = 0
    for e in range(experts):
        group = sorted(zip((int(v) for v in phy_lists[e]), (int(v) for v in rank_lists[e])))
        k = len(group)
        if not 1 <= k <= max_dup:
            raise ValueError("replica count per expert must be in [1, max_dup]")
        if len({phy for phy, _ in group}) != k or len({rank for _, rank in group}) != k:
            raise ValueError("replica ids and ranks must be unique within an expert")
        base = start[-1]
        for j, (phy, rank) in enumerate(group):
            if not 0 <= rank < ep_size:
                raise ValueError("replica rank outside the EP group")
            ranks.append(rank)
            table[j][e] = phy
            if k >= 2:
                slots.append(n_weights)
                table[4 + j][e] = n_weights if j < k - 1 else -1
                n_weights += 1
            else:
                slots.append(-1)
        table[7][e] = k
        start.append(base + k)
        for a in range(base, base + k - 1):
            for b in range(a + 1, base + k):
                pairs.append((a, b))
    words = start + ranks + slots + [a for a, _ in pairs] + [b for _, b in pairs]
    return torch.tensor(words, dtype=torch.int32), torch.tensor(table, dtype=torch.int32), n_weights


def kernel_available() -> bool:
    """Whether the in-tree LPLB operators are registered and packaged for this SoC"""
    try:
        if not hasattr(torch.ops._C_ascend, "lplb_relief_finish_v5"):
            return False
        # The LPLB custom ops are packaged for A2 (ascend910b) and A3
        # (ascend910_93) only; the torch registrations exist on every SoC but
        # the aclnn entry points do not, so keep the static-replica fallback
        # elsewhere.
        from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type

        return get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3)
    except Exception:
        return False


def _relief_ub_bytes(n_logical: int, ep_size: int, entries: int, moves: int, n_weights: int) -> int:
    """Mirror of the C++ uniform-buffer budget check: plans over 160 KiB cannot be served."""
    return (
        4 * (n_logical + 1 + 2 * entries + 2 * moves)
        + 4 * n_logical
        + 8 * ep_size
        + 8 * (entries + 1)
        + 4 * entries
        + 4 * (n_weights + 1)
        + 32
        + 224
    )


def _relief_fixed_capacities(n_logical: int, max_dup: int) -> tuple[int, int, int, int]:
    """Worst-case relief buffer capacities for ``(n_logical, max_dup)``; fixed across refreshes."""
    max_entries = max_dup * n_logical
    max_moves = n_logical * max_dup * (max_dup - 1) // 2
    max_weights = (max_dup * n_logical + 7) & ~7
    max_plan_words = n_logical + 1 + 2 * max_entries + 2 * max_moves
    return max_entries, max_moves, max_weights, max_plan_words


class LplbPlanner:
    """LPLB state holder and per-step redirect. Owned by the EPLB adaptor and reached through the..."""

    def __init__(self, eplb_config) -> None:
        self.min_tokens: int = eplb_config.lplb_min_tokens
        self.tables: dict[int, LayerTables] = {}
        self.device: torch.device | None = None
        self.gate_reject: dict[str, int] = {}  # fallback/reject reason -> count
        self._skip_reasons: dict[int, str] = {}  # layer_id -> why LPLB is off for it
        self._relief_passes = 3  # sweeps saturate at 3 passes on replayed placements
        self._relief_max_dup = 4  # kernel table row-width hard cap
        self._kernels_ready = kernel_available()
        # lplb_relief_finish_v5 and lplb_count_hist are registered together
        # in csrc/torch_binding.cpp, so one presence check covers both.
        self._relief_bufs: dict[int, dict] = {}
        self._graph_possible = True
        try:
            from vllm.config import get_current_vllm_config

            mode = get_current_vllm_config().compilation_config.cudagraph_mode
            self._graph_possible = bool(str(mode).upper() != "NONE")
        except Exception:
            pass
        self._relief_plans: set[int] = set()
        self._last_hist: dict[int, torch.Tensor] = {}
        self.pruned_load_aware = 0  # groups selected with the load signal
        self._npu_avail: torch.Tensor | None = None  # int32 scalar, in-place kernel health
        self._last_placement: dict[int, tuple[int, int, torch.Tensor]] = {}  # committed host l2p per layer
        self._h2d_staging: dict[int, dict[str, torch.Tensor]] = {}  # per-layer pinned host staging buffers

    # ---------------- low frequency: table building ----------------

    def build_all_layers(self, moe_layers: list) -> None:
        """Build the per-layer tables from each layer's initial placement at init and move them to the device"""
        first = moe_layers[0]
        self.device = first.log2phy.device
        self._npu_avail = torch.zeros(1, dtype=torch.int32, device=self.device)
        for layer_id, layer in enumerate(moe_layers):
            ep_size = getattr(layer, "ep_size", None)
            if ep_size is None:
                logger.warning("[lplb] layer %s has no ep_size, LPLB inactive", layer_id)
                self._skip_reasons[layer_id] = "no_ep_size"
                continue
            # Bind this layer's EPLB layer state to (planner, index): the
            # router view and the refresh path verify this ownership before
            # touching planner tables, so layers of models the planner never
            # enumerated (draft, rebuilt) keep the static binding.
            layer_state = getattr(layer, "layer_state", None)
            if layer_state is not None:
                layer_state._lplb_layer_idx = layer_id
                layer_state._lplb_planner = self
            self.update_layer_tables(
                layer_id,
                ep_size,
                layer.get_log2phy_map(),
                l2p_full=getattr(layer, "lplb_l2p_full", None),
                slots_per_rank=getattr(layer, "lplb_slots_per_rank", None),
            )
        self._log_readiness(len(moe_layers))

    def _log_readiness(self, total: int) -> None:
        """One startup summary so LPLB degradation is never silent."""
        active = sum(1 for layer_id in self.tables if layer_id not in self._skip_reasons)
        counts: dict[str, int] = {}
        for reason in self._skip_reasons.values():
            counts[reason] = counts.get(reason, 0) + 1
        skipped = ", ".join(f"{reason}={count}" for reason, count in sorted(counts.items())) or "none"
        if active:
            logger.info("[lplb] planner built: %s/%s MoE layers active (skipped: %s)", active, total, skipped)
        else:
            logger.warning(
                "[lplb] planner built: 0/%s MoE layers active, keeping static replica binding (skipped: %s)",
                total,
                skipped,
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
        """Load-aware subset selection for K > max_dup groups instead of static binding."""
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
        return [by_rank[r] for r in sel], sel

    def _relief_group_lists(
        self,
        tables,
        layer_id: int,
    ) -> tuple[list[list[int]], list[list[int]], int, int]:
        """Build the (rank_lists, phy_lists) consumed by ``build_relief_plan_multi`` from the placement CSR"""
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

    def _update_relief_fixed_bufs(
        self,
        layer_id: int,
        plan: torch.Tensor,
        tbl: torch.Tensor,
        ep_size: int,
        n_weights: int,
        entries: int,
        moves: int,
        n_logical: int,
        device: torch.device,
    ) -> dict:
        """Allocate or update in-place the relief buffers so ``data_ptr()`` stays constant."""
        max_entries, max_moves, max_weights, max_plan_words = _relief_fixed_capacities(n_logical, self._relief_max_dup)
        bufs = self._relief_bufs.get(layer_id)
        reuse = (
            bufs is not None
            and "meta" in bufs
            and bufs.get("n_logical") == n_logical
            and bufs.get("ep_size") == ep_size
            and bufs.get("max_entries") == max_entries
            and bufs.get("max_moves") == max_moves
            and bufs.get("max_weights") == max_weights
            and bufs.get("max_plan_words") == max_plan_words
            and bufs["plan"].device == device
        )
        if not reuse:
            bufs = {
                "h0": torch.zeros(n_logical, dtype=torch.int32, device=device),
                "h1": torch.zeros(n_logical, dtype=torch.int32, device=device),
                "flip": 0,
                "weights": torch.zeros(max_weights, dtype=torch.float32, device=device),
                "plan": torch.zeros(max_plan_words, dtype=torch.int32, device=device),
                "tbl8": torch.zeros((8, n_logical), dtype=torch.int32, device=device),
                "meta": torch.zeros(4, dtype=torch.int32, device=device),
                "max_entries": max_entries,
                "max_moves": max_moves,
                "max_weights": max_weights,
                "max_plan_words": max_plan_words,
                "ep_size": ep_size,
                "n_logical": n_logical,
            }
            self._relief_bufs[layer_id] = bufs
        plan_c = plan.contiguous()
        tbl_c = tbl.contiguous()
        meta_c = torch.tensor([entries, moves, n_weights, ep_size], dtype=torch.int32)
        # Stage on the host, then issue the device copies as non-blocking DMAs.
        staging = self._h2d_staging.setdefault(layer_id, {})
        pin = device.type != "cpu"
        plan_stage = _stage_host(staging, "plan", bufs["plan"], pin)[: plan_c.numel()]
        plan_stage.copy_(plan_c)
        _stage_host(staging, "tbl8", bufs["tbl8"], pin).copy_(tbl_c)
        _stage_host(staging, "meta", bufs["meta"], pin).copy_(meta_c)
        bufs["plan"][: plan_c.numel()].copy_(plan_stage, non_blocking=True)
        bufs["tbl8"].copy_(staging["tbl8"], non_blocking=True)
        bufs["meta"].copy_(staging["meta"], non_blocking=True)
        return bufs

    def _prepare_native_route(self, layer_id, tables):
        """Build the per-layer relief plan (or clear the stale one when the layer cannot be served)"""
        self._relief_plans.discard(layer_id)
        if tables is None:
            self._relief_bufs.pop(layer_id, None)
            return
        if not self._kernels_ready:
            self._skip_reasons[layer_id] = "unsupported_soc_or_ops_missing"
        elif not (0 < tables.n_logical <= 512 and tables.n_logical % 8 == 0):
            self._skip_reasons[layer_id] = "unsupported_expert_count"
        elif tables.ep_size < 2:
            self._skip_reasons[layer_id] = "ep_size_lt_2"
        else:
            self._skip_reasons.pop(layer_id, None)
        if self.device is None or self.device.type != "npu":
            self._relief_bufs.pop(layer_id, None)
            return
        try:
            rank_lists, phy_lists, entries, moves = self._relief_group_lists(tables, layer_id)
            plan, tbl, n_weights = build_relief_plan_multi(rank_lists, phy_lists, tables.ep_size, self._relief_max_dup)
        except Exception as exc:
            self._skip_reasons[layer_id] = "plan_build_failed"
            self._relief_bufs.pop(layer_id, None)
            logger.warning("[lplb] layer=%s relief plan build failed -> static binding: %s", layer_id, exc)
            return
        max_entries, max_moves, max_weights, _ = _relief_fixed_capacities(tables.n_logical, self._relief_max_dup)
        ub_bytes = _relief_ub_bytes(tables.n_logical, tables.ep_size, max_entries, max_moves, max_weights) + 32
        if ub_bytes > 160 * 1024:
            logger.warning(
                "[lplb] layer=%s fixed relief plan exceeds the kernel UB budget "
                "(%d B > 160 KiB: E=%d ep=%d max_entries=%d max_moves=%d) -> static binding",
                layer_id,
                ub_bytes,
                tables.n_logical,
                tables.ep_size,
                max_entries,
                max_moves,
            )
            self._skip_reasons[layer_id] = "unsupported_expert_count"
            self._relief_bufs.pop(layer_id, None)
            return
        self._update_relief_fixed_bufs(
            layer_id,
            plan,
            tbl,
            tables.ep_size,
            n_weights,
            entries,
            moves,
            tables.n_logical,
            self.device,
        )
        self._relief_plans.add(layer_id)

    def update_layer_tables(
        self,
        layer_id: int,
        ep_size: int,
        log2phy: torch.Tensor | None = None,
        l2p_full: torch.Tensor | None = None,
        slots_per_rank: int | None = None,
    ) -> None:
        """Rebuild one layer's tables at a placement refresh (host-side build, then moved to the device

        Stream ownership: every caller runs on the main-thread compute stream
        (in async EPLB mode only after the transfer stream's
        ``_DeferredConsumedEvent``), so the in-place ``copy_`` updates into the
        fixed relief buffers are serialized against MoE forward reads by
        stream order alone.
        """
        if l2p_full is None or slots_per_rank is None:
            raise RuntimeError(
                "[lplb] relief solver requires l2p_full + slots_per_rank "
                f"(layer={layer_id}): the [R,E] placement map cannot express "
                "intra-rank duplicate slots"
            )
        l2p_cpu = _host_view(l2p_full, torch.int64)
        prev = self._last_placement.get(layer_id)
        prev_tables = self.tables.get(layer_id)
        # Over-capacity tables depend on the load signal, so replays must
        # still rebuild while a hist-driven pruning could pick a new subset.
        hist_pruning_pending = (
            prev_tables is not None and prev_tables.max_k > self._relief_max_dup and layer_id in self._last_hist
        )
        if (
            not hist_pruning_pending
            and prev is not None
            and prev[0] == ep_size
            and prev[1] == slots_per_rank
            and torch.equal(prev[2], l2p_cpu)
        ):
            logger.debug("[lplb] layer=%s placement replay -> table rebuild skipped", layer_id)
            return
        tables = build_layer_tables(
            ep_size,
            log2phy,
            slots_per_rank,
            l2p_cpu,
        )
        committed = (ep_size, slots_per_rank, l2p_cpu.clone())
        if tables.n_replica_groups == 0:
            self._relief_plans.discard(layer_id)
            self._relief_bufs.pop(layer_id, None)
            self.tables.pop(layer_id, None)
            self._skip_reasons[layer_id] = "no_redundant_experts"
            self._last_placement[layer_id] = committed
            logger.info(
                "[lplb] layer=%s tables rebuilt: no duplicated experts -> static binding",
                layer_id,
            )
            return
        self._prepare_native_route(layer_id, tables)
        if self.device is not None:
            tables = tables.to_device(self.device, self._h2d_staging.get(layer_id))
        self.tables[layer_id] = tables
        self._last_placement[layer_id] = committed
        logger.info(
            "[lplb] layer=%s tables rebuilt: relief_groups=%d max_k=%d (max_dup=%d) hist_signal=%s",
            layer_id,
            tables.n_replica_groups,
            tables.max_k,
            self._relief_max_dup,
            "on" if layer_id in self._last_hist else "off",
        )

    # ---------------- high frequency: redirect ----------------

    def redirect(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        need_all_reduce: bool,
        ep_group,
    ) -> torch.Tensor | None:
        """Rewrite topk_ids onto replica slots for this layer."""
        tables = self.tables.get(layer_id)
        if tables is None:
            return None
        if (
            layer_id in self._relief_plans
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and topk_ids.numel() <= 2147483647 // 499
        ):
            bufs = self._relief_bufs.get(layer_id)
            has_fixed = (
                bufs is not None
                and "meta" in bufs
                and bufs["h0"].numel() == tables.n_logical
                and bufs["h0"].device == topk_ids.device
            )
            if not has_fixed:
                # Fixed buffers absent or stale for this step (placement
                # refresh raced, or a device/geometry mismatch corner): the
                # layer keeps its static replica binding.
                self.gate_reject["no_fixed_bufs"] = self.gate_reject.get("no_fixed_bufs", 0) + 1
                return None
            if topk_ids.numel() == 0:
                if need_all_reduce:
                    flip = bufs["flip"]
                    hist = bufs[f"h{flip}"]
                    hist_next = bufs[f"h{1 - flip}"]
                    bufs["flip"] = 1 - flip
                    dist.all_reduce(hist, group=getattr(ep_group, "device_group", ep_group))
                    self._last_hist[layer_id] = hist
                    hist_next.zero_()
                return None
            flip = bufs["flip"]
            hist = bufs[f"h{flip}"]
            hist_next = bufs[f"h{1 - flip}"]
            bufs["flip"] = 1 - flip
            # Kernel errors fail fast on purpose: silently disabling LPLB on
            # this rank alone would diverge the EP all_reduce collectives and
            # hang the whole group.
            try:
                torch.ops._C_ascend.lplb_count_hist(topk_ids, hist, tables.n_logical)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"LPLB kernel failed on layer {layer_id} "
                    f"(ep_size={tables.ep_size}, tokens={topk_ids.shape[0]}): {exc}"
                ) from exc
            if need_all_reduce:
                dist.all_reduce(hist, group=getattr(ep_group, "device_group", ep_group))
                self._last_hist[layer_id] = hist
            try:
                out = torch.ops._C_ascend.lplb_relief_finish_v5(
                    topk_ids,
                    hist,
                    hist_next,
                    bufs["tbl8"],
                    bufs["plan"],
                    bufs["weights"],
                    self._npu_avail,
                    bufs["ep_size"],
                    bufs["max_weights"],
                    bufs["max_entries"],
                    bufs["max_moves"],
                    self._relief_passes,
                    bufs["meta"],
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"LPLB kernel failed on layer {layer_id} "
                    f"(ep_size={tables.ep_size}, tokens={topk_ids.shape[0]}): {exc}"
                ) from exc
            return out
        return None  # no relief plan for this layer: static binding


# ---------------- module singleton and gated entry ----------------

_PLANNER: LplbPlanner | None = None


def get_lplb_planner() -> LplbPlanner | None:
    return _PLANNER


def init_lplb_planner(eplb_config, moe_layers: list) -> LplbPlanner:
    """Called by the EPLB adaptor at init (level-1 validation happens in the config / adaptor)"""
    global _PLANNER
    planner = LplbPlanner(eplb_config)
    planner.build_all_layers(moe_layers)
    _PLANNER = planner
    return planner


def _is_graph_capturing() -> bool:
    """ACL graph capture detection."""
    try:
        res = torch.npu.is_current_stream_capturing()
        return isinstance(res, bool) and res
    except Exception:
        return False


def _effective_token_count(topk_ids: torch.Tensor) -> int:
    """Token count used by the ``min_tokens`` gate"""
    try:
        dp_meta = getattr(get_forward_context(), "dp_metadata", None)
    except AssertionError:
        dp_meta = None
    counts = getattr(dp_meta, "num_tokens_across_dp_cpu", None)
    if counts is not None and counts.numel() > 0:
        return int(counts.sum().item())
    return int(topk_ids.shape[0])


def lplb_redirect(layer, topk_ids: torch.Tensor, in_profile_run: bool) -> torch.Tensor | None:
    """Branch entry of ``routed_experts._select_experts``"""
    planner = _PLANNER
    if planner is None:
        return None
    reason = None
    if in_profile_run:
        reason = "profile_run"
    elif planner.min_tokens > 0 and _effective_token_count(topk_ids) < planner.min_tokens:
        reason = "min_tokens"
    elif planner._graph_possible and _is_graph_capturing():
        reason = "graph_capture"
    if reason is not None:
        planner.gate_reject[reason] = planner.gate_reject.get(reason, 0) + 1
        return None
    try:
        comm_type = getattr(_EXTRA_CTX, "moe_comm_type", None)
    except AssertionError:
        comm_type = None
    need_all_reduce = comm_type in (MoECommType.MC2, MoECommType.ALLTOALL, MoECommType.FUSED_MC2)
    ep_group = None
    if need_all_reduce:
        ep_group = getattr(layer.moe_config, "ep_group", None)
        if ep_group is None:
            planner.gate_reject["no_ep_group"] = planner.gate_reject.get("no_ep_group", 0) + 1
            return None
    return planner.redirect(layer.eplb_layer_index, topk_ids, need_all_reduce, ep_group)
