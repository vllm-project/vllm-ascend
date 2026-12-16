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
"""LPLB: routing-time load balancing for duplicated experts.

Per layer per step the router's logical expert ids are rewritten right
before the ``log2phy`` static lookup:

    count (lplb_route_prepare) -> optional histogram all-reduce
    -> one fused op that solves the split weights and maps every id

Two solver arms, selected once at startup (``lplb_route_solver``):

- ``"lp"``: the LP interior-point route kernel over the dup=2 edge view.
  Requires the layer's placement to admit the kernel topology (EP size
  in {8, 16}, orientable edge graph); the plan is built from the
  virtual-topology views and the LP coefficient plan built in
  this module.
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
from dataclasses import dataclass

import torch
import torch.distributed as dist

from vllm.logger import logger
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType


# Neutral split weight used whenever the solver does not decide otherwise
# (mirrored by the NPU kernels as the tok==0 fallback).
FALLBACK_RATIO = 0.5


@dataclass
class LayerTables:
    """All static tables of one layer.  Rebuilt rarely, read often."""

    n_logical: int
    ep_size: int
    n_edges: int
    n_fixed: int  # single-instance (fixed) experts
    n_out_of_scope: int  # experts with >= 3 instances (edge-view scope)

    # Routing tables, [n_logical]
    edge_of_expert: torch.Tensor  # expert -> edge id; -1 when out of scope
    phy_orig: torch.Tensor  # global physical id of the origin slot (rank * slots_per_rank + slot)
    phy_copy: torch.Tensor  # global physical id of the copy slot
    log2phy_static: torch.Tensor  # static binding of out-of-scope experts (the layer log2phy)

    # Edge view (two-instance experts)
    edge_expert: torch.Tensor  # [E] int64 logical expert id of edge e
    edge_origin_rank: torch.Tensor  # [E] int64 rank hosting the origin instance
    edge_host_rank: torch.Tensor  # [E] int64 rank hosting the copy instance
    f_mat: torch.Tensor  # [R, n_logical] float32 fixed-load matrix (fixed + out-of-scope share)
    in_scope: torch.Tensor  # [n_logical] bool, edge-view scope mask

    # Multi-replica groups (relief view): an independent CSR over all
    # physical instances of every expert, built directly from the placement
    # and not from the two-instance edge machinery.
    replica_start: torch.Tensor  # [n_logical+1] int32 CSR offsets; T = replica_start[-1]
    replica_rank: torch.Tensor  # [T] int32 owning rank of each instance, ascending physical id per expert
    replica_phy: torch.Tensor  # [T] int32 global physical id of each instance
    group_of_expert: torch.Tensor  # [n_logical] int32; >= 2 instances -> group id, -1 = static
    max_k: int  # max instance count over all experts
    n_replica_groups: int  # number of experts with >= 2 instances
    n_out_of_scope_relief: int  # experts with more instances than the relief cap

    def to_device(self, device: torch.device) -> "LayerTables":
        moved = {}
        for name, value in vars(self).items():
            moved[name] = value.to(device) if torch.is_tensor(value) else value
        return LayerTables(**moved)


def slots_per_rank_of(global_expert_map: torch.Tensor) -> int:
    """Number of slots per rank, read off row 0 of the *unreduced* map.

    Only pass a placement map from before any edge dropping: after
    ``reduce_to_mappable`` erases cells of rank 0, counting row 0
    under-reports, and every derived global physical id
    (rank * slots_per_rank + slot) would be wrong.
    """
    return int((global_expert_map[0] != -1).sum().item())


def build_layer_tables(
    global_expert_map: torch.Tensor,
    log2phy_static: torch.Tensor,
    slots_per_rank: int | None = None,
    relief_max_dup: int = 4,
    l2p_full: torch.Tensor | None = None,
) -> LayerTables:
    """Build the per-layer tables from a per-layer global placement map.

    Args:
        global_expert_map: [ep_size, n_logical] int; values are the local
            slot of the logical expert on that rank, -1 when not placed
            (the ``init_eplb_config`` global_expert_map, or a map reduced
            by ``reduce_to_mappable``).
        log2phy_static: [n_logical] int32; this rank's static binding (the
            current log2phy of the layer).  Out-of-scope experts are bound
            through it so LPLB never changes their behaviour.
        slots_per_rank: slots per rank, taken from the *unreduced* map
            (``slots_per_rank_of``).  Must be given explicitly when the
            map passed in has already been reduced: the default inference
            under-reports after rank-0 cells were erased.
        relief_max_dup: instance cap for the relief out-of-scope metric
            (default 4).  Only affects ``n_out_of_scope_relief``; the CSR
            always records the placement truth (downgrading over-cap groups
            is done by the planner when it builds the relief plan).
        l2p_full: [n_logical, K_max] int ``logical_to_physical_map`` truth
            (-1 padded).  Preferred source for the multi-replica CSR: the
            [R, E] placement map is single-valued per (rank, expert) and
            cannot express two slots of one expert on the same rank (with
            duplicates the rank-0 row under-counts and every physical id
            goes wrong).  When given, the CSR / max_k / group counts are
            all built from it; otherwise the code falls back to the
            [R, E] de-duplicated view.  The edge view and f_mat always use
            the [R, E] map.
    """
    global_expert_map = global_expert_map.to(torch.int64).cpu()
    log2phy_static = log2phy_static.to(torch.int32).cpu()
    ep_size, n_logical = global_expert_map.shape
    truth_pairs: list[list[tuple[int, int]]] | None = None
    if l2p_full is not None:
        # slots_per_rank must be explicit here: the inference under-counts
        # when rank 0 hosts duplicate slots, which is exactly the case
        # that makes l2p_full necessary in the first place.
        if slots_per_rank is None:
            raise ValueError(
                "l2p_full requires explicit slots_per_rank (inference under-counts when rank 0 hosts duplicate slots)"
            )
        l2p_cpu = l2p_full.to(torch.int64).cpu()
        if l2p_cpu.ndim != 2 or l2p_cpu.shape[0] != n_logical:
            raise ValueError(f"l2p_full shape {tuple(l2p_cpu.shape)} incompatible with n_logical={n_logical}")
        truth_pairs = []
        for e in range(n_logical):
            phys = sorted(int(v) for v in l2p_cpu[e].tolist() if v >= 0)
            truth_pairs.append([(phy, phy // slots_per_rank) for phy in phys])
    if slots_per_rank is None:
        slots_per_rank = slots_per_rank_of(global_expert_map)

    placed = global_expert_map != -1  # [R, n_logical]
    ndup = placed.sum(dim=0)  # [n_logical]

    edge_expert: list[int] = []
    edge_origin_rank: list[int] = []
    edge_host_rank: list[int] = []
    phy_orig = torch.zeros(n_logical, dtype=torch.int32)
    phy_copy = torch.zeros(n_logical, dtype=torch.int32)
    f_mat = torch.zeros(ep_size, n_logical, dtype=torch.float32)
    n_fixed = 0
    n_out_of_scope = 0
    # Multi-replica CSR: instances ascending by physical id within each
    # expert (canonical, independent of the edge view).  Experts with no
    # instance (which should not happen) get a single entry pointing at
    # their static binding so the CSR still covers every expert.
    replica_start = [0]
    replica_rank: list[int] = []
    replica_phy: list[int] = []
    group_of_expert = torch.full((n_logical,), -1, dtype=torch.int32)
    n_replica_groups = 0
    n_out_of_scope_relief = 0
    max_k = 0

    for e in range(n_logical):
        n = int(ndup[e].item())
        if truth_pairs is not None:
            # relief CSR from the l2p truth (includes same-rank duplicate
            # slots); empty groups fall back to the static binding
            pairs = truth_pairs[e]
            if not pairs:
                static_phy = int(log2phy_static[e].item())
                pairs = [(static_phy, static_phy // slots_per_rank)]
        elif n >= 1:
            rs = placed[:, e].nonzero(as_tuple=True)[0]
            sl = global_expert_map[rs, e]
            pairs = sorted(
                zip(
                    (rs.to(torch.int64) * slots_per_rank + sl).tolist(),
                    rs.tolist(),
                )
            )
        else:
            static_phy = int(log2phy_static[e].item())
            pairs = [(static_phy, static_phy // slots_per_rank)]
        replica_phy.extend(phy for phy, _ in pairs)
        replica_rank.extend(rank for _, rank in pairs)
        replica_start.append(replica_start[-1] + len(pairs))
        max_k = max(max_k, len(pairs))
        if len(pairs) >= 2:
            group_of_expert[e] = n_replica_groups
            n_replica_groups += 1
            if len(pairs) > relief_max_dup:
                n_out_of_scope_relief += 1
        if n == 2:
            ranks = placed[:, e].nonzero(as_tuple=True)[0]
            slots = global_expert_map[ranks, e]
            phys = ranks.to(torch.int32) * slots_per_rank + slots.to(torch.int32)
            # Convention: the smaller global physical id is the origin.
            if int(phys[0]) <= int(phys[1]):
                orig_i, copy_i = 0, 1
            else:
                orig_i, copy_i = 1, 0
            edge_expert.append(e)
            edge_origin_rank.append(int(ranks[orig_i]))
            edge_host_rank.append(int(ranks[copy_i]))
            phy_orig[e] = phys[orig_i]
            phy_copy[e] = phys[copy_i]
        elif n == 1:
            r = int(placed[:, e].nonzero(as_tuple=True)[0].item())
            f_mat[r, e] = 1.0
            n_fixed += 1
        elif n >= 3:
            # Out of scope: instances share the load evenly under static
            # binding (only affects the solver's fixed-load constants)
            ranks = placed[:, e].nonzero(as_tuple=True)[0]
            f_mat[ranks, e] = 1.0 / n
            n_out_of_scope += 1
        # n == 0: unplaced expert, should not happen (worker placement
        # check would have flagged it); ignored.

    n_edges = len(edge_expert)

    edge_of_expert = torch.full((n_logical,), -1, dtype=torch.int32)
    if n_edges > 0:
        edge_of_expert[torch.tensor(edge_expert, dtype=torch.int64)] = torch.arange(n_edges, dtype=torch.int32)

    return LayerTables(
        n_logical=n_logical,
        ep_size=ep_size,
        n_edges=n_edges,
        n_fixed=n_fixed,
        n_out_of_scope=n_out_of_scope,
        edge_of_expert=edge_of_expert,
        phy_orig=phy_orig,
        phy_copy=phy_copy,
        log2phy_static=log2phy_static,
        edge_expert=torch.tensor(edge_expert, dtype=torch.int64),
        edge_origin_rank=torch.tensor(edge_origin_rank, dtype=torch.int64),
        edge_host_rank=torch.tensor(edge_host_rank, dtype=torch.int64),
        f_mat=f_mat,
        in_scope=edge_of_expert >= 0,
        replica_start=torch.tensor(replica_start, dtype=torch.int32),
        replica_rank=torch.tensor(replica_rank, dtype=torch.int32),
        replica_phy=torch.tensor(replica_phy, dtype=torch.int32),
        group_of_expert=group_of_expert,
        max_k=max_k,
        n_replica_groups=n_replica_groups,
        n_out_of_scope_relief=n_out_of_scope_relief,
    )


# Kernel contract: every column of ``r2o`` is a full permutation, i.e. a
# one-side degree of at most MAX_SIDE_DEG in the (origin rank x copy rank)
# bipartite graph.  Orientation is a free variable (the solver is symmetric
# in origin/copy), so an orientation exists iff the undirected graph is
# balance-orientable.
# One-side degree cap of an orientable edge set (kernel instantiates D=2).
MAX_SIDE_DEG = 2
# Edge count below which orientation is solved by exhaustive search (2^E
# cost); above it a memoized exact search takes over.
_EXHAUSTIVE_MAX_EDGES = 12


def edge_pairs_of_layer(
    dep_layer: torch.Tensor,
    n_logical: int,
) -> tuple[list[tuple[int, int, int]], torch.Tensor]:
    """Extract the in-scope edges of one layer (rank pairs of ndup==2 experts).

    Args:
        dep_layer: [G, S] int deployment table of logical expert ids.
        n_logical: total number of logical experts.

    Returns:
        edges: [(expert, r_a, r_b)] with unordered r_a < r_b, ascending by
            expert id (deterministic);
        ndup: [n_logical] int64 instance count per logical expert.
    """
    flat = dep_layer.reshape(-1).to(torch.int64)
    ranks = torch.arange(dep_layer.shape[0], dtype=torch.int64).repeat_interleave(dep_layer.shape[1])
    ndup = torch.bincount(flat, minlength=n_logical)
    edges: list[tuple[int, int, int]] = []
    for e in range(n_logical):
        if int(ndup[e]) != 2:
            continue
        rs = ranks[flat == e]
        a, b = int(rs[0]), int(rs[1])
        edges.append((e, min(a, b), max(a, b)))
    return edges, ndup


def _side_degrees(pairs: list[tuple[int, int]], flips: list[int], ep_size: int) -> tuple[list[int], list[int]]:
    """(out_deg, in_deg) after orientation; flip=1 swaps the edge (r_b is origin)."""
    out_deg = [0] * ep_size
    in_deg = [0] * ep_size
    for (a, b), f in zip(pairs, flips):
        o, c = (b, a) if f else (a, b)
        out_deg[o] += 1
        in_deg[c] += 1
    return out_deg, in_deg


def _deg_cost(out_deg: list[int], in_deg: list[int]) -> tuple[int, int]:
    """(max one-side degree, total violation); feasible iff max degree <= MAX_SIDE_DEG."""
    mx = max(max(out_deg), max(in_deg), 0)
    viol = sum(max(0, d - MAX_SIDE_DEG) for d in out_deg + in_deg)
    return mx, viol


def _orient_search(pairs: list[tuple[int, int]], ep_size: int) -> tuple[int, ...] | None:
    """Exact orientation by memoized DFS; each edge tries 'keep' then 'flip'.

    The state is (edge index, remaining out-degree, remaining in-degree);
    a failed state is never expanded again, bounding the state count by
    prod(processed edges + 1) <= 3^ep_size.  Each step prunes first: a rank
    whose remaining incident edges exceed its remaining total budget makes
    the branch unsolvable.  'Keep' is tried first, so the first solution
    found is the lexicographically smallest feasible orientation.
    """
    n = len(pairs)
    # Remaining incidence: after processing the first k edges, how many
    # edges are still attached to each rank.
    degree_left = [0] * ep_size
    for a, b in pairs:
        degree_left[a] += 1
        degree_left[b] += 1
    degree_at = [tuple(degree_left)]
    for a, b in pairs:
        degree_left[a] -= 1
        degree_left[b] -= 1
        degree_at.append(tuple(degree_left))
    failed: set[tuple] = set()

    def search(k: int, out_left: tuple[int, ...], in_left: tuple[int, ...]) -> tuple[int, ...] | None:
        if k == n:
            return ()
        state = (k, out_left, in_left)
        if state in failed:
            return None
        a, b = pairs[k]
        left = degree_at[k + 1]
        for flip in (0, 1):
            origin, copy = (b, a) if flip else (a, b)
            if not (out_left[origin] and in_left[copy]):
                continue
            next_out = list(out_left)
            next_in = list(in_left)
            next_out[origin] -= 1
            next_in[copy] -= 1
            if left[origin] > next_out[origin] + next_in[origin]:
                continue
            if left[copy] > next_out[copy] + next_in[copy]:
                continue
            rest = search(k + 1, tuple(next_out), tuple(next_in))
            if rest is not None:
                return (flip,) + rest
        failed.add(state)
        return None

    return search(0, (MAX_SIDE_DEG,) * ep_size, (MAX_SIDE_DEG,) * ep_size)


def orient_edges(pairs: list[tuple[int, int]], ep_size: int) -> list[int] | None:
    """Find an orientation with one-side degree <= MAX_SIDE_DEG; None if infeasible.

    Returns ``flips``: flips[k] = 1 means edge k is swapped (r_b becomes the
    origin side).  E <= 12 is solved exhaustively (2^E); larger edge sets go
    through the memoized exact search.  Among multiple feasible exhaustive
    solutions the one with the smallest max degree, then smallest violation,
    then lexicographically smallest is chosen; the search branch returns the
    lexicographically smallest.  Both are deterministic, so all ranks
    (running under AllGather-equal inputs) agree.
    """
    n = len(pairs)
    if n == 0:
        return []
    if n <= _EXHAUSTIVE_MAX_EDGES:
        best: tuple[int, int, int] | None = None
        best_mask = 0
        for mask in range(1 << n):
            flips = [(mask >> k) & 1 for k in range(n)]
            out_deg, in_deg = _side_degrees(pairs, flips, ep_size)
            mx, viol = _deg_cost(out_deg, in_deg)
            key = (mx, viol, mask)
            if best is None or key < best:
                best = key
                best_mask = mask
        flips = [(best_mask >> k) & 1 for k in range(n)]
        out_deg, in_deg = _side_degrees(pairs, flips, ep_size)
        if _deg_cost(out_deg, in_deg)[0] <= MAX_SIDE_DEG:
            return flips
        return None
    flips = _orient_search(pairs, ep_size)
    return list(flips) if flips is not None else None


def layer_mappable(dep_layer: torch.Tensor, n_logical: int, ep_size: int) -> bool:
    """Whether the layer placement is mappable by the kernels (after orientation)."""
    edges, _ = edge_pairs_of_layer(dep_layer, n_logical)
    pairs = [(a, b) for _, a, b in edges]
    return orient_edges(pairs, ep_size) is not None



def reduce_to_mappable(
    global_expert_map: torch.Tensor,
    log2phy_static: torch.Tensor,
    heat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Extract a legal edge subset: drop cold edges by heat until orientable.

    Free-form EPLB placements can exceed the kernel contract (one-side
    degree <= 2), which would make whole layers unmappable; the relaxation
    keeps only the hot, orientable subset (measured on real placement
    tables: 98.2-98.8% of the riding load retained, everything dropped is
    cold).  A dropped edge is a dead copy: the deployment is untouched, its
    traffic keeps the static binding.

    Args:
        global_expert_map: [ep_size, n_logical], values = local slot, -1
            when unplaced (same format as ``build_layer_tables``; not
            modified).
        log2phy_static: [n_logical] logical -> global physical id static
            binding (the routing baseline of the dead-copy semantics: keep
            the statically bound side, erase the other).
        heat: [>= n_logical] numeric vector of per-expert heat (EPLB
            aggregate statistics, identical on all ranks); None means
            uniform weights (maximizes retained edge count).

    Returns:
        (reduced_map, n_dropped, n_total_edges): reduced_map is a modified
        clone of [ep_size, n_logical]; the caller feeds it to
        ``build_layer_tables`` instead of the original.
    """
    m = global_expert_map.to(torch.int64).cpu().clone()
    ep_size, n_logical = m.shape
    log2phy = log2phy_static.to(torch.int64).cpu()
    slots_per_rank = slots_per_rank_of(global_expert_map)
    weight = heat.detach().cpu().float().flatten()[:n_logical] if heat is not None else torch.ones(n_logical)

    def pair_list() -> list[tuple[int, int, int]]:
        placed = m != -1
        ndup = placed.sum(dim=0)
        out: list[tuple[int, int, int]] = []
        for e in range(n_logical):
            if int(ndup[e].item()) != 2:
                continue
            rs = placed[:, e].nonzero(as_tuple=True)[0].tolist()
            out.append((e, min(rs), max(rs)))
        return out

    def erase_non_static(e: int, a: int, b: int) -> bool:
        """Erase e's non-static side; no-op (False) when the static binding is
        on neither side (pathological placement)."""
        static_phy = int(log2phy[e].item())
        phy_a = a * slots_per_rank + int(m[a, e].item())
        phy_b = b * slots_per_rank + int(m[b, e].item())
        if static_phy == phy_a and static_phy != phy_b:
            m[b, e] = -1
        elif static_phy == phy_b and static_phy != phy_a:
            m[a, e] = -1
        else:
            return False
        return True

    pairs = pair_list()
    n_total = len(pairs)
    n_dropped = 0
    while pairs:
        pair_only = [(a, b) for _, a, b in pairs]
        if orient_edges(pair_only, ep_size) is not None:
            break
        # Drop the coldest edge on the most congested rank (ties by expert
        # id; deterministic).
        deg = [0] * ep_size
        for _, a, b in pairs:
            deg[a] += 1
            deg[b] += 1
        worst = max(range(ep_size), key=lambda r: deg[r])
        cands = sorted(
            (p for p in pairs if worst in (p[1], p[2])),
            key=lambda p: (float(weight[p[0]].item()), p[0]),
        )
        erased = next((p for p in cands if erase_non_static(*p)), None)
        if erased is None:
            # Congested rank has no safely droppable edge: globally coldest
            # fallback.
            cands = sorted(pairs, key=lambda p: (float(weight[p[0]].item()), p[0]))
            erased = next((p for p in cands if erase_non_static(*p)), None)
        if erased is None:
            break  # everything pathological: give up, caller falls back to static binding
        n_dropped += 1
        pairs = pair_list()
    return m, n_dropped, n_total

# Kernel geometry table: each entry maps a world size to the kernel
# instantiation (GROUP_SIZE, N_LOGICAL).  The plugin TORCH_CHECK guards the
# geometry; a mismatching layer simply falls back to static binding.
_KERNEL_GEOMETRY = {
    8: dict(n_logical=256, dup=2),
    16: dict(n_logical=512, dup=2),
}
_MAP_DUP = 2  # the map kernel is only instantiated with D=2 (dup=1 views pad an identity column)
_MAX_DUP = 2  # maximum edge degree the adapter supports (kernel r2o one-side degree cap)


@dataclass
class NpuSolveView:
    """Per-layer virtual topology view (built on the host, moved on use)."""

    dup: int  # D
    r2o: torch.Tensor  # [G, D] int32
    phy2log: torch.Tensor  # [G * n_phy] int32
    ratio_idx: torch.Tensor  # [E] int64: position of each edge's origin ratio in the flattened probs
    flip: torch.Tensor  # [E] bool: True = view origin is the tables-side copy (flip back when reading ratios)
    edge_o: torch.Tensor  # [E] int64: oriented per-edge view origin rank (host bookkeeping)
    edge_c: torch.Tensor  # [E] int64: oriented per-edge view copy rank
    edge_color: torch.Tensor  # [E] int64: per-edge color d
    wk_idx: torch.Tensor  # [M] int64: fill position of each workload entry (virtual logical id)
    wk_src: torch.Tensor  # [M] int64: the real logical expert id it comes from
    wk_scale: torch.Tensor  # [M] float32: 1.0 or 1/ndup (out-of-scope share)

    def to_device(self, device: torch.device) -> "NpuSolveView":
        moved = {name: value.to(device) if torch.is_tensor(value) else value for name, value in vars(self).items()}
        return NpuSolveView(**moved)


@dataclass
class NpuMapView:
    """Virtual deployment view of the map kernel (geometry contract in the module docstring)."""

    log2fake: torch.Tensor  # [n_logical] int64: real logical id -> fake id l
    phy2log: torch.Tensor  # [G * 34] int32: virtual deployment (home slot identity, 255 elsewhere)
    o2r: torch.Tensor  # [G, 2] int32: origin rank -> copy rank (per-column permutation)
    ow_idx: torch.Tensor  # [E] int64: position of each edge ratio in the flattened o_weight[G*2]
    out_translate: torch.Tensor  # [G * 34] int64: fake physical slot -> real global physical id

    def to_device(self, device: torch.device) -> "NpuMapView":
        moved = {name: value.to(device) if torch.is_tensor(value) else value for name, value in vars(self).items()}
        return NpuMapView(**moved)


def _edge_coloring(origins: list[int], copies: list[int]) -> list[int] | None:
    """2-color the edge bipartite graph (alternating along paths/cycles).

    Returns None when the max degree exceeds 2 (the layer falls back to
    static binding).
    """
    n = len(origins)
    if n == 0:
        return []
    deg: dict[int, int] = {}
    for o, c in zip(origins, copies):
        deg[("l", o)] = deg.get(("l", o), 0) + 1
        deg[("r", c)] = deg.get(("r", c), 0) + 1
        if deg[("l", o)] > _MAX_DUP or deg[("r", c)] > _MAX_DUP:
            return None
    # Every connected component is a path or an even cycle: walk the
    # component and color alternately.
    adj: dict[tuple[str, int], list[int]] = {}
    for k in range(n):
        adj.setdefault(("l", origins[k]), []).append(k)
        adj.setdefault(("r", copies[k]), []).append(k)
    color = [-1] * n
    for start in range(n):
        if color[start] != -1:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            k = stack.pop()
            for node in (("l", origins[k]), ("r", copies[k])):
                for nxt in adj[node]:
                    if color[nxt] == -1:
                        color[nxt] = 1 - color[k]
                        stack.append(nxt)
    return color


def build_npu_view(tables: LayerTables) -> NpuSolveView | None:
    """Build the virtual topology view of one layer; None when unmappable.

    Requires a host-side LayerTables (the direct output of
    ``build_layer_tables``).  Edge orientation is optimized by
    ``orient_edges``: flipped edges use the tables-side copy as the view
    origin, and the planner flips ratios back when reading them
    (ratio_real = flip ? 1 - p : p).
    """
    geom = _KERNEL_GEOMETRY.get(tables.ep_size)
    if geom is None:
        return None
    G = tables.ep_size
    n_log = geom["n_logical"]
    local = n_log // G
    null_expert = n_log - 1
    n_edges = tables.n_edges
    origins = tables.edge_origin_rank.tolist()
    copies = tables.edge_host_rank.tolist()
    pairs = list(zip(origins, copies))
    flips = orient_edges(pairs, G)
    if flips is None:
        return None
    # Orientation: swap (origin, copy) of the view where flipped.
    origins = [c if f else o for (o, c), f in zip(pairs, flips)]
    copies = [o if f else c for (o, c), f in zip(pairs, flips)]
    colors = _edge_coloring(origins, copies)
    if colors is None:
        return None
    dup = max(colors) + 1 if colors else 1

    # r2o: real edges fill their column; each column is completed into a
    # full permutation (padding pairs are dummy edges with workload 0).
    r2o = torch.full((G, dup), -1, dtype=torch.int32)
    for d in range(dup):
        used_c = {copies[k] for k in range(n_edges) if colors[k] == d}
        used_o = {origins[k] for k in range(n_edges) if colors[k] == d}
        for k in range(n_edges):
            if colors[k] == d:
                r2o[copies[k], d] = origins[k]
        free_c = [c for c in range(G) if c not in used_c]
        free_o = [o for o in range(G) if o not in used_o]
        for c, o in zip(free_c, free_o):
            r2o[c, d] = o
    if int(r2o.min()) < 0:  # cannot trigger given the degree checks; defensive
        return None

    n_phy = local + dup
    phy2log = torch.full((G * n_phy,), null_expert, dtype=torch.int32)
    wk_idx: list[int] = []
    wk_src: list[int] = []
    wk_scale: list[float] = []
    ratio_idx: list[int] = []

    # In-scope edges: the origin takes virtual logical slot d (v = o*32+d),
    # the copy takes copy-slot d.
    for k in range(n_edges):
        o, c, d = origins[k], copies[k], colors[k]
        vid = o * local + d
        phy2log[o * n_phy + d] = vid
        phy2log[c * n_phy + local + d] = vid
        wk_idx.append(vid)
        wk_src.append(int(tables.edge_expert[k]))
        wk_scale.append(1.0)
        ratio_idx.append(o * dup + d)

    # Fixed load (nonzero f_mat entries): single-instance experts with
    # share=1.0, out-of-scope experts with their 1/ndup share; every
    # carrying rank takes one fixed slot (v = r*32 + slot), matching the
    # f_mat semantics of the solver.
    fixed_ptr = [dup] * G
    f_nonzero = (tables.f_mat != 0).nonzero()
    for r64, e64 in f_nonzero.tolist():
        slot = fixed_ptr[r64]
        if slot >= local:
            return None  # fixed-slot overflow (pathological placement): static fallback
        fixed_ptr[r64] += 1
        vid = r64 * local + slot
        phy2log[r64 * n_phy + slot] = vid
        wk_idx.append(vid)
        wk_src.append(e64)
        wk_scale.append(float(tables.f_mat[r64, e64]))

    # Value-domain assertions (host, once): the plugin hot path does no
    # per-call device-to-host validation, so build-time guarantees are
    # what keeps the kernel indexing safe.
    assert int(r2o.min()) >= 0 and int(r2o.max()) < G, "r2o values must be in [0, group_size)"
    assert int(phy2log.min()) >= 0 and int(phy2log.max()) < n_log, f"phy2log values must be in [0, {n_log})"

    return NpuSolveView(
        dup=dup,
        r2o=r2o,
        phy2log=phy2log,
        ratio_idx=torch.tensor(ratio_idx, dtype=torch.int64),
        flip=torch.tensor(flips, dtype=torch.bool),
        edge_o=torch.tensor(origins, dtype=torch.int64),
        edge_c=torch.tensor(copies, dtype=torch.int64),
        edge_color=torch.tensor(colors, dtype=torch.int64),
        wk_idx=torch.tensor(wk_idx, dtype=torch.int64),
        wk_src=torch.tensor(wk_src, dtype=torch.int64),
        wk_scale=torch.tensor(wk_scale, dtype=torch.float32),
    )


def build_map_view(tables: LayerTables, view: NpuSolveView) -> NpuMapView | None:
    """Derive the map_idx virtual deployment from the solve view.

    Layout conventions (aligned with the kernel arithmetic; n_local is 34
    for EP8 and 18 for EP16):
    - in-scope edge k (oriented origin rank o, copy rank c, color d, from
      the solve view bookkeeping): fake logical id l = o*32+d, origin
      slot = home(l) = o*34+d, copy slot = c*34+32+d;
    - out-of-scope / single-instance experts: free-pool ids with l%32 >= 2
      (avoiding the balancing slots [0, 2) prevents the kernel from
      splitting a non-in-scope expert), origin slot = home(l);
    - unused slots get phy2log = 255 (_NULL_EXPERT), a zero-load dummy.
    A dup==1 solve view is padded with a second identity-permutation
    column to satisfy the map kernel's D=2 instantiation.
    """
    geom = _KERNEL_GEOMETRY.get(tables.ep_size)
    if geom is None:
        return None
    G = tables.ep_size
    n_log = geom["n_logical"]
    local = n_log // G
    null_expert = n_log - 1
    n_edges = tables.n_edges
    origins = view.edge_o.tolist()
    copies = view.edge_c.tolist()
    colors = view.edge_color.tolist()
    flips = view.flip.tolist()
    dup = view.dup

    # Fake id assignment: in-scope edges take l = o*32+d (uniqueness of
    # (o, d) is guaranteed by the coloring).
    edge_fake = [o * local + d for o, d in zip(origins, colors)]
    if len(set(edge_fake)) != n_edges:
        return None
    used = set(edge_fake)
    n_logical = tables.n_logical
    edge_experts = set(tables.edge_expert.tolist())
    # Free pool: l%32 >= 2 (avoiding the balancing slots 0/1 of every
    # rank prevents accidental splitting).
    pool = [fake for fake in range(n_log) if fake % local >= _MAP_DUP and fake not in used]
    free_experts = [e for e in range(n_logical) if e not in edge_experts]
    if len(free_experts) > len(pool):
        return None
    log2fake = torch.full((n_logical,), -1, dtype=torch.int64)
    for k, e in enumerate(tables.edge_expert.tolist()):
        log2fake[e] = edge_fake[k]
    for e, fake in zip(free_experts, pool):
        log2fake[e] = fake

    # Virtual deployment phy2log: home slot identity (the kernel locates
    # the origin slot arithmetically from l), 255 elsewhere.
    n_local = local + _MAP_DUP
    phy2log = torch.full((G * n_local,), null_expert, dtype=torch.int32)
    for fake in edge_fake + pool[: len(free_experts)]:
        phy2log[(fake // local) * n_local + fake % local] = fake

    # o2r = inverse permutation of each r2o column (a dup==1 view is
    # padded with a second identity permutation first -- the map kernel is
    # only instantiated at D=2 and that column is all-dummy; inverting
    # after padding keeps every column a true permutation).
    if dup < _MAP_DUP:
        r2o_full = torch.cat([view.r2o, torch.arange(G, dtype=torch.int32).unsqueeze(1)], dim=1)
    else:
        r2o_full = view.r2o
    o2r = r2o_full.argsort(dim=0).to(torch.int32).contiguous()

    # o_weight fill positions and the output translation table.
    ow_idx = torch.tensor([o * _MAP_DUP + d for o, d in zip(origins, colors)], dtype=torch.int64)
    out_translate = torch.zeros(G * n_local, dtype=torch.int64)
    for k, e in enumerate(tables.edge_expert.tolist()):
        c, d, f = copies[k], colors[k], flips[k]
        phy_view_orig = int(tables.phy_copy[e] if f else tables.phy_orig[e])
        phy_view_copy = int(tables.phy_orig[e] if f else tables.phy_copy[e])
        fake = edge_fake[k]
        out_translate[(fake // local) * n_local + fake % local] = phy_view_orig
        out_translate[c * n_local + local + d] = phy_view_copy
    for e, fake in zip(free_experts, pool):
        out_translate[(fake // local) * n_local + fake % local] = int(tables.log2phy_static[e])

    # Value-domain assertions (host, once; same rationale as the solve view).
    assert int(phy2log.min()) >= 0 and int(phy2log.max()) < n_log, f"map phy2log values must be in [0, {n_log})"
    assert int(o2r.min()) >= 0 and int(o2r.max()) < G, "o2r values must be in [0, group_size)"

    return NpuMapView(
        log2fake=log2fake,
        phy2log=phy2log,
        o2r=o2r.contiguous(),
        ow_idx=ow_idx,
        out_translate=out_translate,
    )


# Layer-invariant LP coefficient plan for the lp route kernel: the plan path
# evaluates the split-weight LP directly on device from a flat int32 plan --
# the per-edge copy-column permutation (``copy_edges``, ordered as the
# original scalar row-sum walked them) followed by the constraint matrix
# template (rank balance rows, edge sum-to-one rows, Big-M column), each
# padded to 8-column alignment.  Built once per placement change from the
# solve view's ``r2o``.
def build_matrix_plan(replica_to_origin: torch.Tensor) -> torch.Tensor:
    """Build the flat int32 plan of the route kernel from ``r2o`` [G, D]."""
    group, duplicates = replica_to_origin.shape
    edges = group * duplicates
    columns = 2 * edges + group + 2
    stride = ((columns + 7) // 8) * 8
    template = torch.zeros((group + edges, stride), dtype=torch.float32)
    for rank in range(group):
        template[rank, 2 * edges + rank] = 1
        template[rank, 2 * edges + group] = -1
    for edge in range(edges):
        template[group + edge, edge] = 1
        template[group + edge, edges + edge] = 1
        template[group + edge, columns - 1] = -1

    # Order variable columns as in the original scalar row sum.
    lanes = torch.arange(duplicates, dtype=torch.int32)
    copy_edges = (replica_to_origin.cpu().int() * duplicates + lanes).sort(dim=1).values
    offset = ((edges + 7) // 8) * 8
    plan = torch.zeros(offset + template.numel(), dtype=torch.int32)
    plan[:edges].copy_(copy_edges.flatten())
    plan[offset:].copy_(template.flatten().view(torch.int32))
    return plan


# Placement-time plan construction for the NPU multi-replica Relief solver
# (arXiv 2611.11402): pure integer move-half steps replace the LP
# interior-point formulation -- for a sender/receiver replica pair,
# ``amount = min(|L[a] - L[b]| >> 1, mass[sender])`` is moved only when
# > 1, keeping ``sum(mass) == tok`` by construction.  ``moves`` is the fixed
# pairwise list the kernel iterates serially (expert order); the arithmetic
# itself lives in ``csrc/kernels/lplb_relief_kernel.cpp``.
def build_relief_plan_multi(
    rank_lists, phy_lists, ep_size: int, max_dup: int = 4
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build the multi-replica Relief plan straight from a placement.

    Args:
        rank_lists / phy_lists: per logical expert, the ranks and physical
            expert ids hosting its replicas (at least one entry each).
        ep_size: EP world size (rank bounds check).
        max_dup: instance cap, at most 4 (the kernel's hard limit; the
            planner degrades larger groups to static binding before calling
            this, so a group larger than max_dup raises).

    Returns:
        (plan, table, n_weights) where
          plan  int32 flat = replica_start[E+1] | replica_rank[T]
                           | replica_slot[T] | move_a[M] | move_b[M]
                           (T = entries; K=1 entries carry slot = -1)
          table int32 [8, E] = rows phy_0..phy_3 | wslot_0..wslot_2 | K
                               (-1 padding)
          n_weights = number of allocated weight slots
                      (== sum of K over the K >= 2 groups)
    """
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
    """Whether the in-tree LPLB operators are registered.

    The ``torch.ops._C_ascend.lplb_*`` operators exist once the extension
    is loaded on a supported SoC; on other SoCs the plugin compiles to
    nothing and this returns False, in which case the planner keeps every
    layer on static replica binding.
    """
    try:
        return hasattr(torch.ops._C_ascend, "lplb_solve")
    except Exception:
        return False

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
