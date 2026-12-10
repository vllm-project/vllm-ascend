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
"""Per-layer LPLB edge tables (low-frequency path, built on the host).

A logical expert enters the balancing scope only when it has exactly two
physical instances (one origin plus one copy, forming one split edge).
Single-instance experts are fixed: their load enters the per-rank fixed
load ``f_mat``.  Experts with three or more instances are out of scope for
the edge view: they keep static binding and their load is charged to the
carrying ranks evenly (``f_mat[r, e] = 1/ndup``).  The edge structure is a
pure function of the placement, so tables are rebuilt only when the
placement is refreshed (minute-scale); everything step-local lives in the
tensors themselves.

A parallel multi-replica view (CSR over all instances of every expert)
feeds the relief solver, which handles arbitrary duplication and does not
go through the two-instance edge machinery.
"""

from dataclasses import dataclass

import torch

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


# ---------------------------------------------------------------------------
# Edge orientation and mappability.
#
# Kernel contract: every column of ``r2o`` is a full permutation, which is
# equivalent to a maximum one-side degree of MAX_SIDE_DEG in the (origin
# rank x copy rank) bipartite graph.  Orientation is a free variable (the
# solver is symmetric in origin/copy), so an orientation exists iff the
# undirected graph is balance-orientable.
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Legal edge-subset extraction (adaptation-layer relaxation): map arbitrary
# EPLB placements onto the kernel geometry.
#
# Free-form EPLB placements can have undirected incidence 3-7 on the edge
# bipartite graph, beyond the kernel contract (r2o one-side degree <= 2),
# which would make whole layers unmappable.  The relaxation: when an edge
# set does not orient, drop cold edges greedily by heat until it does
# (measured on real placement tables: 98.2-98.8% of the riding load is
# retained; everything dropped is cold).  A dropped edge means a dead
# copy: the physical deployment is untouched, LPLB simply does not ride
# that edge and all of its traffic keeps the static binding (behaviour
# identical to "the copy does not exist").
#
# Implementation operates on the global_expert_map level: dropping erases
# the non-static-binding slot of the expert on a cloned map, and
# ``build_layer_tables`` then demotes it to a single-instance fixed expert
# automatically (f_mat[static rank] = 1.0, routing unchanged).
# ---------------------------------------------------------------------------


def reduce_to_mappable(
    global_expert_map: torch.Tensor,
    log2phy_static: torch.Tensor,
    heat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Extract a legal edge subset: drop cold edges by heat until orientable.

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
