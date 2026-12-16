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
"""Virtual-topology adapter and plan builders for the LPLB NPU kernels.

Translates the per-layer edge tables (``tables.py``) into the virtual
topology the ``torch.ops._C_ascend.lplb_*`` kernels expect, and builds
the two kernel plan flavors: the LP coefficient plan of the lp arm
(``build_matrix_plan``) and the multi-replica relief plan
(``build_relief_plan_multi``).  After the
solve the per-edge origin ratios are read back out of the kernel output
probs.  The virtual view only feeds the kernels -- the numerical contract
is enforced at build time by the assertions in ``build_npu_view`` /
``build_map_view``.

Kernel contract (see ``csrc/lplb_plugin.cpp``):
- local_workload: int32 (n_group, G, n_local_logical), numel fixed at
  256 (EP8) or 512 (EP16) by the instantiated geometry;
- r2o: (G, D) int32 with values in [0, G); each column is built as a
  full permutation (the map kernel's inverse-mapping depends on it);
- phy2log: 1-D int32 with values in [0, n_logical); per-rank layout =
  [D balanced origin slots][n_local - D fixed slots][D copy slots];
- G=8 accepts D in {1, 2} (template instantiation); G * n_phy <= 512;
  at most two instances per logical expert;
- value-domain checks happen once, here at build time; the plugin hot
  path deliberately does no device-to-host validation (a per-call check
  costs ~380 us/layer and desynchronizes the ranks' host timelines).

Per-layer mappability (violations return None and the planner falls back
to static replica binding for that layer):
1. ep_size in {8, 16} (kernel geometry selection);
2. the (origin rank x copy rank) edge bipartite graph admits an
   orientation with one-side max degree <= 2, making r2o 2-colorable into
   full permutations.  Orientation is a free variable (the solver is
   symmetric in origin/copy); ``tables.orient_edges`` picks the optimal
   one, which is equivalent to "per-rank undirected incidence <= 4";
3. fixed-slot capacity: single-instance experts + out-of-scope
   placeholders per rank <= n_local - D.

Map-kernel view (``NpuMapView``): the map kernel's deployment geometry is
hard-wired to the canonical topology -- the origin slot of fake logical
id l is computed by the kernel as ``(l//32)*n_local + l%32``.  To reuse
it, a virtual deployment is constructed: in-scope edge k (oriented
(o, c), color d) occupies fake id l = o*32+d, out-of-scope experts take
free-pool ids with l%32 >= 2; inputs and outputs are translated through
log2fake/out_translate gathers in both directions.  Known limitation:
the kernel's dispersion ``(cnt*499+41)%total`` degenerates to a 499
quantum when 499 divides the population (inherited from the reference
implementation, faithfully reproduced).
"""

from dataclasses import dataclass

import torch

from vllm_ascend.distributed.eplb.lplb.tables import LayerTables, orient_edges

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
