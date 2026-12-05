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
"""LPLB 逐层边缘表构建（低频路径，host 侧执行）。

设计依据：LPLB-P1-design.md §3.1（作用域约束）、§3.2（边缘表）、§4.2（LP 精确规格）。

只有"恰好 2 个物理实例"的逻辑专家入域（1 原件 + 1 副本，构成一条分流边）；
1 实例 = 固定专家，计入 rank 固定负载 f_r；≥3 实例 = 出域，走静态绑定，
其负载按均匀近似计入 f_r。LP 结构只是 (E, ep_size) 的函数，与"哪层"无关，
逐层差异全部体现在表内容上，因此重建时机 = 放置刷新（分钟级）。
"""

from dataclasses import dataclass

import torch

# LP 常数（§4.2）
BIG_M_COST = 1000.0  # 人工变量 x_M 的目标系数
FALLBACK_RATIO = 0.5  # LP 不可用时的兜底分流比例


@dataclass
class LayerTables:
    """单层 LPLB 的全部静态表。低频重建，高频只读。"""

    n_logical: int
    ep_size: int
    n_edges: int
    n_fixed: int  # 单实例（固定）专家数
    n_out_of_scope: int  # ≥3 实例（出域）专家数，监控指标 §5-6

    # 路由表 [n_logical] int32
    edge_of_expert: torch.Tensor  # 专家 → edge_id；非入域为 -1
    phy_orig: torch.Tensor  # 入域专家原件的全局物理 id（rank×slots_per_rank+slot）
    phy_copy: torch.Tensor  # 入域专家副本的全局物理 id
    log2phy_static: torch.Tensor  # 非入域专家的静态绑定物理 id（与层 log2phy 一致）

    # LP 静态结构（§4.2）
    edge_expert: torch.Tensor  # [E] int64，边 e 对应的逻辑专家 id
    a_static: torch.Tensor  # [NC, NV] float32，结构位（边行 one-hot / slack / m 列）
    w_rows: torch.Tensor  # [2E] int64，w 系数在 A 中的行（origin/host 各一）
    w_cols: torch.Tensor  # [2E] int64，w 系数在 A 中的列（a_e 列 / b_e 列）
    f_mat: torch.Tensor  # [R, n_logical] float32，固定负载矩阵（f = f_mat @ w）
    b_static: torch.Tensor  # [NC] float32，边行部分恒 1，rank 行高频填 -f_r
    c_vec: torch.Tensor  # [NV] float32，c[m]=1, c[x_M]=BIG_M_COST
    in_scope: torch.Tensor  # [n_logical] bool，入域掩码
    # 多副本组（12-01 relief 任意放置适配，§2.1）：与上方边表并存的独立视图，
    # relief 求解器直接由放置表构建 plan/table，不经过 dup=2 视图机器。
    replica_start: torch.Tensor  # [n_logical+1] int32，CSR 偏移；T=replica_start[-1]
    replica_rank: torch.Tensor  # [T] int32，各副本所在 rank；专家内按物理 id 升序
    replica_phy: torch.Tensor  # [T] int32，各副本全局物理 id（rank×slots_per_rank+slot）
    group_of_expert: torch.Tensor  # [n_logical] int32，≥2 副本专家 → 组 id；-1=静态
    max_k: int  # 全层最大副本数
    n_replica_groups: int  # ≥2 副本的专家数（组数）
    n_out_of_scope_relief: int  # K>relief_max_dup 的专家数（relief 臂出域口径）
    # 静态表模式（LPLB_MODE_FILE=static）：重建放置时用周期热度预解的边比例
    # [E] float32；redirect 跳过逐步 solve/AR，只做 count+map。None=未预解
    ratio_static: torch.Tensor | None = None

    @property
    def nc(self) -> int:
        return self.ep_size + self.n_edges

    @property
    def nv(self) -> int:
        return 2 * self.n_edges + self.ep_size + 2

    def to_device(self, device: torch.device) -> "LayerTables":
        moved = {}
        for name, value in vars(self).items():
            moved[name] = value.to(device) if torch.is_tensor(value) else value
        return LayerTables(**moved)


def slots_per_rank_of(global_expert_map: torch.Tensor) -> int:
    """每卡槽数：完整放置表 rank 0 行的已放置格数。

    只能传丢边前的放置表。reduce_to_mappable 抹掉 rank 0 的格子后数出来偏小，
    物理 id（rank × 每卡槽数 + 槽号）随之全错。
    """
    return int((global_expert_map[0] != -1).sum().item())


def build_layer_tables(
    global_expert_map: torch.Tensor,
    log2phy_static: torch.Tensor,
    slots_per_rank: int | None = None,
    relief_max_dup: int = 4,
    l2p_full: torch.Tensor | None = None,
) -> LayerTables:
    """由逐层全局放置表构建边缘表。

    Args:
        global_expert_map: [ep_size, n_logical] int，值为逻辑专家在该 rank 的
            局部槽位号，未放置为 -1（即 init_eplb_config 的 global_expert_map，
            或 reduce_to_mappable 丢边后的表）。
        log2phy_static: [n_logical] int32，该层当前 log2phy（本 rank 的静态绑定），
            用于非入域专家的映射，保证 LPLB 开启时对出域专家行为与原路径一致。
        slots_per_rank: 每卡槽数，取自丢边前的放置表（slots_per_rank_of）。
            传丢边后的表时必须显式给出：缺省按本表 rank 0 行数出，丢边抹掉
            rank 0 的格子后会偏小。
        relief_max_dup: relief 臂出域口径的副本上限（env 集中定义，默认 4）；
            只影响 n_out_of_scope_relief 统计，CSR 始终记录放置真值（K>上限
            组的降级由 planner 在构 plan 时做，见 build_relief_plan_multi 契约）。
        l2p_full: [n_logical, K_max] int 的 logical_to_physical_map 真值（-1 填充）。
            多副本 CSR 的真值来源（12-06 修复）：[R,E] 放置表单值，表达不了
            同 rank 双槽（139 main 窗实测：K=9 组被折叠成 K≤8、rank 0 行数槽
            数 16/17≠18 → 物理 id 全错）。给出时 replica CSR / max_k / 组数 /
            出域统计全部改由它构建；缺省回退旧口径（[R,E] 表去重视图）。
            gj/LP 路径（边表/f_mat）始终走 [R,E] 表，零改动。
    """
    global_expert_map = global_expert_map.to(torch.int64).cpu()
    log2phy_static = log2phy_static.to(torch.int32).cpu()
    ep_size, n_logical = global_expert_map.shape
    truth_pairs: list[list[tuple[int, int]]] | None = None
    if l2p_full is not None:
        # 必须显式给槽数：推断（数 rank 0 行）在有同 rank 重复时得 16/17≠18，
        # 正是 139 main 窗物理 id 全错的根因——校验放在推断之前
        if slots_per_rank is None:
            raise ValueError(
                "l2p_full requires explicit slots_per_rank "
                "(inference under-counts when rank 0 hosts duplicate slots)"
            )
        l2p_cpu = l2p_full.to(torch.int64).cpu()
        if l2p_cpu.ndim != 2 or l2p_cpu.shape[0] != n_logical:
            raise ValueError(
                f"l2p_full shape {tuple(l2p_cpu.shape)} incompatible with n_logical={n_logical}"
            )
        truth_pairs = []
        for e in range(n_logical):
            phys = sorted(int(v) for v in l2p_cpu[e].tolist() if v >= 0)
            truth_pairs.append([(phy, phy // slots_per_rank) for phy in phys])
    if slots_per_rank is None:
        slots_per_rank = slots_per_rank_of(global_expert_map)

    # 逐逻辑专家收集物理实例 (rank, slot)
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
    # 多副本组 CSR（§2.1）：专家内按物理 id 升序（canonical，脱离视图机器）；
    # n==0（未放置，不应出现）记单条目指向静态绑定，保证 CSR 覆盖每个专家。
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
            # 12-06：relief CSR 用 l2p 真值（含同 rank 双槽）；空组回退静态绑定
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
            # 约定：全局物理 id 较小者为原件（§3.1）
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
            # 出域：静态绑定语义下各实例均匀分担（只影响 LP 常数项 b）
            ranks = placed[:, e].nonzero(as_tuple=True)[0]
            f_mat[ranks, e] = 1.0 / n
            n_out_of_scope += 1
        # n == 0：未放置专家，不应出现（worker 有 check_expert_placement 兜底），忽略

    n_edges = len(edge_expert)
    nc = ep_size + n_edges
    nv = 2 * n_edges + ep_size + 2

    edge_of_expert = torch.full((n_logical,), -1, dtype=torch.int32)
    if n_edges > 0:
        edge_of_expert[torch.tensor(edge_expert, dtype=torch.int64)] = torch.arange(n_edges, dtype=torch.int32)

    # A 静态结构：x = [a(E), b(E), s(R), m, x_M]
    a_static = torch.zeros(nc, nv, dtype=torch.float32)
    w_rows = torch.zeros(2 * n_edges, dtype=torch.int64)
    w_cols = torch.zeros(2 * n_edges, dtype=torch.int64)
    for k in range(n_edges):
        # 边行：a_e + b_e = 1
        a_static[ep_size + k, k] = 1.0
        a_static[ep_size + k, n_edges + k] = 1.0
        # w 系数填充位置：rank 行 origin 处 a_e 列、host 处 b_e 列
        w_rows[k] = edge_origin_rank[k]
        w_cols[k] = k
        w_rows[n_edges + k] = edge_host_rank[k]
        w_cols[n_edges + k] = n_edges + k
    for r in range(ep_size):
        a_static[r, 2 * n_edges + r] = 1.0  # slack s_r
        a_static[r, 2 * n_edges + ep_size] = -1.0  # -m
    # x_M 列（NV-1）为 Big-M 列 = b - A·1，依赖 b，高频填充

    b_static = torch.zeros(nc, dtype=torch.float32)
    b_static[ep_size:] = 1.0  # 边行右端

    c_vec = torch.zeros(nv, dtype=torch.float32)
    c_vec[2 * n_edges + ep_size] = 1.0  # m
    c_vec[nv - 1] = BIG_M_COST  # x_M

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
        a_static=a_static,
        w_rows=w_rows,
        w_cols=w_cols,
        f_mat=f_mat,
        b_static=b_static,
        c_vec=c_vec,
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
# 边朝向与可映射性判定（2026-11-11 自 placement_repair.py 迁入；repair 本身已抽离，
# 见 lplb_repair.patch）。内核契约：r2o 每列是全排列 ⇒ 边二分图单侧度 ≤ MAX_SIDE_DEG。
# 朝向是自由变量（LP 对原件/副本对称），定向可行 ⟺ 无向关联度平衡可定向。
# ---------------------------------------------------------------------------

# 定向可行性的单侧度上限（内核 G=8 实例化 D=2）
MAX_SIDE_DEG = 2
# 穷举定向的边数上限（2^E 代价）；超出走带记忆的精确搜索
_EXHAUSTIVE_MAX_EDGES = 12


def edge_pairs_of_layer(
    dep_layer: torch.Tensor,
    n_logical: int,
) -> tuple[list[tuple[int, int, int]], torch.Tensor]:
    """逐层提取入域边（ndup==2 专家的两实例所在 rank 对）。

    Args:
        dep_layer: [G, S] int，逻辑专家 id 的部署表（SwiftBalance 输出格式）。
        n_logical: 逻辑专家总数。

    Returns:
        edges: [(expert, r_a, r_b)]，无序 r_a < r_b（按 expert id 升序，确定性）；
        ndup: [n_logical] int64，每逻辑专家实例数。
    """
    flat = dep_layer.reshape(-1).to(torch.int64)
    ranks = torch.arange(dep_layer.shape[0], dtype=torch.int64).repeat_interleave(
        dep_layer.shape[1]
    )
    ndup = torch.bincount(flat, minlength=n_logical)
    edges: list[tuple[int, int, int]] = []
    for e in range(n_logical):
        if int(ndup[e]) != 2:
            continue
        rs = ranks[flat == e]
        a, b = int(rs[0]), int(rs[1])
        edges.append((e, min(a, b), max(a, b)))
    return edges, ndup


def _side_degrees(
    pairs: list[tuple[int, int]], flips: list[int], ep_size: int
) -> tuple[list[int], list[int]]:
    """定向后的 (out_deg, in_deg)。flip=1 表示交换（r_b 作原件方）。"""
    out_deg = [0] * ep_size
    in_deg = [0] * ep_size
    for (a, b), f in zip(pairs, flips):
        o, c = (b, a) if f else (a, b)
        out_deg[o] += 1
        in_deg[c] += 1
    return out_deg, in_deg


def _deg_cost(out_deg: list[int], in_deg: list[int]) -> tuple[int, int]:
    """(最大单侧度, 总违例量)；可行 ⇔ 最大单侧度 ≤ MAX_SIDE_DEG。"""
    mx = max(max(out_deg), max(in_deg), 0)
    viol = sum(max(0, d - MAX_SIDE_DEG) for d in out_deg + in_deg)
    return mx, viol


def _orient_search(pairs: list[tuple[int, int]], ep_size: int) -> tuple[int, ...] | None:
    """精确定向（带记忆的深度优先）：每条边依次试「不翻」「翻」。

    状态 = (边序号, 各 rank 剩余出度, 各 rank 剩余入度)；同一状态失败一次后不再展开，
    状态数上限 ∏(已处理边数+1) ≤ 3^ep_size。每步先剪枝：某 rank 剩余关联边数超过它的
    剩余两侧额度之和即无解。先试「不翻」⇒ 首个解是字典序最小的可行定向（确定性）。
    """
    n = len(pairs)
    # 剩余关联度：第 k 步（处理完前 k 条边后）各 rank 还挂着的边数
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


def orient_edges(
    pairs: list[tuple[int, int]], ep_size: int
) -> list[int] | None:
    """求满足单侧度 ≤ MAX_SIDE_DEG 的定向；不可行返回 None。

    返回 flips：flip[k]=1 表示第 k 条边交换朝向（pairs 中 r_b 作原件方）。
    E ≤ 12 穷举（2^E）；更大边集走带记忆的精确搜索（冗余 16 的 16 条边）。
    穷举分支多个可行解取最大单侧度最小者，再取字典序最小者；搜索分支取
    字典序最小者（都是确定性，AllGather 下各 rank 一致）。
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
    """该层放置是否可被内核映射（含朝向优化后的判定）。"""
    edges, _ = edge_pairs_of_layer(dep_layer, n_logical)
    pairs = [(a, b) for _, a, b in edges]
    return orient_edges(pairs, ep_size) is not None


# ---------------------------------------------------------------------------
# 合法边子集抽取（2026-11-13，适配层放宽）：任意 EPLB 放置 → 内核几何。
#
# 背景：SwiftBalancer 自由放置的边二分图无向关联度 3-7，超出内核 r2o 单侧度
# ≤2 的契约 → build_npu_view 整层返回 None（26/26 层不可映射）。方案：放不下
# 就按热度贪心丢冷边（离线实测 4 张真实放置表：骑载负载保留 98.2-98.8%，
# 丢的全是冷边）。丢边语义 = 死副本：物理部署不动，LPLB 不骑该边，流量全走
# 静态绑定（log2phy 不变，行为与"该副本不存在"一致）。
#
# 实现取道 global_expert_map 层面：丢弃 = 在 map 克隆上抹掉该专家"非静态
# 绑定侧"的槽位，重跑 build_layer_tables 自动降级为单实例固定专家
# （f_mat[静态 rank]=1.0，路由完全不变），全部 LP 表结构无需手术。
# ---------------------------------------------------------------------------


def reduce_to_mappable(
    global_expert_map: torch.Tensor,
    log2phy_static: torch.Tensor,
    heat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int]:
    """放置表合法边子集抽取：不可定向时按热度贪心丢冷边直到 orient 可行。

    Args:
        global_expert_map: [ep_size, n_logical]，值 = 局部槽位号，未放置 -1
            （build_layer_tables 同格式，不会被修改）。
        log2phy_static: [n_logical]，逻辑 → 全局物理 id 静态绑定（死副本
            语义的路由基准：保留静态绑定侧，抹另一侧）。
        heat: [≥n_logical] 数值向量，逐逻辑专家热度（EPLB 聚合统计，全 rank
            一致）；None 时均匀权重（保留边数最大化）。

    Returns:
        (reduced_map, n_dropped, n_total_edges)：reduced_map 为克隆修改后的
        [ep_size, n_logical]；调用方用它替代原 map 走 build_layer_tables。
    """
    m = global_expert_map.to(torch.int64).cpu().clone()
    ep_size, n_logical = m.shape
    log2phy = log2phy_static.to(torch.int64).cpu()
    slots_per_rank = slots_per_rank_of(global_expert_map)
    weight = (
        heat.detach().cpu().float().flatten()[:n_logical]
        if heat is not None
        else torch.ones(n_logical)
    )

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
        """抹掉 e 的非静态绑定侧；静态绑定不在两端（病态放置）时不动，返回 False。"""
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
        # 丢最热拥堵 rank 上的最冷边（热度同权时按专家 id，确定性）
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
            # 拥堵 rank 无可安全丢弃的边 → 全局最冷兜底
            cands = sorted(pairs, key=lambda p: (float(weight[p[0]].item()), p[0]))
            erased = next((p for p in cands if erase_non_static(*p)), None)
        if erased is None:
            break  # 全部病态：放弃抽取，交由 build_npu_view 返回 None 走 torch
        n_dropped += 1
        pairs = pair_list()
    return m, n_dropped, n_total
