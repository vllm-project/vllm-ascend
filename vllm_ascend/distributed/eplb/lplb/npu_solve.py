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
"""solve 的 NPU 内核路径：逻辑置换适配器（总体计划 §P1-2）。

把每层边缘表（tables.py）翻译成 lplb_npu 内核要求的虚拟拓扑视图：
内核求解后把 probs 回填为逐边原件比例。虚拟视图只参与 LP 求解——
count/map 仍走已验证的 torch 路径（§4.1/§4.3），数值等价性不受本模块影响。

内核契约（lplb_npu csrc/ops/solve/op_plugin/solve_plugin.cpp）：
- local_workload：int32 (n_group, G, n_local_logical)，numel 恒 256
- r2o：(G, D) int32 值域 [0,G)；每列构造为全排列（map 逆映射的依赖，
  solve 本身只按值取行，本适配器保留全排列性质）
- phy2log：1-D int32 值域 [0,256)；每 rank 布局 =
  [D 个均衡原件槽][32-D 个固定槽][D 个副本槽]
- G=8 时 D ∈ {1,2}（模板实例化）；G × n_phy ≤ 512；每逻辑专家 ≤2 实例
- 值域校验在本适配器构建期做（见 build_npu_view/build_map_view 的断言）；
  plugin 热路径不做 D2H 校验（2026-11-13 起，性能：~380µs/层 + 失步源）

逐层可映射条件（不满足则返回 None，planner 回退 torch 求解）：
1. ep_size ∈ {8, 16}（按 _KERNEL_GEOMETRY 选内核几何；EP16 需 (16,2)@512 构建）
2. 边二分图（原件 rank × 副本 rank）**定向后**单侧最大度 ≤ 2 → 可 2-染色成全
   排列 r2o。朝向是自由变量（LP 对原件/副本对称）：tables.orient_edges
   穷举最优定向，判据等价于"每 rank 无向关联边数 ≤4"（§P4）
3. 固定槽容量：rank 内 单实例专家数 + 出域专家占位数 ≤ 32-D

map 内核视图（NpuMapView）：map_idx 的部署几何硬绑定官方拓扑——原件槽位由
`(e//32)*n_local + e%32` 编译期算术决定（n_local=34，COMBINED=1）。为复用内核，
构造虚拟部署：入域边 k（定向后 (o,c)，染色 d）占假逻辑 id ℓ=o*32+d，
出域专家分配 ℓ%32≥2 的自由池 id；输入输出经 log2fake/out_translate 双向
gather 翻译。已知限制：内核打散 `(cnt*499+41)%total` 在 499|n 时退化为 499
量子化（§2.5 原实现缺陷，内核忠实继承），精度要求高的场景回退 torch map。
"""

from dataclasses import dataclass

import torch

from vllm_ascend.distributed.eplb.lplb.tables import orient_edges  # 自 placement_repair 迁入（repair 已抽离）
from vllm_ascend.distributed.eplb.lplb.tables import LayerTables

# 内核几何表：每种内核构建对应一组 (GROUP_SIZE, N_LOGICAL)；视图按
# tables.ep_size 选择，内核侧 TORCH_CHECK 把关，不匹配该层回退 torch。
#   EP8  : (8,2)@256 —— lplb-handover-20261104 lplb-port/npu 预编译包
#   EP16 : (16,2)@512 —— lplb-work/npu-ep16 构建（count/map 需 GROUP_SIZE=16 重建）
_KERNEL_GEOMETRY = {
    8: dict(n_logical=256, dup=2),
    16: dict(n_logical=512, dup=2),
}
_MAP_DUP = 2  # map 内核仅实例化 D=2（dup=1 的视图补恒等列凑齐）
_MAX_DUP = 2  # 适配器支持的最大边度（内核 r2o 单侧度上限）


@dataclass
class NpuSolveView:
    """单层虚拟拓扑视图（host 构建，使用时下发 device）。"""

    dup: int  # D
    r2o: torch.Tensor  # [G, D] int32
    phy2log: torch.Tensor  # [G * n_phy] int32
    ratio_idx: torch.Tensor  # [E] int64：probs 展平后逐边原件比例的位置
    flip: torch.Tensor  # [E] bool：True=视图原件对应 tables 的副本（读比例时翻回）
    edge_o: torch.Tensor  # [E] int64：定向后逐边视图原件 rank（host 簿记）
    edge_c: torch.Tensor  # [E] int64：定向后逐边视图副本 rank
    edge_color: torch.Tensor  # [E] int64：逐边染色 d
    wk_idx: torch.Tensor  # [M] int64：workload 向量填充位置（虚拟逻辑 id）
    wk_src: torch.Tensor  # [M] int64：对应真实逻辑专家 id
    wk_scale: torch.Tensor  # [M] float32：1.0 或 1/ndup（出域分摊）

    def to_device(self, device: torch.device) -> "NpuSolveView":
        moved = {
            name: value.to(device) if torch.is_tensor(value) else value
            for name, value in vars(self).items()
        }
        return NpuSolveView(**moved)


@dataclass
class NpuMapView:
    """map_idx 内核的虚拟部署视图（几何契约见模块 docstring）。"""

    log2fake: torch.Tensor  # [n_logical] int64：真实逻辑 id → 假逻辑 id ℓ
    phy2log: torch.Tensor  # [G * 34] int32：虚拟部署（home 槽恒等，其余 255）
    o2r: torch.Tensor  # [G, 2] int32：原件 rank → 副本 rank（每列置换）
    ow_idx: torch.Tensor  # [E] int64：逐边比例在 o_weight[G*2] 展平后的位置
    out_translate: torch.Tensor  # [G * 34] int64：假物理槽 → 真实全局物理 id

    def to_device(self, device: torch.device) -> "NpuMapView":
        moved = {
            name: value.to(device) if torch.is_tensor(value) else value
            for name, value in vars(self).items()
        }
        return NpuMapView(**moved)


def _edge_coloring(origins: list[int], copies: list[int]) -> list[int] | None:
    """边二分图 2-染色（路径/环交替）。最大度 >2 返回 None（该层回退 torch）。"""
    n = len(origins)
    if n == 0:
        return []
    deg: dict[int, int] = {}
    for o, c in zip(origins, copies):
        deg[("l", o)] = deg.get(("l", o), 0) + 1
        deg[("r", c)] = deg.get(("r", c), 0) + 1
        if deg[("l", o)] > _MAX_DUP or deg[("r", c)] > _MAX_DUP:
            return None
    # 每个连通分量是路径或偶环：沿分量行走交替上色即可
    adj: dict[tuple[str, int], list[int]] = {}
    for k in range(n):
        adj.setdefault(("l", origins[k]), []).append(k)
        adj.setdefault(("r", copies[k]), []).append(k)
    color = [-1] * n
    for start in range(n):
        if color[start] != -1:
            continue
        # 从起点向两侧沿链/环扩展；分量内交替染色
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
    """由单层边缘表构建虚拟拓扑视图；不可映射返回 None。

    要求输入为 host 侧 LayerTables（build_layer_tables 的原始输出）。
    边朝向经 orient_edges 优化（§P4）：flip=1 的边以 tables 的副本方作视图原件，
    读比例时在 planner 侧翻回（ratio_real = flip ? 1-p : p）。
    """
    geom = _KERNEL_GEOMETRY.get(tables.ep_size)
    if geom is None:
        return None
    G = tables.ep_size
    n_log = geom["n_logical"]
    local = n_log // G
    null_expert = n_log - 1
    n_edges = tables.n_edges
    origins = tables.w_rows[:n_edges].tolist()
    copies = tables.w_rows[n_edges:].tolist()
    pairs = list(zip(origins, copies))
    flips = orient_edges(pairs, G)
    if flips is None:
        return None
    # 定向：视图 (origin, copy) 按 flip 交换
    origins = [c if f else o for (o, c), f in zip(pairs, flips)]
    copies = [o if f else c for (o, c), f in zip(pairs, flips)]
    colors = _edge_coloring(origins, copies)
    if colors is None:
        return None
    dup = max(colors) + 1 if colors else 1

    # r2o：真实边填入对应列，每列补全为全排列（补全对为 workload=0 的哑边）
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
    if int(r2o.min()) < 0:  # 度数检查保证不会触发，防御性断言
        return None

    n_phy = local + dup
    phy2log = torch.full((G * n_phy,), null_expert, dtype=torch.int32)
    wk_idx: list[int] = []
    wk_src: list[int] = []
    wk_scale: list[float] = []
    ratio_idx: list[int] = []

    # 入域边：原件占虚拟逻辑区第 d 槽（v = o*32+d），副本占副本区第 d 槽
    for k in range(n_edges):
        o, c, d = origins[k], copies[k], colors[k]
        vid = o * local + d
        phy2log[o * n_phy + d] = vid
        phy2log[c * n_phy + local + d] = vid
        wk_idx.append(vid)
        wk_src.append(int(tables.edge_expert[k]))
        wk_scale.append(1.0)
        ratio_idx.append(o * dup + d)

    # 固定负载（f_mat 非零项）：单实例专家 share=1.0；出域专家按 1/ndup 分摊，
    # 每个承载 rank 占一个固定槽（v = r*32 + 槽号），与 torch LP 的 f_r 同语义
    fixed_ptr = [dup] * G
    f_nonzero = (tables.f_mat != 0).nonzero()
    for r64, e64 in f_nonzero.tolist():
        slot = fixed_ptr[r64]
        if slot >= local:
            return None  # 固定槽溢出（病态放置），回退 torch
        fixed_ptr[r64] += 1
        vid = r64 * local + slot
        phy2log[r64 * n_phy + slot] = vid
        wk_idx.append(vid)
        wk_src.append(e64)
        wk_scale.append(float(tables.f_mat[r64, e64]))

    # 值域断言（host 一次性）：solve plugin 不再每调用做 D2H 校验（~380µs/层
    # 的队列排空 + rank 间失步源），改由本构建期保证内核索引安全。
    assert int(r2o.min()) >= 0 and int(r2o.max()) < G, "r2o 值域 [0, group_size) 越界"
    assert int(phy2log.min()) >= 0 and int(phy2log.max()) < n_log, (
        f"phy2log 值域 [0, {n_log}) 越界"
    )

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
    """由 solve 视图派生 map_idx 虚拟部署（几何随 tables.ep_size：EP8 n_local=34，EP16 n_local=18）。

    布局约定（与内核算术对齐）：
    - 入域边 k（定向后原件 rank o、副本 rank c、染色 d，取自 solve 视图簿记）：
      假逻辑 id ℓ=o*32+d，原件槽 = home(ℓ) = o*34+d，副本槽 = c*34+32+d
    - 出域/单实例专家：分配 ℓ%32 ≥ 2 的自由池 id（避开平衡区 [0,2) 槽位，
      防止内核把非入域专家误当入域做分流），原件槽 = home(ℓ)
    - 未用槽位 phy2log 填 255（_NULL_EXPERT），对应零负载哑专家
    dup==1 的 solve 视图补第二列恒等置换凑齐 map 内核的 D=2 实例化。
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
    pairs = list(zip(origins, copies))
    dup = view.dup

    # 假逻辑 id 分配：入域边 ℓ=o*32+d（(o,d) 唯一性由染色保证）
    edge_fake = [o * local + d for o, d in zip(origins, colors)]
    if len(set(edge_fake)) != n_edges:
        return None
    used = set(edge_fake)
    n_logical = tables.n_logical
    edge_experts = set(tables.edge_expert.tolist())
    # 自由池：ℓ%32 ≥ 2（避开各 rank 平衡区槽 0/1，防误分流）
    pool = [
        fake
        for fake in range(n_log)
        if fake % local >= _MAP_DUP and fake not in used
    ]
    free_experts = [e for e in range(n_logical) if e not in edge_experts]
    if len(free_experts) > len(pool):
        return None
    log2fake = torch.full((n_logical,), -1, dtype=torch.int64)
    for k, e in enumerate(tables.edge_expert.tolist()):
        log2fake[e] = edge_fake[k]
    for e, fake in zip(free_experts, pool):
        log2fake[e] = fake

    # 虚拟部署 phy2log：home 槽恒等（内核按 ℓ 算术定位原件槽），其余 255
    n_local = local + _MAP_DUP
    phy2log = torch.full((G * n_local,), null_expert, dtype=torch.int32)
    for fake in edge_fake + pool[: len(free_experts)]:
        phy2log[(fake // local) * n_local + fake % local] = fake

    # o2r = r2o 每列的逆置换（dup==1 时先补第二列恒等置换——map 内核只有
    # D=2 实例化，该列全哑；补列后再求逆，保证每列都是真置换）
    if dup < _MAP_DUP:
        r2o_full = torch.cat(
            [view.r2o, torch.arange(G, dtype=torch.int32).unsqueeze(1)], dim=1
        )
    else:
        r2o_full = view.r2o
    o2r = r2o_full.argsort(dim=0).to(torch.int32).contiguous()

    # o_weight 填充位置与输出翻译表
    ow_idx = torch.tensor(
        [o * _MAP_DUP + d for o, d in zip(origins, colors)], dtype=torch.int64
    )
    out_translate = torch.zeros(G * n_local, dtype=torch.int64)
    for k, e in enumerate(tables.edge_expert.tolist()):
        o, c, d, f = origins[k], copies[k], colors[k], flips[k]
        phy_view_orig = int(tables.phy_copy[e] if f else tables.phy_orig[e])
        phy_view_copy = int(tables.phy_orig[e] if f else tables.phy_copy[e])
        fake = edge_fake[k]
        out_translate[(fake // local) * n_local + fake % local] = phy_view_orig
        out_translate[c * n_local + local + d] = phy_view_copy
    for e, fake in zip(free_experts, pool):
        out_translate[(fake // local) * n_local + fake % local] = int(
            tables.log2phy_static[e]
        )

    # 值域断言（host 一次性，与 solve 视图同理——plugin 热路径不再做 D2H 校验）
    assert int(phy2log.min()) >= 0 and int(phy2log.max()) < n_log, (
        f"map phy2log 值域 [0, {n_log}) 越界"
    )
    assert int(o2r.min()) >= 0 and int(o2r.max()) < G, "o2r 值域 [0, group_size) 越界"

    return NpuMapView(
        log2fake=log2fake,
        phy2log=phy2log,
        o2r=o2r.contiguous(),
        ow_idx=ow_idx,
        out_translate=out_translate,
    )


def kernel_available() -> bool:
    """lplb_npu 扩展可用（算子已注册到 torch.ops.lplb_npu）。"""
    try:
        import lplb_npu  # noqa: F401
    except Exception:
        return False
    return hasattr(torch.ops, "lplb_npu") and hasattr(torch.ops.lplb_npu, "solve")
