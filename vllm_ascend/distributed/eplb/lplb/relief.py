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
"""Relief 求解器（arXiv 2611.11402v1）：整数逐边移半 Gauss–Seidel，替代 LP 本体。

动机（2026-11-30 离线回放，Qwen3 真实环放置 + 校准合成计数，lplb-work/tools/
relief_replay.py）：I=3 起 attainment ≥99.7%（LP 精确最优参照，scipy HiGHS）、
16k token 下 99.96–99.99%；skew 场景 even-0.5 固定劈半比 LP 贵 +11% 而 relief
I=1 已 99.0%；Jacobi 快照版在 skew 下振荡不收敛（36 passes 崩到 66%）——
live 读表是定性必需。整数移半把 solve 从 IPM 内核（477µs/层）换成一序列
gather/shift/min/scatter 纯整数操作，无 Cholesky、无 KKT、无收敛失败面。

算法（论文 Algorithm 1 的逐边串行语义）：

    gap = L[orig] − L[copy]
    limit = mass（gap>0，原件侧在家量）或 tok − mass（gap<0，已发量）
    delta = min(|gap| >> 1, limit)，仅 delta > RELIEF_EPS 才动
    L[orig] −= sgn·delta；L[copy] += sgn·delta；mass −= sgn·delta

输出 ratio_to_orig = mass / tok（tok=0 落 FALLBACK_RATIO），与 _solve_lp
同约定（原件侧份额），map 段零改动。

并行精确性：同轮边两两不共享 rank（build_relief_rounds 保证），轮内各边的
读改写互不相交 ⇒ 每轮一次向量化更新与论文逐边 Gauss–Seidel 位级等价——
这也是后续单算子内核（与 lplb_npu.solve 同形态）可直接复刻本模块算术的
前提：内核只收 (tok, fixed_load, origins, copies, rounds) 与本函数相同的
输入，轮次表由 host 在放置刷新时算好下发。

固定负载：f_mat @ w 含出域专家 1/ndup 份额（分数），调用方 round 成整数
计入 L 初始值；误差 ≤ 出域专家数/2 个 token（R16 放置无出域专家，误差 0）。

本模块只依赖 torch（原语进原语出，不感知 LayerTables/planner），便于
离线数值对拍与内核位级等价验证。
"""

import torch

from vllm_ascend.distributed.eplb.lplb.tables import FALLBACK_RATIO

# 移动阈值：delta 必须 > 1 个 token 才动（论文 ε = 1 LSB；delta≤1 的搬移
# 对 maxload 的改善小于其更新开销）
RELIEF_EPS = 1


def build_relief_rounds(
    origins: torch.Tensor, copies: torch.Tensor
) -> list[torch.Tensor]:
    """贪心边着色：同轮内边两两不共享任何 rank（冲突图独立集）。

    按边下标顺序、每条边取不与已着色邻边冲突的最小轮号——确定性，与
    device 无关；放置变更（分钟级）时重算一次。返回逐轮边下标 LongTensor
    列表（空边集返回 []）。轮数 ≤ 最大 rank 关联度 + 1（环放置 R16 实测
    4–6 轮，见 relief_replay）。
    """
    n_edges = int(origins.numel())
    if n_edges == 0:
        return []
    origin_list = origins.tolist()
    copy_list = copies.tolist()
    edge_round: list[int] = [0] * n_edges
    rank_rounds: dict[int, set[int]] = {}
    for k in range(n_edges):
        used = rank_rounds.get(origin_list[k], set()) | rank_rounds.get(copy_list[k], set())
        round_id = 0
        while round_id in used:
            round_id += 1
        edge_round[k] = round_id
        rank_rounds.setdefault(origin_list[k], set()).add(round_id)
        rank_rounds.setdefault(copy_list[k], set()).add(round_id)
    n_rounds = max(edge_round) + 1
    return [
        torch.tensor(
            [k for k in range(n_edges) if edge_round[k] == round_id], dtype=torch.int64
        )
        for round_id in range(n_rounds)
    ]


def relief_solve(
    tok: torch.Tensor,
    fixed_load: torch.Tensor,
    origins: torch.Tensor,
    copies: torch.Tensor,
    rounds: list[torch.Tensor],
    n_passes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """整数逐边移半求解。纯整数算术，无收敛失败面（avail 恒真）。

    Args:
        tok: [E] int，逐边 token 数（w[edge_expert]，必须为非负整数）。
        fixed_load: [G] int，逐 rank 固定负载（round(f_mat @ w)）。
        origins: [E] int，逐边原件 rank。
        copies: [E] int，逐边副本 rank。
        rounds: build_relief_rounds 的轮次表（边下标须与 origins/copies 同序）。
        n_passes: 全边游走遍数（≥1；11-30 回放 I=3 起饱和）。

    Returns:
        (ratio_to_orig [E] float32, avail 标量 bool 张量)
    """
    avail = torch.ones((), dtype=torch.bool, device=tok.device)
    tok = tok.to(torch.int64)
    if tok.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=tok.device), avail
    loads = fixed_load.to(torch.int64).clone()
    mass = tok.clone()
    loads.index_add_(0, origins.to(torch.int64), tok)

    zero = torch.zeros((), dtype=torch.int64, device=tok.device)
    one = torch.ones((), dtype=torch.int64, device=tok.device)
    minus_one = -one
    for _ in range(int(n_passes)):
        for round_edges in rounds:
            if round_edges.numel() == 0:
                continue
            origin_r = origins[round_edges]
            copy_r = copies[round_edges]
            gap = loads[origin_r] - loads[copy_r]
            # 往重侧搬：原件重 → 从在家量出；副本重 → 从已发量往回搬
            limit = torch.where(gap > 0, mass[round_edges], tok[round_edges] - mass[round_edges])
            delta = (gap.abs() >> 1).clamp(max=limit)
            move = torch.where(
                delta > RELIEF_EPS,
                torch.where(gap > 0, one, minus_one) * delta,
                zero,
            )
            # 轮内边不共享 rank（build_relief_rounds 契约）：直接索引赋值
            # 无写冲突，且与逐边串行位级等价
            loads[origin_r] -= move
            loads[copy_r] += move
            mass[round_edges] -= move

    tok_f = tok.to(torch.float32)
    ratio = torch.where(
        tok > 0, mass.to(torch.float32) / tok_f.clamp(min=1.0),
        torch.full_like(tok_f, FALLBACK_RATIO),
    )
    return ratio, avail
