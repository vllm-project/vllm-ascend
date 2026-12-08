# SPDX-License-Identifier: Apache-2.0
"""LPLB 静态表预解（worker 子进程侧）离线验证——不占卡，纯 CPU。

覆盖（#2 优化的四条正确性契约，2026-11-16）：
1. 等价性：注入 presolved 的 update_layer_tables 产物与主进程全量路径
   逐张量 bit 一致。
2. 跨进程确定性：8 个独立进程（模拟 8 rank worker，单线程）同输入预解，
   产物 bit 一致——各 rank 独立预解不一致会导致分流表跨 rank
   分歧，属数据正确性问题而非性能问题。
3. IPC round-trip：预解成品过 pickle（multiprocessing.Queue）后不变。
4. 兜底：畸形输入返回 None 不抛（worker 崩溃会挂死引擎）；
   planner 收 None/尺寸错位的 presolved 时回退全量路径不崩。
"""

from __future__ import annotations

import multiprocessing as mp

import pytest
import torch

from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner
from vllm_ascend.distributed.eplb.lplb.presolve import presolve_layer, scatter_slot_heat
from vllm_ascend.distributed.eplb.lplb.tables import LayerTables

R, N_LOGICAL, SLOTS = 8, 64, 9
DIKIN_ITERS = 5


def _default_global_map() -> torch.Tensor:
    """vllm 默认冗余放置的 [R, n_logical] 槽位视图（反向环，含 8 冗余）。

    与 scripts/test_flowaware_offline.py 的 default_placement 同构：
    rank r 持有 [(8r+7)%64]（冗余槽）+ [(8(r+1)+i)%64 for i in range(8)]。
    """
    dep = []
    for r in range(R):
        dep.append([(8 * r + 7) % N_LOGICAL] + [(8 * (r + 1) + i) % N_LOGICAL for i in range(8)])
    gmap = torch.full((R, N_LOGICAL), -1, dtype=torch.int64)
    for r, experts in enumerate(dep):
        for slot, e in enumerate(experts):
            gmap[r, e] = slot
    return gmap


def _log2phy_from(gmap: torch.Tensor, slots_per_rank: int = SLOTS) -> torch.Tensor:
    """rank 主序首个实例 = 静态绑定（与 worker 一致口径）。"""
    l2p = torch.zeros(N_LOGICAL, dtype=torch.int32)
    for e in range(N_LOGICAL):
        for r in range(R):
            s = int(gmap[r, e].item())
            if s != -1:
                l2p[e] = r * slots_per_rank + s
                break
    return l2p


def _heat(seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(N_LOGICAL, generator=g) * 100 + 1.0).to(torch.float32)


def _fake_config(**kw) -> torch._C._NamespaceLike:  # type: ignore[name-defined]
    from types import SimpleNamespace

    base = dict(
        lplb_min_tokens=256,
        lplb_dikin_iters=DIKIN_ITERS,
        lplb_debug=False,
        lplb_use_npu_solve=False,  # 离线：torch 路径
        lplb_refine_from=5,
        lplb_skew_threshold=0.0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _assert_tables_equal(a: LayerTables, b: LayerTables) -> None:
    ka, kb = set(vars(a)), set(vars(b))
    assert ka == kb
    for k in ka:
        va, vb = vars(a)[k], vars(b)[k]
        if torch.is_tensor(va):
            assert torch.equal(va, vb), f"tensor {k} 不一致"


def test_presolve_equivalence_with_full_path():
    """注入路径 == 主进程全量路径（逐张量 bit 一致，含 ratio_static）。"""
    torch.set_num_threads(1)  # 与 worker 子进程同线程模型，归约顺序一致
    gmap, l2p, heat = _default_global_map(), _log2phy_from(_default_global_map()), _heat()

    p_new = LplbPlanner(_fake_config())
    p_new.update_layer_tables(0, gmap.clone(), l2p.clone(), heat.clone(), presolved=None)

    pre = presolve_layer(gmap.clone(), l2p.clone(), heat.clone(), DIKIN_ITERS)
    assert pre is not None, "预解不应失败"
    p_old = LplbPlanner(_fake_config())
    p_old.update_layer_tables(0, gmap.clone(), l2p.clone(), heat.clone(), presolved=pre)

    assert 0 in p_new.tables and 0 in p_old.tables
    _assert_tables_equal(p_new.tables[0], p_old.tables[0])


def _worker_presolve(gmap, l2p, heat, q, iters):
    torch.set_num_threads(1)
    r = presolve_layer(gmap, l2p, heat, iters)
    if r is None:
        q.put(None)
    else:
        # bytes 内联 pickle（不走 resource_sharer）：父端 join 后收取时
        # 无需回连子进程 listener（tensor 载荷会，子进程已退出则拒连）
        q.put(
            (
                r["tables"].edge_expert.numpy().tobytes(),
                r["tables"].phy_copy.numpy().tobytes(),
            )
        )


def test_presolve_determinism_across_processes():
    """8 进程独立预解 bit 一致（rank 间分流表一致性的前提）。

    spawn 起干净子进程：主进程已初始化 torch/OMP 状态，fork 后子进程
    不稳定（ConnectionReset 实录）；生产链路本身即 spawn（EPLB worker）。
    """
    gmap, l2p, heat = _default_global_map(), _log2phy_from(_default_global_map()), _heat()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_presolve, args=(gmap, l2p, heat, q, DIKIN_ITERS)) for _ in range(8)]
    for p in procs:
        p.start()
    # join 全部后再收队列：并发 q.get 在子进程 feeder 写入途中偶发
    # ConnectionReset（aarch64 实录）；先 join 也让 worker 死亡以退出码
    # 报告而非连接异常
    for p in procs:
        p.join(timeout=180)
        assert p.exitcode == 0, f"worker died: exitcode={p.exitcode}"
    results = [q.get(timeout=30) for _ in procs]
    assert all(r is not None for r in results)
    for r in results[1:]:
        assert r == results[0], "跨进程预解结果不一致"


def test_presolve_ipc_roundtrip():
    """成品过 multiprocessing.Queue（pickle）后张量不变。"""
    gmap, l2p, heat = _default_global_map(), _log2phy_from(_default_global_map()), _heat()
    pre = presolve_layer(gmap, l2p, heat, DIKIN_ITERS)
    assert pre is not None
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    q.put(pre)
    back = q.get(timeout=180)
    _assert_tables_equal(pre["tables"], back["tables"])
    assert pre["n_dropped"] == back["n_dropped"] and pre["n_total"] == back["n_total"]


def test_presolve_fallback_on_garbage():
    """畸形输入 → None，绝不抛（worker 挂死引擎红线）。"""
    gmap, l2p = _default_global_map(), _log2phy_from(_default_global_map())
    assert presolve_layer(gmap, l2p, torch.zeros(3), DIKIN_ITERS) is None  # 热度尺寸错
    assert presolve_layer(gmap, l2p, None, DIKIN_ITERS) is None  # heat=None
    assert presolve_layer(gmap[:, :17], l2p, _heat(), DIKIN_ITERS) is None  # map/log2phy 错位


def test_scatter_slot_heat_layout_contract():
    """worker 布局契约：cmap 专家主序 [G,E] 值=槽位；vals [G,S_route]。

    2026-11-16 窗口 v5 纠错回归：旧散射把槽位号当专家 id，产出长度 9 的
    热度（cmap.max()+1），预解在 LP 构建才炸 out-of-bounds。
    """
    import numpy as np

    gmap = _default_global_map()
    G, E = 8, 64
    S_ROUTE = 8  # 路由槽 8（冗余槽无计数器）
    vals = np.arange(G * S_ROUTE, dtype=np.float64).reshape(G, S_ROUTE)  # rank g 槽 s 热度 = g*8+s
    heat = scatter_slot_heat(gmap, vals)
    assert heat is not None and len(heat) == E, "热度长度必须等于逻辑专家数 64"
    # 手工对照：专家 e 的热度 = Σ_g vals[g, cmap[g,e]]（cmap[g,e]∈[0,S_ROUTE) 时）
    expect = np.zeros(E)
    for g in range(G):
        for e in range(E):
            s = int(gmap[g, e].item())
            if 0 <= s < S_ROUTE:
                expect[e] += vals[g, s]
    assert np.allclose(heat, expect)
    # 畸形输入兜底
    assert scatter_slot_heat(gmap, np.zeros((3, 8))) is None  # rank 数不匹配


def test_planner_guard_rejects_mismatched_presolve():
    """尺寸错位的 presolved 被守卫拒绝，回退全量路径。"""
    gmap, l2p, heat = _default_global_map(), _log2phy_from(_default_global_map()), _heat()
    pre = presolve_layer(gmap, l2p, heat, DIKIN_ITERS)
    assert pre is not None
    planner = LplbPlanner(_fake_config())
    planner.update_layer_tables(
        0,
        gmap.clone(),
        l2p.clone(),
        heat.clone(),
        presolved={"tables": pre["tables"], "n_dropped": 0, "n_total": 0},
    )
    assert 0 in planner.tables and planner.tables[0].n_edges > 0
    # 错位：行数不符 → 守卫拒绝 → 回退全量重建，结果仍应与直接构建一致
    planner2 = LplbPlanner(_fake_config())
    bad_map = gmap.clone()[:4]  # 4 rank：守卫拒绝预解成品，回退全量重建
    planner2.update_layer_tables(
        0,
        bad_map,
        l2p.clone(),
        heat.clone(),
        presolved={"tables": pre["tables"], "n_dropped": 0, "n_total": 0},
    )
    assert 0 in planner2.tables


def test_worker_layout_end_to_end():
    """端到端：worker 真实布局（槽→专家放置 × 槽热度）→ scatter → presolve。

    复现窗口 v5 场景：修复前旧散射产出长度 9 热度，presolve 在 LP 构建
    阶段炸 out-of-bounds（size 9 / index 10-49）；修复后整链产出合法
    ratio_static。放置用默认反向环（等价 local2global 输出的专家主序视图）。
    """

    gmap = _default_global_map()
    # 模拟 moe_load：rank g 路由槽 s 热度（正数，热点在 rank0 前几槽）
    g = torch.Generator().manual_seed(11)
    vals = (torch.rand(8, 8, generator=g) * 1000 + 1).numpy()
    heat_l = scatter_slot_heat(gmap, vals)
    assert heat_l is not None and len(heat_l) == 64
    pre = presolve_layer(gmap, _log2phy_from(gmap), torch.tensor(heat_l, dtype=torch.float32), DIKIN_ITERS)
    assert pre is not None, "修复后端到端预解必须成功"
    t = pre["tables"]
    assert t.replica_start[-1] == t.replica_phy.numel()  # CSR 覆盖一致


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_presolve_equivalence_multiple_heats(seed):
    """多组热度下等价性稳定（非单一输入巧合）。"""
    torch.set_num_threads(1)
    gmap = _default_global_map()
    l2p = _log2phy_from(gmap)
    heat = _heat(seed)
    p_full = LplbPlanner(_fake_config())
    p_full.update_layer_tables(0, gmap.clone(), l2p.clone(), heat.clone(), presolved=None)
    pre = presolve_layer(gmap.clone(), l2p.clone(), heat.clone(), DIKIN_ITERS)
    p_inj = LplbPlanner(_fake_config())
    p_inj.update_layer_tables(0, gmap.clone(), l2p.clone(), heat.clone(), presolved=pre)
    _assert_tables_equal(p_full.tables[0], p_inj.tables[0])
