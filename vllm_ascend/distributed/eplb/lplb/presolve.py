# SPDX-License-Identifier: Apache-2.0
"""LPLB 静态表预解（worker 子进程侧）。

背景（2026-11-16 profiler 定位）：update_layer_tables 在主进程做
reduce_to_mappable + build_layer_tables + _solve_lp（CPU ~10ms/层）+
heat D2H + to_device，每层 ~20ms host 停顿 × 26 层 ≈ 0.5s/周期，
设备空隙 8 倍于 OFF 基线（trace 与 tables rebuilt 日志 100% 对齐）。

本模块把 CPU 部分（reduce/build/LP 预解）挪到 EPLB worker 子进程
（pack_update_info 处 heat/log2phy/global_map 本就已备齐），
成品 LayerTables（CPU 张量，含 ratio_static）随既有 IPC 链路回传，
主进程只做 build_npu_view/build_map_view + to_device。

契约：
- presolve_layer 全兜底：任何异常返回 None，主进程回退原有全量路径
  （worker 崩溃会挂死引擎，辅助计算绝不允许抛出——18:15 实录）。
- 输入与主进程路径同源（global_expert_map=new_expert_map、log2phy=
  generate_log2phy_map 产物、heat=pack 的逐逻辑专家热度），
  torch 单线程（worker 子进程 torch.set_num_threads(1)）确定性归约，
  各 rank 独立预解结果 bit 一致（tests/ut/eplb/test_lplb_presolve.py 覆盖）。
"""

from __future__ import annotations

import logging
import os

import torch

from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner
from vllm_ascend.distributed.eplb.lplb.tables import (
    build_layer_tables,
    reduce_to_mappable,
    slots_per_rank_of,
)

logger = logging.getLogger(__name__)


def scatter_slot_heat(cmap: "torch.Tensor", vals) -> "list[float] | None":
    """worker 侧逐层热度散射：路由槽热度 → 逐逻辑专家热度。

    布局契约（2026-11-16 窗口 v5 实测纠错，曾致预解全量失败）：
    - cmap = new_expert_map [G, n_logical]，**值 = 局部槽位号**（0..S-1，
      未放置 -1），是"专家主序"视图（local2global 产物）；
    - vals = load[layer_id] [G, S_route]，rank g 路由槽 s 的热度计数
      （路由槽数可小于放置槽数：冗余槽无计数器，贡献 0）。

    口径：专家热度 = 全部实例槽位热度加总（与离线 load_npz /
    SwiftBalancer get_original_workload 同口径）。异常返回 None。
    """
    try:
        import numpy as np

        c = np.asarray(cmap)
        v = np.asarray(vals)
        if v.ndim != 2 or v.shape[0] != c.shape[0]:
            return None
        g_len, e_len, s_route = c.shape[0], c.shape[1], v.shape[1]
        heat = np.zeros(e_len, dtype=v.dtype)
        for g in range(g_len):
            row = c[g]
            for e in range(e_len):
                s = int(row[e])
                if 0 <= s < s_route:
                    heat[e] += v[g, s]
        return heat.tolist()
    except Exception as e:  # noqa: BLE001 —— 辅助计算全兜底
        logger.warning("[lplb/presolve] 槽位热度散射失败: %s", e)
        return None


def presolve_layer(
    global_expert_map: torch.Tensor,
    log2phy: torch.Tensor,
    heat: torch.Tensor,
    dikin_iters: int,
) -> dict | None:
    """放置刷新时的单层 CPU 预解（worker 子进程调用，异常返回 None）。

    Args:
        global_expert_map: [ep_size, n_logical] int，值=逻辑专家在该 rank 的
            局部槽位号，未放置为 -1（与 build_layer_tables 契约一致）。
        log2phy: [n_logical] int32，本 rank 静态绑定（generate_log2phy_map 产物）。
        heat: [n_logical] float，逐逻辑专家周期热度（全 rank 一致）。
        dikin_iters: Dikin 迭代数（planner 同源配置）。

    Returns:
        {"tables": LayerTables(CPU, ratio_static 已填或 None),
         "n_dropped": int, "n_total": int}；失败返回 None。
    """
    try:
        global_expert_map = global_expert_map.to(torch.int64).cpu()
        log2phy = log2phy.to(torch.int32).cpu()
        heat_t = heat.detach().to(torch.float32).cpu()
        # 布局契约守卫：热度长度必须等于逻辑专家数（2026-11-16 曾因上游
        # 散射布局错误收到长度 9 的热度，在 LP 构建阶段才炸出 out-of-bounds）
        if heat_t.numel() != global_expert_map.shape[1]:
            logger.warning(
                "[lplb/presolve] 热度长度 %d != 逻辑专家数 %d，回退主进程全量路径",
                heat_t.numel(), global_expert_map.shape[1],
            )
            return None

        # D2（12-01 多副本）：relief 臂不做可定向性抽取（丢边=灭分流候选），
        # 与主进程 update_layer_tables 同口径；solver/max_dup 读同款 env，
        # worker 子进程继承引擎 env，各 rank 一致
        from vllm_ascend import envs

        relief_arm = os.environ.get("LPLB_ROUTE_SOLVER", "gj") == "relief"
        relief_max_dup = max(2, min(8, int(envs.VLLM_ASCEND_LPLB_RELIEF_MAX_DUP)))
        if relief_arm:
            reduced_map, n_dropped, n_total = global_expert_map, 0, 0
        else:
            reduced_map, n_dropped, n_total = reduce_to_mappable(
                global_expert_map, log2phy, heat_t
            )
        # 每卡槽数必须取自丢边前的表：丢边会抹掉 rank 0 的格子，丢后再数偏小
        tables = build_layer_tables(
            reduced_map,
            log2phy,
            slots_per_rank_of(global_expert_map),
            relief_max_dup=relief_max_dup,
        )
        # This installation serves live ratios only. LayerTables defaults ratio_static to None.
        return {
            "tables": tables,
            "n_dropped": int(n_dropped),
            "n_total": int(n_total),
        }
    except Exception as e:  # noqa: BLE001 —— 辅助计算全兜底，崩 worker 挂死引擎
        logger.warning("[lplb/presolve] 层预解失败，主进程将回退全量路径: %s", e)
        return None
