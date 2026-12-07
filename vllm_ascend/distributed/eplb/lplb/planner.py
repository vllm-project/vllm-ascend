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
"""LPLB 高频路径：count → solve → map（P2 torch 原型）。

设计依据：LPLB-P1-design.md §4。三步全部用 torch 现成算子在 device 上完成，
不引入自定义算子；整条路径（含 avail 判定）无 host 同步——所有分支通过
torch.where 在 device 上选择，avail 失败计数存 device 张量，读取时才同步。
语义即对拍 golden reference（§4.6）：

- solve：全局单 LP（不按组拆），Dikin 仿射缩放迭代 ×lplb_dikin_iters，
  可用性判定失败时全部边兜底 0.5 对半分
- map：全局线性同余 key (i*499+41) & 0x7FFFFFFF 段内排序 + 精确整数分流
  round(ratio_e × n_e)；key 值两两不同（499 与 2^31 互质），
  排序结果与实现无关，AllGather 模式下各 rank 逐位一致
- 打散不用原 kernel 的 % N_e 形式，天然规避 gcd(499, N_e)≠1 的非置换缺陷
"""

import json
import os
import threading
import time

import torch
import torch.distributed as dist
from vllm.logger import logger

from vllm_ascend import envs
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.distributed.eplb.lplb.npu_solve import (
    _KERNEL_GEOMETRY,
    NpuMapView,
    NpuSolveView,
    build_map_view,
    build_npu_view,
    kernel_available,
)
from vllm_ascend.distributed.eplb.lplb.relief import build_relief_rounds, relief_solve
from vllm_ascend.distributed.eplb.lplb.tables import (
    FALLBACK_RATIO,
    LayerTables,
    build_layer_tables,
    reduce_to_mappable,
    slots_per_rank_of,
)

# Dikin 迭代常数（§4.2，更新形式与 minilp.cu 对齐：d = x∘g 乘性更新）
_STEP_FACTOR = 0.999  # 步长系数：α = 0.999 / d_max
_AVAIL_D_MAX = 0.1  # 收敛判定：d_max 阈值（有符号 max，与 kernel 一致）
_AVAIL_BIG_M = 1e-4  # 可行性判定：人工变量 x_M 上界
_AVAIL_RESIDUAL = 0.05  # 可行性判定：|Ax-b|_max 阈值
# map 打散常数（§4.3，对齐原 kernel 的线性同余形式）
_SCATTER_MUL = 499
# 表重建 host 开销打点：每 MoE 层数（DeepSeek-V2-Lite 26 层）聚合输出一条
_REBUILD_LOG_EVERY = 26
_SCATTER_ADD = 41
_KEY_MASK = 0x7FFFFFFF

# 运行状态汇总日志的节流间隔（秒）。非 debug 模式下这是门控拒绝/求解失败
# 等状态的唯一可见出口（§5-6 监控）
_STAT_LOG_INTERVAL_S = 60.0


class LplbPlanner:
    """LPLB 状态持有与高频分流。由 eplb_adaptor 持有，经模块级单例访问。"""

    def __init__(self, eplb_config) -> None:
        self.min_tokens: int = eplb_config.lplb_min_tokens
        self.dikin_iters: int = eplb_config.lplb_dikin_iters
        self.tables: dict[int, LayerTables] = {}
        self.device: torch.device | None = None
        # 监控指标（§5-6）：device 张量计数器，读取时才同步
        self.avail_fail_count: torch.Tensor | None = None  # int64 标量
        self.solve_count: torch.Tensor | None = None  # int64 标量
        # debug：逐次调用耗时/正确性日志（含 NPU 同步点，仅验证期使用）
        self.debug: bool = bool(getattr(eplb_config, "lplb_debug", False))
        self._time_sum = {"count": 0.0, "ar": 0.0, "solve": 0.0, "map": 0.0, "total": 0.0}
        self._time_n = 0
        # host 端到端（零同步、常开）：redirect 入口→出口墙钟累计，
        # 即"开启 LPLB 后每层新增的 host 耗时"，非 debug 形态也有数
        self._host_sum_ms = 0.0
        self._host_n = 0
        self._host_max_ms = 0.0
        self.gate_reject: dict[str, int] = {}  # 回退/拒绝原因 → 次数（内核异常、前置条件不满足等）
        # 表重建 host 开销打点（预解挪 worker 子进程 d19f299bb 的窗口验证读数）
        self._rebuild_host_n = 0
        self._rebuild_host_ms = 0.0
        self._rebuild_host_max = 0.0
        self._rebuild_hit = 0
        # 表重建代数（分流比快照按此对齐放置版本）+ 分流比落盘路径
        # （观测旁路：stats 线程 60s 采样，空串=关）
        self._rebuild_epoch = 0
        self._ratio_dump_path = os.environ.get("LPLB_ASCEND_RATIO_DUMP", "")
        # 运行期门控文件（验证专用，免重启 A/B）：LPLB_ASCEND_GATE_FILE=<path> 后，
        # 文件内容为 "0" 时全层回退 log2phy；1s 缓存，缺文件/读失败视为开（生产默认不设）
        self.gate_file: str = os.environ.get("LPLB_ASCEND_GATE_FILE", "")
        self._gate_cache: tuple[float, bool] = (0.0, True)
        # 运行期模式文件（验证专用，三臂 ABA 免重启）：LPLB_ASCEND_MODE_FILE=<path>
        # 内容 "static" = 静态表模式（跳过逐步 solve/AR，用重建时预解的
        # ratio_static），"live"/缺省 = 逐步求解
        self.mode_file: str = os.environ.get("LPLB_ASCEND_MODE_FILE", "")
        self._mode_cache: tuple[float, str] = (0.0, "live")
        # 2026-11-21：自适应触发（skew 门控/复核缓存/设备 flag）整体移除，
        # 回到原始语义——每层每步无条件 count→solve→map（历史链见
        # f60b547bb/04e51c86d/6c0e12d06，回退时一并摘除）。
        self.count_calls: int = 0  # count 实际执行次数（metrics 暴露）
        self._last_stat_log = 0.0  # 上次汇总日志的 monotonic 时刻
        # 2026-11-21：步级流水（count 写 buffer / 步边界 flush / 滞后 ratio，
        # b5f75cb63 家族）随门控回退一并移除——redirect 恒为每层同步
        # count→AR→solve→map（见 657038126 及本次提交）。
        # v4 持久 map 缓冲保留（1119 v3 trace 定位：Cast→[~14ms]→Fill 分配停等，
        # 慢相位下阻塞式分配抽干设备队列）——map 段 zeros/full 改预分配复用
        self._map_bufs: dict[int, dict] = {}
        # NPU 内核 solve 路径（npu_solve.py 逻辑置换适配器；默认关，验证后开）
        self.use_npu_solve: bool = bool(getattr(eplb_config, "lplb_use_npu_solve", False))
        # solve 内核精化起点（1=每步精化，5=仅末步精化省 ~40% solve 耗时）；
        # 仅当加载的 lplb_npu 扩展 schema 支持该参数时透传（旧 .so 四参兼容）
        self._refine_from: int = min(5, max(1, int(getattr(eplb_config, "lplb_refine_from", 1))))
        self._solve_extra: tuple = ()
        # solve 融合档（lplb_use_fused_solve）：单算子替代「wk 构建 + solve +
        # o_weight 填充/散射」共 7 个小算子，内核算术位级等价（tests/
        # test_solve_fused.py 上卡对拍把关）。仅非 debug 的内核 solve+map
        # 视图路径生效；扩展缺该算子自动关闭
        self.use_fused_solve: bool = bool(getattr(eplb_config, "lplb_use_fused_solve", False))
        # Relief 整数移半求解（relief.py，arXiv 2611.11402）：替代 LP 本体的
        # 逐边移半 Gauss–Seidel。直接作用于边缘表原语，无需内核拓扑视图
        # （任意二分度数可用）；开启时 solve 分发优先于 NPU LP 内核。
        self.use_relief_solve: bool = bool(getattr(eplb_config, "lplb_use_relief_solve", False))
        self.relief_passes: int = int(getattr(eplb_config, "lplb_relief_passes", 3))
        self.relief_rounds: dict[int, list[torch.Tensor]] = {}  # 层 → 着色轮次（放置刷新时重建）
        # fail-fast（sglang 借鉴，show1126f 教训：融合档 100% 运行期回退而门禁
        # 全绿）：true 时内核路径运行期异常直接抛出、不静默回退——验证窗专用；
        # 生产保持回退韧性（默认 False）
        self.fail_fast: bool = bool(getattr(eplb_config, "lplb_fail_fast", False))
        self._fallback_warned: set[str] = set()  # 已打首次告警的回退原因
        # EP8 原生统一路由（lplb-native 扩展）：env 选 gj/relief 求解器，
        # 统一 route 算子在 _redirect_impl 顶部拦截，先于下方 fused/relief
        # torch 回退路径；扩展缺 route 算子时 _has_unified_route=False 自动旁路
        self._native_route_tables = {}
        self._relief_plans = {}
        self._route_solver = os.environ.get("LPLB_ROUTE_SOLVER", "gj")
        if self._route_solver not in ("gj", "relief"):
            raise ValueError(f"Unknown native route solver: {self._route_solver}")
        self._relief_passes = int(os.environ.get("LPLB_RELIEF_PASSES", "1"))
        # 多副本上限（12-01 任意放置适配）：envs 集中定义，内核硬上限 8，
        # 生产默认 4；K>上限的组在构 plan 时降级静态绑定（D4/D6）
        self._relief_max_dup = max(2, min(8, int(envs.VLLM_ASCEND_LPLB_RELIEF_MAX_DUP)))
        if self._route_solver == "relief":
            if self._relief_passes < 1:
                raise ValueError("Relief requires positive pass count")
            from lplb_npu.relief_plan import load_relief
            load_relief()
        self._relief_calls = 0
        self.pruned_replica_groups = 0  # K>max_dup 被子集选择的组数（12-06，替代降级静态）
        # 负载感知剪枝信号（12-06，sim_ksubset 定量：轮转 53.1 vs 负载贪心
        # 34.8 vs static 34.5 ms/步——轮转不够，选择必须感知负载）：每层最近
        # 一次 redirect 的全局 hist（设备张量引用，零拷贝；重建时才 tolist，
        # 分钟级事件，同步成本可忽略）。首建（无信号）回退轮转。
        self._last_hist: dict[int, torch.Tensor] = {}
        self.pruned_load_aware = 0  # 用负载信号选出的组数（余量=轮转兜底）
        self._native_route_calls = 0
        self._generic_route_calls = 0
        self._generic_plans = {}
        self._fused_tabs: dict[int, tuple] = {}  # layer_id -> (view, wk_src32, wk_idx32, ow_slot32)
        self.npu_views: dict[int, "NpuSolveView"] = {}
        self._wk_buffer: torch.Tensor | None = None  # [max N_LOGICAL] int32，solve 输入复用缓冲（按内核几何取前缀）
        self._ar_buffer: torch.Tensor | None = None  # [n_logical] int32，all_reduce 复用缓冲（省每层 clone 分配；hist 本地值 map/log 仍要用）
        self._npu_avail: torch.Tensor | None = None  # int32 标量，内核原地累计可用组数
        self._npu_solve_calls = 0  # host 侧调用计数（配合 _npu_avail 求失败率）
        self._last_debug: dict = {}  # 逐次调试信息（torch 路径在 _solve 写，内核路径在 _solve_npu 写）
        if self.use_npu_solve and not kernel_available():
            if self.fail_fast:
                raise RuntimeError(
                    "[lplb] fail_fast=true 而 lplb_npu 扩展不可用：拒绝静默回退 torch solve"
                )
            logger.warning("[lplb] lplb_use_npu_solve=true 但 lplb_npu 扩展不可用，回退 torch solve")
            self.use_npu_solve = False
        if self.use_npu_solve:
            try:
                n_args = len(torch.ops.lplb_npu.solve.default._schema.arguments)
            except Exception:  # noqa: BLE001 —— 老扩展无该属性按四参处理
                n_args = 4
            if n_args >= 5:
                self._solve_extra = (self._refine_from,)
            elif self._refine_from != 1:
                logger.warning(
                    "[lplb] lplb_refine_from=%d 需要新版 lplb_npu 扩展（五参 schema），"
                    "当前扩展不支持，按 1（每步精化）运行", self._refine_from,
                )
            if self.use_fused_solve:
                try:
                    has_fused = hasattr(torch.ops.lplb_npu, "solve_fused")
                except Exception:  # noqa: BLE001 —— 扩展未加载
                    has_fused = False
                if not has_fused:
                    if self.fail_fast:
                        raise RuntimeError(
                            "[lplb] fail_fast=true 而加载的 lplb_npu 扩展无 solve_fused 算子："
                            "拒绝静默按 False 运行"
                        )
                    logger.warning(
                        "[lplb] lplb_use_fused_solve=true 但加载的 lplb_npu 扩展无 "
                        "solve_fused 算子，按 False 运行"
                    )
                    self.use_fused_solve = False
        # count/map 内核档（§P4）：虚拟部署视图（NpuMapView），依赖 solve 视图的
        # 定向+染色簿记；solve 视图不存在时自动整层回退 torch count/map
        self.use_npu_count_map: bool = bool(
            getattr(eplb_config, "lplb_use_npu_count_map", False)
        ) and self.use_npu_solve
        if getattr(eplb_config, "lplb_use_npu_count_map", False) and not self.use_npu_solve:
            logger.warning(
                "[lplb] lplb_use_npu_count_map 依赖 lplb_use_npu_solve，已禁用 count/map 内核档"
            )
        self._has_unified_route = (
            self.use_npu_count_map and self.use_fused_solve
            and hasattr(torch.ops.lplb_npu, "route")
        )
        self._segmented_width = None
        if self._has_unified_route:
            # The legacy count/map operators in the same DSO have one build-time width.
            meta_ids = torch.empty(0, dtype=torch.int64, device="meta")
            legacy_hist, _ = torch.ops.lplb_npu.count_idx(meta_ids, 1, 256)
            self._segmented_width = legacy_hist.numel()
        self.npu_map_views: dict[int, "NpuMapView"] = {}
        self._n_sms: int = 24  # count/map 内核段切分（A3 单 die 24 AI core）
        # 周期汇总日志改由后台线程触发（2026-11-10 trace 归因：原来挂在
        # lplb_redirect 高频路径上，压测首请求时刻 8 个 worker 的节流同时到期，
        # .item() 同步 + 日志写在 profiler with_stack 下每 rank 停 ~1.6s，
        # 再被热度 allGather 放大成全员集合等待）。后台线程独立睡眠/触发，
        # forward 关键路径不再承担任何 stats 开销。
        self._stats_thread = threading.Thread(
            target=self._stats_logger_loop, name="lplb-stats-logger", daemon=True
        )
        self._stats_thread.start()

    @property
    def out_of_scope_experts(self) -> int:
        return sum(t.n_out_of_scope for t in self.tables.values())

    @property
    def out_of_scope_relief_experts(self) -> int:
        """relief 臂出域口径（D4）：K>max_dup 的专家数（gj 口径仍看上面那个）。"""
        return sum(t.n_out_of_scope_relief for t in self.tables.values())

    @property
    def replica_groups(self) -> int:
        return sum(t.n_replica_groups for t in self.tables.values())

    @property
    def max_replica_k(self) -> int:
        return max((t.max_k for t in self.tables.values()), default=0)

    def maybe_log_stats(self) -> None:
        """周期性汇总运行状态（节流 _STAT_LOG_INTERVAL_S）。

        仅保留给低频外部调用；高频路径（lplb_redirect）不调用——周期触发
        在后台线程 _stats_logger_loop 中，避免 .item() 同步与日志写落在
        forward 关键路径上（2026-11-10 trace 归因：单点可停 ~1.6s/rank）。
        """
        now = time.monotonic()
        if now - self._last_stat_log < _STAT_LOG_INTERVAL_S:
            return
        self._last_stat_log = now
        self._log_stats_once()

    def _stats_logger_loop(self) -> None:
        """后台慢循环：1s 刷门控文件缓存 + 到点写汇总日志。

        门控文件的磁盘读全部收在本线程（每秒一次）——2026-11-10 trace 归因：
        门控文件在 NFS 上时，高负载下单次 open 可阻塞秒级，绝不允许落在
        forward 高频路径上。stats 的设备同步/日志写同理只阻塞本线程；
        门控关闭时跳过设备读数（无 LPLB 活动，计数器无意义）。
        """
        next_stat = time.monotonic() + _STAT_LOG_INTERVAL_S
        while True:
            time.sleep(1.0)
            try:
                self._poll_gate_file()
                self._poll_mode_file()
                now = time.monotonic()
                if now < next_stat:
                    continue
                next_stat = now + _STAT_LOG_INTERVAL_S
                self._last_stat_log = now
                if not self._gate_open():
                    continue
                self._log_stats_once()
            except Exception:
                # stats/门控轮询是观测旁路，任何异常都不能影响服务
                logger.warning("[lplb] stats logger iteration failed", exc_info=True)

    def _poll_gate_file(self) -> None:
        """读门控文件并刷新内存缓存（仅后台线程调用）。"""
        if not self.gate_file:
            return
        try:
            with open(self.gate_file) as f:
                state = f.read().strip() != "0"
        except Exception:
            state = True  # 缺文件/读失败视为开（与初始化默认一致）
        self._gate_cache = (time.monotonic(), state)

    def _poll_mode_file(self) -> None:
        """读模式文件并刷新内存缓存（仅后台线程调用；与门控文件同容错语义）。"""
        if not self.mode_file:
            return
        try:
            with open(self.mode_file) as f:
                mode = f.read().strip()
        except Exception:
            mode = "live"  # 缺文件/读失败按逐步求解
        self._mode_cache = (time.monotonic(), mode if mode in ("live", "static") else "live")

    def _static_active(self) -> bool:
        """静态表模式是否生效（读内存缓存，高频路径零文件 IO）。"""
        return False  # This dedicated installation cannot activate static routing.

    def _log_stats_once(self) -> None:
        """读计数器并写一行汇总日志。覆盖：门控拒绝原因分布（LPLB 为何不触发）、
        求解次数、avail 失败率、出域专家总数。device 计数器仅此处 .item() 同步。"""
        if self.solve_count is None:
            return
        solve = int(self.solve_count.item())
        avail_fail = int(self.avail_fail_count.item())
        kernel_info = ""
        if self._npu_avail is not None:
            kernel_fail = self._npu_solve_calls - int(self._npu_avail.item())
            kernel_info = (
                f" kernel_solve={self._npu_solve_calls} kernel_avail_fail={kernel_fail}"
            )
        logger.info(
            "[lplb] stats: solve=%d avail_fail=%d(%.3f%%) out_of_scope=%d gate_reject=%s%s%s "
            "host_avg=%.3fms host_max=%.3fms host_calls=%d",
            solve,
            avail_fail,
            avail_fail / solve * 100 if solve else 0.0,
            self.out_of_scope_experts,
            self.gate_reject,
            kernel_info,
            (f" relief_groups={self.replica_groups} max_k={self.max_replica_k}"
             f" out_of_scope_relief={self.out_of_scope_relief_experts}"
             f" pruned_groups={self.pruned_replica_groups}"
             f" pruned_load_aware={self.pruned_load_aware}")
            if self._route_solver == "relief" else "",
            self._host_sum_ms / max(self._host_n, 1),
            self._host_max_ms,
            self._host_n,
        )
        # debug 同步口径四段（lplb_debug=true 才有数；含设备等待，与生产
        # 零同步 host 口径分开读，勿混用）
        if self._time_n:
            ts = self._time_sum
            logger.info(
                "[lplb] dbg-segments: calls=%d count=%.3fms ar=%.3fms solve=%.3fms "
                "map=%.3fms total=%.3fms (avg, 同步口径)",
                self._time_n,
                ts["count"] / self._time_n,
                ts["ar"] / self._time_n,
                ts["solve"] / self._time_n,
                ts["map"] / self._time_n,
                ts["total"] / self._time_n,
            )
        self._dump_ratio_once()

    def _dump_ratio_once(self) -> None:
        """分流比快照落盘（观测旁路，仅 stats 线程调用，60s 一次）。

        每层记录边子集的原件分流比 ratio_to_orig（冗余侧 = 1 - ratio_to_orig）。
        读的是 map 持久缓冲的最近一步值（live 模式逐步求解 → 采样为瞬时快照；
        static 模式为预解常量）。D2H 与文件写在后台线程，不碰 forward 路径。
        """
        path = self._ratio_dump_path
        if not path:
            return
        snap = {
            "ts": time.time(),
            "rebuild_epoch": self._rebuild_epoch,
            "count_calls": self.count_calls,
            "layers": {},
        }
        for layer_id in sorted(self._map_bufs):
            t = self.tables.get(layer_id)
            if t is None:
                continue
            edges = t.edge_expert.cpu().tolist()
            ratio = self._map_bufs[layer_id]["ratio"].detach().float().cpu().tolist()
            snap["layers"][str(layer_id)] = {
                "n_edges": int(t.n_edges),
                "edge_expert": edges,
                "ratio_to_orig": [ratio[e] for e in edges],
            }
        try:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(snap, ensure_ascii=False) + "\n")
        except Exception:
            logger.warning("[lplb] ratio dump 写入失败（不影响服务）", exc_info=True)

    def metrics(self) -> dict[str, float]:
        """读取监控指标（含 host 同步，仅供打点/日志低频调用）。"""
        n = max(self._time_n, 1)
        return {
            "solve_count": int(self.solve_count.item()) if self.solve_count is not None else 0,
            "avail_fail_count": int(self.avail_fail_count.item()) if self.avail_fail_count is not None else 0,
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

    # ---------------- 低频：表构建 ----------------

    def build_all_layers(self, moe_layers: list) -> None:
        """init 时从各层初始放置表构建全部边缘表并下发 device。"""
        first = moe_layers[0]
        self.device = first.log2phy.device
        self.solve_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.avail_fail_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self._ar_buffer = torch.zeros(
            first.log2phy.numel(), dtype=torch.int32, device=self.device
        )
        if self.use_npu_solve:
            self._wk_buffer = torch.zeros(
                max(g["n_logical"] for g in _KERNEL_GEOMETRY.values()),
                dtype=torch.int32, device=self.device,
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
                layer_id, global_map, layer.get_log2phy_map(),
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
        self, phys: list[int], ranks: list[int], layer_id: int, e: int,
        tok: int = 0, rank_base: list[float] | None = None,
    ) -> tuple[list[int], list[int]]:
        """K>max_dup 组的子集选择（12-06，替代降级静态绑定）。

        内核表格式硬顶 K≤4（[8,E]，routing+v5 band + solver 校验双重钉死），
        超上限组不再整组降级静态（139 反推：K9→单副本集中 = 残差 10×），
        改选 max_dup 个副本入表——其余副本本层零路由（合法：任意副本可
        服务任意该专家 token）。

        选择策略（sim_ksubset.py 12-06 定量：轮转 53.1 vs 负载贪心 34.8
        vs static 34.5 ms/步——负载感知是 parity 的必要条件）：
        - 负载贪心（有 rank_base 时）：按 rank 静态负载 + 已选组分摊
          从轻到重取 cap 个（与 k4_best oracle 同构）；
        - 轮转兜底（无信号，如首建）：(layer_id+e) 轮转起点等步长。
        均先按 rank 去重（每 rank 保留最小物理 id）。返回 (phys, ranks)。
        """
        pairs = sorted(zip(phys, ranks))
        by_rank: dict[int, int] = {}
        for phy, rk in pairs:
            by_rank.setdefault(rk, phy)
        uniq = sorted(by_rank)  # rank 升序 = 物理 id 升序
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
        self, tables, layer_id: int,
    ) -> tuple[list[list[int]], list[list[int]], int, int]:
        """由放置表 CSR 构造 build_relief_plan_multi 的 (rank_lists, phy_lists)。

        纯 host 侧管道（12-07 从 _prepare_native_route 抽出，W1 窗教训：
        该接线在 NPU 早退门后不可单测，_prune_replicas 返回 (phys, ranks)
        被按 (ranks, phys) 解包 → 物理 id 灌进 rank_lists → 首个 K>cap
        refresh 即 'replica rank outside the EP group'）。负载感知剪枝预解
        （12-06）：K>cap 组按 hist 流量降序贪心——先到的大组先占轻 rank
        （与 sim_ksubset k4_best 同构）；选完的组按 tok/cap 计入 rank 负载
        估计。K=1 专家静态宿主流量构成基线；2≤K≤cap 组运行期由 relief
        求解器均衡，不进选择估计（同 sim）。
        """
        hist = self._last_hist.get(layer_id)
        sel_over: dict[int, tuple[list[int], list[int]]] = {}
        if (
            hist is not None
            and len(hist) == tables.n_logical
            and tables.max_k > self._relief_max_dup
        ):
            try:
                h = hist.tolist()
            except Exception:  # 设备同步失败等：信号不可用，整体回退轮转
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
                        layer_id, e, tok=h[e], rank_base=rank_base,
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
        self._native_route_tables.pop(layer_id, None)
        self._relief_plans.pop(layer_id, None)
        if self.device is None or self.device.type != "npu" or tables is None:
            return
        if self._route_solver == "relief":
            # D2（12-01 多副本）：relief 臂与 dup=2 视图机器解耦——plan/table
            # 直接由放置表 CSR 构建（build_relief_plan_multi），不受 gj 的
            # r2o 单侧度 ≤2 约束；K>上限或未放置的组降级静态绑定（D6）。
            if (not self._has_unified_route
                    or not (0 < tables.n_logical <= 512 and tables.n_logical % 8 == 0)
                    or tables.ep_size not in (8, 16)
                    or tables.n_replica_groups == 0
                    or local_slots is None):
                return
            from lplb_npu.relief_plan import build_relief_plan_multi
            rank_lists, phy_lists, entries, moves = self._relief_group_lists(
                tables, layer_id
            )
            plan, tbl, n_weights = build_relief_plan_multi(
                rank_lists, phy_lists, tables.ep_size, self._relief_max_dup
            )
            self._relief_plans[layer_id] = (
                plan.contiguous().to(self.device), tbl.contiguous().to(self.device),
                tables.ep_size, n_weights, entries, moves,
            )
            return
        if (not self._has_unified_route
                or view is None or map_view is None
                or not (0 < tables.n_logical <= 512 and tables.n_logical % 8 == 0)
                or tables.ep_size not in (8, 16) or view.dup != 2
                or sorted(view.ratio_idx.tolist()) != list(range(tables.ep_size * view.dup))):
            return
        fake = map_view.log2fake
        rank, lane = fake // 32, fake % 32
        home = map_view.out_translate[rank * 34 + lane]
        split = lane < 2
        replica = home.clone()
        replica[split] = map_view.out_translate[map_view.o2r[rank[split], lane[split]].long() * 34 + 32 + lane[split]]
        slot = torch.where(split, rank * 2 + lane, -1)
        table = torch.stack((home, replica, slot)).int()
        v = (table, view.wk_src.int(), view.wk_idx.int(), view.wk_scale, view.r2o,
             view.phy2log, map_view.ow_idx[torch.argsort(view.ratio_idx)].int())
        from lplb_npu.matrix_plan import build_matrix_plan
        v = (*v, build_matrix_plan(view.r2o))
        self._native_route_tables[layer_id] = tuple(t.contiguous().to(self.device) for t in v)

    def update_layer_tables(
        self,
        layer_id: int,
        global_expert_map: torch.Tensor,
        log2phy: torch.Tensor | None = None,
        heat: torch.Tensor | None = None,
        presolved: dict | None = None,
        l2p_full: torch.Tensor | None = None,
        slots_per_rank: int | None = None,
    ) -> None:
        """放置刷新时重建单层边缘表（host 侧构建后下发，分钟级事件）。

        log2phy 缺省时从层模块取当前值（与下发链路同源，保证一致）。
        heat：EPLB 重放置时的逐逻辑专家热度（全 rank 一致），作为合法边
        子集抽取的权重——放置不可定向时按它贪心丢冷边（死副本语义），
        保证任意 EPLB 放置下内核视图可用，无需引导放置表。
        presolved：worker 子进程预解成品（presolve_layer 产物，含 CPU
        LayerTables 与丢边计数）。有效时跳过本进程的 reduce/build/静态
        预解（CPU LP ~10ms/层，2026-11-16 定位的主进程表重建停顿主因）；
        None/无效则回退原有全量路径。
        l2p_full / slots_per_rank：多副本真值与显式每卡槽数（12-06 修复，
        139 main 窗教训：[R,E] 表单值表达不了同 rank 双槽 → K 折叠 +
        槽数推断 16/17≠18 → 物理 id 全错 → balance 1.61）。relief 臂
        必须给出，缺失当场抛错（fail-fast，禁静默腐坏路由表）。
        """
        _t_rebuild_start = time.perf_counter()
        if self._route_solver == "relief":
            if l2p_full is None or slots_per_rank is None:
                raise RuntimeError(
                    "[lplb] relief solver requires l2p_full + slots_per_rank "
                    f"(layer={layer_id}): the [R,E] placement map cannot express "
                    "intra-rank duplicate slots (139 main-window corruption)"
                )
            local_slots = slots_per_rank
        else:
            # Only the complete placement yields the physical stride when inactive replicas are dropped.
            local_slots = None
        self._rebuild_epoch += 1
        tables: "LayerTables" | None = None
        if (
            self._route_solver == "relief"
            and isinstance(presolved, dict)
            and isinstance(presolved.get("tables"), LayerTables)
        ):
            # 12-06：relief 预解成品尚未接 l2p 真值链路，一律弃用回全量路径
            # （relief 全量路径无 CPU LP，重建代价本就低；正确性优先）
            presolved = None
        if (
            isinstance(presolved, dict)
            and isinstance(presolved.get("tables"), LayerTables)
        ):
            pt = presolved["tables"]
            # 结构一致性守卫：预解所用放置与本次下发不一致（IPC 错位等）
            # 则弃用，回退全量路径
            if (
                pt.ep_size == global_expert_map.shape[0]
                and pt.n_logical == global_expert_map.shape[1]
            ):
                tables = pt
                n_dropped = int(presolved.get("n_dropped", 0))
                n_total = int(presolved.get("n_total", 0))
                if n_dropped:
                    logger.info(
                        "[lplb] layer=%s 放置不可定向 → 边子集抽取：丢 %d/%d 条边"
                        "（死副本，流量走静态绑定；worker 预解）",
                        layer_id, n_dropped, n_total,
                    )
        if tables is None:
            # 每卡槽数必须取自丢边前的表：丢边会抹掉 rank 0 的格子，丢后再数偏小；
            # relief 臂用显式真值（local_slots），gj 臂保持推断口径
            stride = (
                local_slots if local_slots is not None
                else (slots_per_rank if slots_per_rank is not None
                      else slots_per_rank_of(global_expert_map))
            )
            # D2（12-01 多副本）：relief 臂不吃 gj 的可定向性抽取——丢边会灭掉
            # 分流候选（死副本语义），多副本 plan 直接由原始放置构建
            reduced_map, n_dropped, n_total = (
                reduce_to_mappable(global_expert_map, log2phy, heat)
                if log2phy is not None and self._route_solver != "relief"
                else (global_expert_map, 0, 0)
            )
            if n_dropped:
                logger.info(
                    "[lplb] layer=%s 放置不可定向 → 边子集抽取：丢 %d/%d 条边"
                    "（死副本，流量走静态绑定）",
                    layer_id, n_dropped, n_total,
                )
                global_expert_map = reduced_map
            tables = build_layer_tables(
                global_expert_map, log2phy, stride,
                relief_max_dup=self._relief_max_dup,
                l2p_full=l2p_full,
            )
            # This installation serves live ratios only. LayerTables defaults ratio_static to None.
        if tables.n_edges == 0 and not (
            self._route_solver == "relief" and tables.n_replica_groups > 0
        ):
            # 无入域边：该层退化为纯静态绑定（relief 臂有多副本组时除外——
            # 分流不经边表，K≥2 组仍可劈）
            self._generic_plans.pop(layer_id, None)
            self._native_route_tables.pop(layer_id, None)
            self._relief_plans.pop(layer_id, None)
            self.tables.pop(layer_id, None)
            self.npu_views.pop(layer_id, None)
            self.npu_map_views.pop(layer_id, None)
            self.relief_rounds.pop(layer_id, None)
            logger.info(
                "[lplb] layer=%s tables rebuilt: edges=0 out_of_scope=%d → 退化为静态绑定",
                layer_id, tables.n_out_of_scope,
            )
            return
        # 表重建 host 开销打点（每 MoE 层数一次聚合）：预解注入命中数与
        # 主进程停顿——2026-11-16 窗口验证预解挪 worker 子进程（d19f299bb）
        # 的主读数，注入路径预期 <1ms/层（全量路径 ~20ms/层）
        self._rebuild_host_n += 1
        _layer_ms = (time.perf_counter() - _t_rebuild_start) * 1000.0
        self._rebuild_host_ms += _layer_ms
        self._rebuild_host_max = max(self._rebuild_host_max, _layer_ms)
        self._rebuild_hit += 1 if presolved is not None and tables is presolved.get("tables") else 0
        if self._rebuild_host_n >= _REBUILD_LOG_EVERY:
            logger.info(
                "[lplb] rebuild host cost: %d layers, presolve_hit=%d, "
                "avg %.2fms/layer (max %.2fms)",
                self._rebuild_host_n, self._rebuild_hit,
                self._rebuild_host_ms / self._rebuild_host_n,
                self._rebuild_host_max,
            )
            self._rebuild_host_n = 0
            self._rebuild_hit = 0
            self._rebuild_host_ms = 0.0
            self._rebuild_host_max = 0.0
        if self._route_solver == "relief":
            # relief 臂不需要 dup=2 视图机器（count 走 route_prepare、求解与
            # 分流走 relief_multi 内核）；policy-2 混合排布下视图通常也不可映射
            view = None
            map_view = None
        else:
            view = build_npu_view(tables) if self.use_npu_solve else None
            map_view = (
                build_map_view(tables, view)
                if (self.use_npu_count_map and view is not None)
                else None
            )
        # Relief 轮次表：贪心边着色（host 一次，随放置刷新重建）；relief 未
        # 开启时清缓存。空轮次表（无边）在上面的 n_edges==0 分支已清。
        if self.use_relief_solve:
            rounds = build_relief_rounds(
                tables.w_rows[: tables.n_edges], tables.w_rows[tables.n_edges :]
            )
        else:
            rounds = None
            self.relief_rounds.pop(layer_id, None)
        self._prepare_native_route(layer_id, tables, view, map_view, local_slots)
        if self.device is not None:
            tables = tables.to_device(self.device)
            if view is not None:
                view = view.to_device(self.device)
            if map_view is not None:
                map_view = map_view.to_device(self.device)
            if rounds is not None:
                rounds = [r.to(self.device) for r in rounds]
        if rounds is not None:
            self.relief_rounds[layer_id] = rounds
        if (self._has_unified_route and view is None and map_view is None
                and self._route_solver != "relief"
                and self.device is not None and self.device.type == "npu"):
            # generic（LP 静态表）计划只服务 gj 臂；relief 臂被劫持到这里会
            # 抢在 relief_multi 分支之前——12-01 policy-2 接线修正
            from lplb_npu.generic_route import make_plan
            self._generic_plans[layer_id] = make_plan(tables)
        else:
            self._generic_plans.pop(layer_id, None)
        self.tables[layer_id] = tables
        self._map_bufs.pop(layer_id, None)  # v4：边数/形状随新表变，持久缓冲重建
        if view is not None:
            self.npu_views[layer_id] = view
        else:
            self.npu_views.pop(layer_id, None)
        if map_view is not None:
            self.npu_map_views[layer_id] = map_view
        else:
            self.npu_map_views.pop(layer_id, None)
        logger.info(
            "[lplb] layer=%s tables rebuilt: edges=%d out_of_scope=%d npu_solve=%s npu_map=%s%s",
            layer_id, tables.n_edges, tables.n_out_of_scope,
            "on" if view is not None else "off",
            "on" if map_view is not None else "off",
            (f" relief_groups={tables.n_replica_groups} max_k={tables.max_k}"
             f" out_of_scope_relief={tables.n_out_of_scope_relief} (max_dup={self._relief_max_dup})"
             f" hist_signal={'on' if layer_id in self._last_hist else 'off'}")
            if self._route_solver == "relief" else "",
        )

    def _gate_open(self) -> bool:
        """运行期门控：只读内存缓存，返回后台线程最近一次刷新的结果。

        forward 高频路径绝不做文件 IO（2026-11-10 trace 归因：NFS 上门控
        文件读取在高负载时可阻塞秒级，曾落在 moe_forward 关键路径上）。
        缓存由 _stats_logger_loop 每秒刷新，翻转延迟 ≤~1s（与原语义一致）。
        """
        if not self.gate_file:
            return True
        return self._gate_cache[1]

    # ---------------- 高频：redirect ----------------

    def redirect(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        need_all_reduce: bool,
        ep_group,
    ) -> torch.Tensor | None:
        """count → solve → map，返回物理 id；不可用时返回 None（回退 log2phy）。

        host 端到端计时（零同步、常开）：入口→出口墙钟 = "开启 LPLB 后
        本层新增的 host 耗时"。不含设备异步尾巴、不扰动执行时序，
        每次 2×perf_counter ≈ 0.2µs。输入为逻辑 id [T, K]（router 直出）。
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
        """内核路径运行期回退的统一出口：计数 + 首次 WARNING 带栈 + fail-fast。

        show1126f 教训：融合档 100% 运行期回退只有计数器、无日志，窗口自检
        没看计数器 → 门禁全绿。现在首次回退打 WARNING（带栈，此后仅计数），
        门禁/窗口脚本按 gate_reject 非零或该日志行判红；lplb_fail_fast=true
        （验证窗专用）时直接重抛当前异常，禁静默降级。只能在 except 块内调用。
        """
        self.gate_reject[reason] = self.gate_reject.get(reason, 0) + 1
        if reason not in self._fallback_warned:
            self._fallback_warned.add(reason)
            logger.warning(
                "[lplb] 内核路径回退 %s（首次，此后仅计数；fail_fast=true 会直接抛出）",
                reason,
                exc_info=True,
            )
        if self.fail_fast:
            raise  # 重抛当前异常：fail_fast 下不回退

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
        generic = self._generic_plans.get(layer_id)
        if (generic is not None and not self.debug and not self._static_active()
                and topk_ids.numel() > 0):
            if need_all_reduce:
                from lplb_npu.generic_route import direct_ids
                prefix = None
                if direct_ids(topk_ids,tables.n_logical):
                    local,prefix = torch.ops.lplb_npu.route_prepare(topk_ids,tables.n_logical)
                else:
                    local = torch.bincount(topk_ids.reshape(-1).long(), minlength=tables.n_logical).int()
                global_counts = local.clone()
                dist.all_reduce(global_counts, group=getattr(ep_group, "device_group", ep_group))
                out, ratio, avail = torch.ops.lplb_npu.route_finish.generic(
                    topk_ids, local, global_counts, generic, self.dikin_iters, prefix)
            else:
                out, ratio, avail = torch.ops.lplb_npu.route.generic(topk_ids, generic, self.dikin_iters)
            self.count_calls += 1
            self._generic_route_calls += 1
            self.solve_count += 1
            self.avail_fail_count += (~avail).long()
            if self._ratio_dump_path:
                self._ensure_map_bufs(layer_id, tables, topk_ids.device)["ratio"].copy_(ratio)
            return out
        relief_multi = (
            self._relief_plans.get(layer_id) if self._route_solver == "relief" else None
        )
        if (relief_multi is not None and self.use_fused_solve and not self.debug
                and not self._static_active() and topk_ids.dtype == torch.int32
                and topk_ids.is_contiguous() and 0 < topk_ids.numel() <= 2147483647 // 499
                and self._n_sms == 24):
            # relief_multi（12-01 任意放置）：count(route_prepare) → 求解+分流
            # 一次内核调用；K=1..4 混合层统一承载，静态列在 table 行内（K=1）
            plan, tbl8, ep_size, n_weights, entries, moves = relief_multi
            hist, prefix = torch.ops.lplb_npu.route_prepare(topk_ids, tables.n_logical)
            if need_all_reduce:
                dist.all_reduce(hist, group=getattr(ep_group, "device_group", ep_group))
                # 全局 hist → 负载感知剪枝信号（引用即缓存，零拷贝；设备张量
                # 仅在表重建时 tolist）。本地 hist（need_all_reduce=False）不
                # 缓存：不是全 rank 视角，作负载信号会偏。
                self._last_hist[layer_id] = hist
            out, _weights = torch.ops.lplb_npu.relief_finish_multi(
                topk_ids, prefix, hist, tbl8, plan, self._npu_avail,
                ep_size, n_weights, entries, moves, self._relief_passes,
            )
            self.count_calls += 1
            self._relief_calls += 1
            self._npu_solve_calls += 1
            self._native_route_calls += 1
            if self._ratio_dump_path:
                # per-replica 证据链（q[e,k] 表）尚未接（§2.6 第二段），先跳过
                pass
            return out
        route_tables = self._native_route_tables.get(layer_id)
        if (route_tables is not None and self.use_fused_solve and not self.debug
                and not self._static_active() and topk_ids.dtype == torch.int32
                and topk_ids.is_contiguous() and 0 < topk_ids.numel() <= 2147483647 // 499
                and self._n_sms == 24):
            args = (*route_tables[:-1], self._npu_avail, self._refine_from, route_tables[-1])
            if need_all_reduce:
                hist, prefix = torch.ops.lplb_npu.route_prepare(topk_ids, tables.n_logical)
                dist.all_reduce(hist, group=getattr(ep_group, "device_group", ep_group))
                out, ow = torch.ops.lplb_npu.route_finish(topk_ids, prefix, hist, *args)
            else:
                out, ow = torch.ops.lplb_npu.route(topk_ids, *args)
            self.count_calls += 1
            self._npu_solve_calls += 1
            self._native_route_calls += 1
            if self._ratio_dump_path:
                view = self.npu_views[layer_id]
                edges = ow[self.npu_map_views[layer_id].ow_idx]
                ratio = self._ensure_map_bufs(layer_id, tables, topk_ids.device)["ratio"]
                ratio[tables.edge_expert] = torch.where(view.flip, 1.0 - edges, edges)
            return out
        flat = topk_ids.reshape(-1).to(torch.int64)
        if flat.numel() == 0:
            return None

        # ① count（§4.1）：本路径 topk_ids 无 -1 padding，直接直方图。
        # MC2/AlltoAll 下 LP 需全局负载（all_reduce），map 用本地计数（与原版语义一致）；
        # AllGather 下本地直方图即全局直方图，零通信。
        # count/map 内核档（§P4）：count_idx 直方图 + map_idx 分流（虚拟部署视图），
        # all_reduce 仍外置 HCCL；视图缺失/内核异常时整层回退 torch count/map。
        t0 = self._tick()
        view = self.npu_views.get(layer_id)
        map_view = self.npu_map_views.get(layer_id) if self.use_npu_count_map else None
        if (view is not None and self._segmented_width is not None
                and _KERNEL_GEOMETRY[tables.ep_size]["n_logical"] != self._segmented_width):
            # Special modes that bypass route must not launch a differently sized legacy kernel.
            view = map_view = None
        # 静态表模式：分流比例来自重建时预解的 ratio_static（周期热度），
        # map 只需本地计数——跳过热度 AR（静态比例与逐步热度无关）
        use_static = self._static_active() and tables.ratio_static is not None
        fake_flat: torch.Tensor | None = None
        matrix: torch.Tensor | None = None
        if map_view is not None:
            try:
                fake_flat = map_view.log2fake[flat]
                total_256, matrix = torch.ops.lplb_npu.count_idx(
                    fake_flat, self._n_sms, 256  # block_dim：分段并行参数，非 N_LOGICAL
                )
                # 内核计数在假逻辑空间；翻译回真实逻辑空间（gather 即反置换）
                hist = total_256[map_view.log2fake].to(torch.int32)
            except Exception:
                self._on_kernel_fallback("npu_count_error")
                map_view, fake_flat, matrix = None, None, None
        if map_view is None:
            hist = torch.bincount(flat, minlength=tables.n_logical).to(torch.int32)
        self.count_calls += 1
        w_hist = hist
        t_ar0 = self._tick()  # count 段结束 / AR 段开始（AR 未执行时两段间隔 ≈ 判断开销）
        if need_all_reduce and not use_static:
            w_hist = self._ar_buffer[: hist.numel()].copy_(hist)
            # ep_group 是 vllm GroupCoordinator(Patch)，torch.distributed 只接受
            # 底层已注册的 ProcessGroup（device_group，HCCL）
            pg = getattr(ep_group, "device_group", ep_group)
            # 组级集合：所有 EP rank 必须同层同步进入。DP-attention 下各 rank
            # token 数不同，min_tokens 门控（本地 batch）与模型空批早退都会
            # 造成集合不齐 → 全组挂死；该组合已在 ascend_config 启动期拒绝。
            dist.all_reduce(w_hist, group=pg)
        t1 = self._tick()

        # ② solve（§4.2）：LP 输出每条边流向原件的比例
        # 静态表模式直接取预解比例；逐步模式走 NPU 内核（视图可映射时），
        # 契约拒绝等异常落 torch 兜底；融合档一次调用直接产出 o_weight
        # （视图空间比例），不再落 ratio/ratio_edges 中间张量
        fused = (
            self.use_fused_solve
            and not self.use_relief_solve  # relief 臂不产 o_weight 缓冲，互斥
            and not self.debug
            and not use_static
            and view is not None
            and map_view is not None
        )
        ratio_edges: torch.Tensor | None = None
        if use_static:
            ratio_edges = tables.ratio_static
        elif self.use_relief_solve:
            # Relief：整数逐边移半，直接吃 w_hist 整数计数（不归一化，与
            # LP 臂的 w/w.max() 不同——整数算法无尺度不变需求）
            ratio_edges = self._solve_relief(layer_id, tables, w_hist)
        elif fused:
            try:
                bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
                self._solve_npu_fused(layer_id, view, map_view, w_hist, bufs["ow"])
            except Exception:
                self._on_kernel_fallback("npu_fused_error")
                fused = False
                ratio_edges = self._solve(tables, w_hist.float())
        elif view is not None:
            try:
                ratio_edges = self._solve_npu(view, w_hist)
            except Exception:
                self._on_kernel_fallback("npu_solve_error")
                ratio_edges = self._solve(tables, w_hist.float())
        else:
            ratio_edges = self._solve(tables, w_hist.float())
        ratio: torch.Tensor | None = None
        if self.debug and not fused:
            ratio = torch.zeros(tables.n_logical, dtype=torch.float32, device=flat.device)
            ratio[tables.edge_expert] = ratio_edges
        t2 = self._tick()

        # ③ map（§4.3）：精确整数分流，确定性打散（提取为 _map_stage 新老路径共用）
        out = self._map_stage(
            layer_id, tables, flat, hist, ratio_edges, view, map_view, fake_flat, matrix,
            fused=fused)
        t3 = self._tick()

        if self.debug:
            self._log_call(layer_id, topk_ids, tables, ratio, hist, out, t0, t_ar0, t1, t2, t3)
        return out.reshape(topk_ids.shape).to(topk_ids.dtype)

    def _ensure_map_bufs(self, layer_id: int, tables: "LayerTables", device) -> dict:
        """v4 持久 map 缓冲（ratio/ow）：形状随表重建变，惰性重建。
        消除 map 段 zeros/full 的分配+Fill 位点（慢相位分配停等）。"""
        bufs = self._map_bufs.get(layer_id)
        if (bufs is None
                or bufs["ratio"].numel() != tables.n_logical
                or bufs["ow"].numel() != tables.ep_size * 2
                or bufs["ratio"].device != device):
            bufs = {
                "ratio": torch.zeros(tables.n_logical, dtype=torch.float32, device=device),
                "ow": torch.full(
                    (tables.ep_size * 2,), FALLBACK_RATIO, dtype=torch.float32, device=device),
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
    ) -> torch.Tensor:
        """③ map（§4.3）：精确整数分流，确定性打散（新老路径共用）。

        内核档：o_weight 用视图空间比例（flip 前的内核直出语义）；
        内核打散 (cnt*499+41)%total 在 499|n_e 时退化为 499 量子化（§2.5
        原实现缺陷，内核忠实继承），debug 自检容差随之放宽。
        融合档（fused=True）：o_weight 已由 solve_fused 在内核里填好
        （0.5 兜底 + 视图空间比例），这里直接送 map_idx；异常时从 o_weight
        反推 ratio_edges 落回 torch 兜底。
        """
        if fused and map_view is not None:
            try:
                o_weight = self._map_bufs[layer_id]["ow"]
                mapped_physical = torch.ops.lplb_npu.map_idx_translated(
                    fake_flat,
                    o_weight.view(1, tables.ep_size, 2),
                    matrix,
                    map_view.o2r,
                    map_view.phy2log,
                    self._n_sms,
                    256,  # block_dim，同 count
                    map_view.out_translate,
                )
                return mapped_physical
            except Exception:
                self._on_kernel_fallback("npu_map_error")
                fused = False
                bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
                ow = bufs["ow"]
                # o_weight 是视图空间（含 0.5 兜底）；翻回 tables 原件方向重建 ratio
                ratio_edges = torch.where(view.flip, 1.0 - ow[map_view.ow_idx], ow[map_view.ow_idx])
        # v4：持久缓冲复用（zero_/fill_ 有清零内核但无分配——分配才是停等源）
        bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
        ratio = bufs["ratio"]
        ratio.zero_()
        ratio[tables.edge_expert] = ratio_edges
        if map_view is not None:
            try:
                o_weight = bufs["ow"]
                o_weight.fill_(FALLBACK_RATIO)
                view_ratio = torch.where(view.flip, 1.0 - ratio_edges, ratio_edges)
                o_weight[map_view.ow_idx] = view_ratio
                mapped_physical = torch.ops.lplb_npu.map_idx_translated(
                    fake_flat,
                    o_weight.view(1, tables.ep_size, 2),
                    matrix,
                    map_view.o2r,
                    map_view.phy2log,
                    self._n_sms,
                    256,  # block_dim，同 count
                    map_view.out_translate,
                )
                out = mapped_physical
            except Exception:
                self._on_kernel_fallback("npu_map_error")
                out = self._map(tables, ratio, hist, flat)
        else:
            out = self._map(tables, ratio, hist, flat)
        return out

    # ---------------- debug 计时与日志 ----------------

    def _tick(self) -> float:
        """debug 计时点。NPU 算子是异步的，取时前先同步；非 debug 模式零开销。"""
        if not self.debug:
            return 0.0
        if self.device is not None and self.device.type != "cpu":
            try:
                torch.npu.synchronize()
            except Exception:
                pass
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
        """逐次调用日志 + map 自检（逐边比对实际/期望原件分流数）。"""
        # map 自检：对输出按物理 id 做直方图，逐边验证精确分流。
        # 内核 map 档：打散式 (cnt*499+41)%n 在 499|n 时退化为 499 量子化
        #（§2.5 原实现缺陷，内核忠实继承），自检容差放宽到 min(n,499)+1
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

        # 4T 根因定性（11-23）：双路径直方图 + 逐 token 入域计数。
        # ref = 原始 topk_ids 直接 bincount（独立于 count 链）；hist = count 链产物
        # （含 log2fake 翻译/内核计数）。hdiff≠0 ⇒ count 链 bug；一致且集中 ⇒ 路由塌缩。
        # pt 逐 token 统计：min==max ⇒ 每 token 确定性地同一入域次数（零涨落实锤）。
        ref_hist = torch.bincount(
            topk_ids.reshape(-1).to(torch.int64), minlength=t.n_logical)
        hist_diff = int((hist.to(torch.int64) - ref_hist).abs().sum())
        _k = min(6, t.n_logical)
        _hv, _hi = torch.topk(hist, k=_k)
        _rv, _ri = torch.topk(ref_hist, k=_k)
        hist_top = ",".join(f"E{i}:{v}" for i, v in zip(_hi.tolist(), _hv.tolist()))
        ref_top = ",".join(f"E{i}:{v}" for i, v in zip(_ri.tolist(), _rv.tolist()))
        pt = t.in_scope[topk_ids.to(torch.int64)].sum(dim=1)
        pt_min, pt_max = int(pt.min()), int(pt.max())
        pt_at_min, pt_n = int((pt == pt_min).sum()), int(pt.numel())

        d = self._last_debug
        # 入域边的原件分流比例（avail=False 时全为 0.5 兜底值，所见即所得）
        edge_ratio = ratio[t.edge_expert].tolist()
        ratio_str = ",".join(f"{v:.2f}" for v in edge_ratio)
        logger.info(
            "[lplb] layer=%s T=%s K=%s | count %.3fms ar %.3fms solve %.3fms map %.3fms total %.3fms | "
            "avail=%s m=%.4f d_max=%.4f resid=%.4f x_M=%.2e | edges=%s in_scope_tok=%s map_mismatch=%s "
            "ratio=[%s] | hdiff=%s hist=[%s] ref=[%s] pt=%s..%s(%s/%s)",
            layer_id,
            topk_ids.shape[0],
            topk_ids.shape[1],
            (t_ar0 - t0) * 1e3,
            (t1 - t_ar0) * 1e3,
            (t2 - t1) * 1e3,
            (t3 - t2) * 1e3,
            (t3 - t0) * 1e3,
            d.get("avail"),
            d.get("m", float("nan")),
            d.get("d_max", float("nan")),
            d.get("residual", float("nan")),
            d.get("x_M", float("nan")),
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
            logger.warning("[lplb] layer=%s map 分流不精确：%s 条边实际与期望不符", layer_id, n_mismatch)
        self._time_sum["count"] += (t_ar0 - t0) * 1e3
        self._time_sum["ar"] += (t1 - t_ar0) * 1e3
        self._time_sum["solve"] += (t2 - t1) * 1e3
        self._time_sum["map"] += (t3 - t2) * 1e3
        self._time_sum["total"] += (t3 - t0) * 1e3
        self._time_n += 1

    @staticmethod
    def _build_lp(t: LayerTables, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A 两段式构建：clone 静态结构，scatter 填 w 系数，Big-M 列 = b - A·1。

        独立成方法供对拍测试复用（§5-2：scipy 用同一 (A, b, c) 求解比对）。
        """
        nv = t.nv
        a = t.a_static.clone()
        w_e = w[t.edge_expert]
        a[t.w_rows, t.w_cols] = w_e.repeat(2)
        b = t.b_static.clone()
        b[: t.ep_size] = -(t.f_mat @ w)
        a[:, nv - 1] = b - a @ torch.ones(nv, dtype=torch.float32, device=a.device)
        return a, b, t.c_vec

    def _solve_npu(self, view: NpuSolveView, w_hist: torch.Tensor) -> torch.Tensor:
        """NPU 内核 LP 求解（与 §4.2 同语义同常数）。返回 [E] 原件比例（float32）。

        内核已对不可用 group 原地落 0.5 兜底（probs 即为最终比例），
        可用组数原地累计进 self._npu_avail（stats 汇总时读取，高频路径零同步）。
        """
        self._npu_solve_calls += 1
        avail_before = int(self._npu_avail.item()) if self.debug else 0
        wk = self._wk_buffer
        wk.zero_()
        wk[view.wk_idx] = (w_hist[view.wk_src] * view.wk_scale).to(torch.int32)
        n_log = _KERNEL_GEOMETRY[view.r2o.shape[0]]["n_logical"]
        probs, _ = torch.ops.lplb_npu.solve(
            wk[:n_log].view(1, view.r2o.shape[0], n_log // view.r2o.shape[0]),
            view.r2o,
            view.phy2log,
            self._npu_avail,
            *self._solve_extra,
        )
        if self.debug:
            # 内核不暴露 m/d_max/resid/x_M；avail 读计数器增量（debug 才付同步代价）
            self._last_debug = {
                "avail": int(self._npu_avail.item()) > avail_before,
                "m": float("nan"), "d_max": float("nan"),
                "residual": float("nan"), "x_M": float("nan"),
            }
        # 内核比例是视图空间（视图原件方向）语义；flip 边翻回 tables 原件方向
        p = probs.view(-1)[view.ratio_idx]
        return torch.where(view.flip, 1.0 - p, p)

    def _solve_npu_fused(self, layer_id: int, view: NpuSolveView, map_view, w_hist: torch.Tensor,
                         o_weight: torch.Tensor) -> None:
        """solve 融合档：一次内核调用替代「wk 构建 + solve + o_weight 填充/散射」。

        内核算术与 Python 链路位级等价（int32 截断、IPM 步数、refine_from 均同
        _solve_npu）；o_weight 直接落视图空间比例（map_idx 的输入语义），
        ratio/ratio_edges 中间张量不再构建。表换算（int64→int32、ow_slot 按
        probs 槽位重排）只在视图重建后做一次，缓存在 self._fused_tabs。
        异常由调用方落回逐算子 NPU 路径/torch 路径。
        """
        self._npu_solve_calls += 1
        tabs = self._fused_tabs.get(layer_id)
        if tabs is None or tabs[0] is not view:
            e = view.r2o.shape[0] * view.dup
            slots = view.ratio_idx.tolist()
            if sorted(slots) != list(range(e)):
                # 概率槽与边不满一一对应时融合散射无定义，退逐算子路径
                raise ValueError(f"ratio_idx 不是 [0, {e}) 置换，融合档不可用")
            inv = torch.argsort(view.ratio_idx)
            tabs = (view,
                    view.wk_src.to(torch.int32),
                    view.wk_idx.to(torch.int32),
                    map_view.ow_idx[inv].to(torch.int32))
            self._fused_tabs[layer_id] = tabs
        _, wk_src, wk_idx, ow_slot = tabs
        n_log = _KERNEL_GEOMETRY[view.r2o.shape[0]]["n_logical"]
        torch.ops.lplb_npu.solve_fused(
            w_hist, wk_src, wk_idx, view.wk_scale, view.r2o, view.phy2log,
            self._npu_avail, ow_slot, o_weight, n_log // view.r2o.shape[0], *self._solve_extra)

    @staticmethod
    def _solve_lp(t: LayerTables, w: torch.Tensor, dikin_iters: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """纯 LP 求解（无计数/日志副作用，任意设备可用，无 host 同步）。

        静态表预解（update_layer_tables，CPU/周期热度）与在线求解（_solve，
        device/逐步热度）共用；标准形与常数同 §4.2。
        Returns: (边比例 [E]，avail 标量布尔张量，诊断张量 dict)
        """
        e, nv = t.n_edges, t.nv
        w = w / w.max().clamp(min=1.0)
        a, b, c = LplbPlanner._build_lp(t, w)

        x = torch.ones(nv, dtype=torch.float32, device=a.device)
        info = torch.zeros((), dtype=torch.int32, device=a.device)
        d = torch.zeros(nv, dtype=torch.float32, device=a.device)
        for _ in range(dikin_iters):
            d2 = x * x
            ad2 = a * d2.unsqueeze(0)  # A·D²
            gram = ad2 @ a.T  # [NC, NC] SPD
            lower, info = torch.linalg.cholesky_ex(gram)
            y = torch.cholesky_solve((ad2 @ c).unsqueeze(1), lower).squeeze(1)
            g = c - a.T @ y
            # 乘性更新（对齐 minilp.cu）：d = x∘g，x ← x∘(1 − 0.999·d/d_max)。
            # 该形式每步都把阻塞分量推进 99.9%，冷启动下 5 次迭代即可收敛；
            # 教科书 D² 形式 + 0.9 比率检验在本 LP 上 30 次迭代仍有数 % 差距。
            d = x * g
            d_max = d.max()
            alpha = _STEP_FACTOR / d_max.clamp(min=1e-12)  # d_max=0 即收敛，步长无害化
            x = x * (1.0 - alpha * d)

        residual = (a @ x - b).abs().max()
        avail = (
            (info == 0)
            & (d.max() < _AVAIL_D_MAX)
            & (x[nv - 1] >= 0)
            & (x[nv - 1] < _AVAIL_BIG_M)
            & (residual < _AVAIL_RESIDUAL)
        )
        diag = {"d_max": d.max(), "residual": residual, "x_M": x[nv - 1], "m": x[nv - 2]}
        fallback = torch.full((e,), FALLBACK_RATIO, dtype=torch.float32, device=a.device)
        return torch.where(avail, x[:e].clamp(0.0, 1.0), fallback), avail, diag

    def _solve(self, t: LayerTables, w: torch.Tensor) -> torch.Tensor:
        """全局单 LP，Dikin 仿射缩放迭代。返回 [E] 原件比例。

        标准形：min cᵀx s.t. Ax=b, x≥0；x=[a(E), b(E), s(R), m, x_M]。
        全程无 host 同步：Cholesky 失败经 info 进入 avail 判定、落 0.5 兜底
        （§4.6，规避原实现 posv status 未读的缺陷）。
        """
        self.solve_count += 1
        ratio, avail, diag = self._solve_lp(t, w.float(), self.dikin_iters)
        self.avail_fail_count += (~avail).to(torch.int64)
        if self.debug:
            # 以下 .item() 类读取引入 host 同步，仅验证期开启
            self._last_debug = {
                "avail": bool(avail.item()),
                "d_max": float(diag["d_max"].item()),
                "residual": float(diag["residual"].item()),
                "x_M": float(diag["x_M"].item()),
                "m": float(diag["m"].item()),
            }
            if not self._last_debug["avail"]:
                logger.warning(
                    "[lplb] LP avail 失败，本层全部边兜底 0.5：d_max=%.4f resid=%.4f x_M=%.2e",
                    self._last_debug["d_max"],
                    self._last_debug["residual"],
                    self._last_debug["x_M"],
                )
        return ratio

    def _solve_relief(self, layer_id: int, t: LayerTables, w: torch.Tensor) -> torch.Tensor:
        """Relief 整数逐边移半求解（relief.py）。返回 [E] 原件比例（float32）。

        整数算术无收敛失败：不进 avail_fail_count。固定负载 round(f_mat @ w)
        含出域专家 1/ndup 份额，误差 ≤ 出域专家数/2 token（R16 放置为 0）。
        轮次表缓存缺失时（理论不可达：update_layer_tables 统一重建）就地补建。
        """
        self.solve_count += 1
        rounds = self.relief_rounds.get(layer_id)
        if rounds is None:
            rounds = build_relief_rounds(t.w_rows[: t.n_edges], t.w_rows[t.n_edges :])
            if self.device is not None:
                rounds = [r.to(self.device) for r in rounds]
            self.relief_rounds[layer_id] = rounds
        tok = w[t.edge_expert].to(torch.int64)
        fixed = torch.round(t.f_mat.to(torch.float64) @ w.to(torch.float64)).to(torch.int64)
        ratio, _avail = relief_solve(
            tok, fixed, t.w_rows[: t.n_edges], t.w_rows[t.n_edges :],
            rounds, self.relief_passes,
        )
        return ratio

    def _map(
        self,
        t: LayerTables,
        ratio: torch.Tensor,
        counts_local: torch.Tensor,
        flat: torch.Tensor,
    ) -> torch.Tensor:
        """比例 → 物理 id。key = (i*499+41) & 0x7FFFFFFF 两两不同，
        按 (专家, key) 排序取段内位次，前 round(ratio_e × n_e) 个去原件。"""
        device = flat.device
        n = flat.numel()
        key = (torch.arange(n, dtype=torch.int64, device=device) * _SCATTER_MUL + _SCATTER_ADD) & _KEY_MASK
        sort_key = flat * (_KEY_MASK + 1) + key  # 字典序 (e, key)，值唯一 → 排序结果与实现无关
        order = torch.argsort(sort_key)
        e_sorted = flat[order]

        counts = counts_local.to(torch.int64)
        seg_start = counts.cumsum(0) - counts
        seg_pos = torch.arange(n, dtype=torch.int64, device=device) - seg_start[e_sorted]
        n_orig = torch.round(ratio * counts.to(torch.float32)).to(torch.int64)

        in_scope_sorted = t.in_scope[e_sorted]
        to_orig = in_scope_sorted & (seg_pos < n_orig[e_sorted])
        routed_sorted = torch.where(
            in_scope_sorted,
            torch.where(to_orig, t.phy_orig[e_sorted], t.phy_copy[e_sorted]),
            t.log2phy_static[e_sorted],
        )
        out = torch.empty_like(routed_sorted)
        out[order] = routed_sorted
        return out


# ---------------- 模块级单例与门控入口 ----------------

_PLANNER: LplbPlanner | None = None


def get_lplb_planner() -> LplbPlanner | None:
    return _PLANNER


def init_lplb_planner(eplb_config, moe_layers: list) -> LplbPlanner:
    """由 eplb_adaptor 在 init 时调用（§3.4 级 1 校验已在 config/adaptor 完成）。"""
    global _PLANNER
    planner = LplbPlanner(eplb_config)
    planner.build_all_layers(moe_layers)
    _PLANNER = planner
    return planner


def _is_graph_capturing() -> bool:
    """ACL Graph 捕获检测（§3.4 级 3：P2 仅 eager 路径启用）。"""
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def lplb_redirect(layer, topk_ids: torch.Tensor, in_profile_run: bool) -> torch.Tensor | None:
    """routed_experts._select_experts 的分叉入口。返回 None = 回退 log2phy 原路径。

    门控（§3.4，级 1 已在 init 校验）：级 2 profile run / 级 3 图捕获 / 级 4 token 阈值。
    拒绝原因计入 planner.gate_reject，debug 模式下逐次打 debug 日志。
    """
    planner = _PLANNER
    if planner is None:
        return None
    # 周期 stats 汇总已由 planner 后台线程负责，高频路径零调用
    reason = None
    if in_profile_run:
        reason = "profile_run"
    elif not planner._gate_open():
        reason = "gate_file"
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
        # forward context 未建立（非前向路径调用），按零通信处理
        comm_type = None
    need_all_reduce = comm_type in (MoECommType.MC2, MoECommType.ALLTOALL, MoECommType.FUSED_MC2)
    ep_group = None
    if need_all_reduce:
        ep_group = getattr(layer.moe_config, "ep_group", None)
        if ep_group is None:
            planner.gate_reject["no_ep_group"] = planner.gate_reject.get("no_ep_group", 0) + 1
            return None
    return planner.redirect(layer.eplb_layer_index, topk_ids, need_all_reduce, ep_group)
