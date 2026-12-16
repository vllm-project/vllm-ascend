# Echo Sparse KV Offload Optimization & Bottleneck Analysis (Ascend 950DT / v0.34.0)

## 1. 背景与目标

本文档记录基于 Ascend 950DT（A5）、GLM-5.2 FP8 C8（`bs=16, ctx=125k, out=64, MTP=3`）的 **Echo Sparse KV Offload** 当前已完成优化、与 **HiSparse (`v0.34.0`)** 在 4 卡 EP4（32L+MTP）上的实测对比、Trace 级根因分析以及后续待优化点。

- **短期目标**：4 卡 EP4（32L+MTP）端到端 `p50_device_step` 明显优于 HiSparse（`< 43.45 ms`）。
- **中期目标**：在 8 卡 EP8 完整模型（78L+MTP）上验证并完成调优。

---

## 2. 已完成的优化

1. **Echo Decode 架构与 Ordered Indexer v2**
   - 按 IndexShare 分组维护常驻热点缓存（`EchoPlan` / `EchoGroup`，`capacity=8192`），通过 `ordered_pack`（Triton `tag_cutoff`）与 `DirectKV`（`KV_DIRECT_DECODE_SLOTS=1`）减少解码阶段索引整理和 slot 还原开销。
   - 启用 FP8 C8 紧凑 KV 布局（`row_bytes=656`），显著降低 H2D 搬运带宽需求。
   - 启用 `MlaPrologV3` 融合与 per-step decode lengths 缓存。

2. **H2D 搬运内核与 Host 内存优化**
   - `KvPagedPlanLoadSlice` 采用 4-slot 流水线 H2D 搬运，支持按比例切片和动态指定 AIV 核数（`oproj_prefetch_aivs` / `prolog_prefetch_aivs`）。
   - 同步 Owner 层搬运使用 64 AIVs 跑满带宽；Follower 层支持单阶段 100% 侧流预取（`oproj_split_pct=100`）。
   - Host KV 内存开启透明大页（`MADV_HUGEPAGE`），大幅降低跨 PCIe/UB 页表 miss 开销。

3. **新增 `megamoe` 预取触发点（本次提交）**
   - 新增 `echo_prefetch_mode="megamoe"`（`ascend_config.py` / `echo_decode.py` / `moe_comm_method.py`）。
   - 将 Follower 下一层的 `KvPagedPlanLoadSlice` 发射时机从 `o_proj` 入口后移至 `_apply_cann_mega_moe` 调用 `self.mega_moe(...)` 之前（即 `aclnnMm` + `aclnnMoeGatingTopK` 之后），以消除 `aclnnMm` 的 AIV 争抢阻塞，同时保持 100% ACLGraph 捕获与回放兼容。

---

## 3. 4 卡 EP4（32L+MTP）实测对比

测试配置：`bs=16, ctx=125k, out=64, MTP=3, FP8 C8, device_buffer_size=8192`。

| 配置 | `p50_device_step` | `min_device_step` | `p50_tpot` | Trace / 代码基线 |
| --- | :---: | :---: | :---: | --- |
| **HiSparse (`device_buffer_size=8192`)** | **43.45 ms** | **40.80 ms** | **65.27 ms** | `--trace`, `v0.34.0` |
| Echo opt (`aivs=64, split=100%, hugepage`) | 43.81 ms | 42.10 ms | 61.50 ms | no-trace, `v0.32.0` |
| Echo opt (`aivs=32, split=100%, hugepage`) | 44.38 ms | 42.63 ms | 73.58 ms | `--trace`, `v0.32.0` |
| Echo baseline (`aivs=32, split=60/40, nohuge`) | 57.96 ms | 54.69 ms | 91.91 ms | `--trace`, `v0.32.0` |

> 注：Echo 当前实测仍基于 `o_proj` 触发点与 `v0.32.0` 基线；`megamoe` 触发点与 `v0.34.0` 组合待 4 卡空闲后立即实测。

---

## 4. Trace 级根因诊断

### 4.1 HiSparse (`v0.34.0`) 表现分析
- 在 Leader 层的 `QuantLightningIndexerV2` 之后，立即在 `group.copy_stream` 上连续发射整组 4 层（Leader + 3 Followers）的 `gather_rows_kernel`（64 AIVs，总计 `17.12 ms/step`）。
- 直接暴露在关键路径上的等待时间约 `5.87 ms/step`（Leader 等待 + 尾延迟）。
- 其余 `11.26 ms` 的“掩藏”实际上严重饿死了主算流上的 AIV 算子（`ConcatD` `3.58 ms`、`DynamicMxQuant` `3.28 ms`、`TensorMove` `2.53 ms`，合计 `10.25 ms` vs Echo `1.00 ms`），且跨卡 `gather` 不均衡导致 Leader 层 `MegaMoe` 拉长到 `1281 us`（`MegaMoe` 总计 `16.85 ms` vs Echo `15.72 ms`）。

### 4.2 Echo（`o_proj` 触发，`split=100%`）瓶颈分析
- **头号瓶颈（`~10.8 ms/step`）：MoE Router `aclnnMm` 阻塞**
  - `o_proj`（`QuantBatchMatmulV3`，纯 `AI_CORE`，24 blocks）仅耗时 `~40.7 us`，与纯 `AI_VECTOR_CORE` 的 `KvPagedPlanLoadSlice`（`370–470 us`）无冲突。
  - 但 `o_proj` 结束后，主算流立刻进入 MoE Router 的 `aclnnMm_MatMulV3Common_MatMulV3`（`(64, 6144) x (256, 6144) -> (64, 256)`，`MIX_AIC`，32 blocks）。
  - 无侧流重叠时 `aclnnMm` 仅耗时 `10.6–11.5 us`；在 144 个 Follower 层上与 `PlanLoad` 重叠时被拉长至 **`459.7 us` avg**（累计 `11.12 ms/step`）。
- **次要影响（`~2–3 ms/step`）：Follower 层 `MegaMoe` 尾延迟**
  - 无 `PlanLoad` 重叠的 group-tail 层 `MegaMoe` 约 `472.5 us`，而有 `PlanLoad` 重叠的 Follower 层拉长至 `~600 us`。
- **MTP / Group 0 尾延迟**
  - `sid=17` 上 `KvPagedPlanLoadSlice` 达 `2352.4 us/step`，`MegaMoe` 达 `3073.2 us/step`；Group 0 的平均 miss 数高达 `~63k–73k`（其余 group 仅 `~11k–23k`）。

---

## 5. 待优化点（Backlog）

1. **【P0】验证 `echo_prefetch_mode="megamoe"` 并调优 AIV 核数**
   - 在 4 卡 EP4 上实测 `megamoe` 模式（配合 `EP4_PREFETCH_AIVS = 16 / 24 / 32 / 48 / 64`）并抓取 `--trace`。
   - 预期直接消除 `aclnnMm` 的 `~10.8 ms/step` 阻塞，并通过控制 `PlanLoad` AIV 核数平衡 `PlanLoad` 耗时与 `MegaMoe` 争抢。

2. **【P1】探索 MoE Router `aclnnMm` 纯 `AI_CORE` 路径（备选/叠加方案）**
   - 检查 `AscendGateLinear`（`(64, 6144) x (256, 6144)`）是否可走纯 `AI_CORE` MatMul 算子路径，从根本上避免 Router 与侧流 AIV 搬运的核争抢。

3. **【P1】定位并优化 MTP / Group 0 的高 Miss 与尾延迟**
   - 排查 `avg miss per group` 中 Group 0 异常偏高（`~73.6k`）而 Group 1 为 `0` 的原因，检查 MTP 层热点缓存命中率、索引映射及 Host 大页配置。

4. **【P2】Host 内存大页与 NUMA 亲和性合入主流程**
   - 将 benchmark 脚本中验证有效的 `MADV_HUGEPAGE` 与本地 NUMA 绑定策略产品化合入 `SparseKVOffloadManager` 默认配置。

5. **【P2】8 卡 EP8 完整模型（78L+MTP）验证**
   - 在 4 卡 EP4 端到端稳定超越 HiSparse 后，在 8 卡 EP8 全量 78L+MTP 上完成精度、ACLGraph 回放率与端到端吞吐/TPOT 验收。
