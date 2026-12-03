# W2A8 算子优化性能测试报告 — 第一轮（12 业务场景，B28/B32/B36 三档）

日期：2026-11-28 ｜ 设备：Ascend950PR (arch35)，aicNum=36，aivNum=72 ｜ CANN 9.3.0

## 1. 版本说明

| 版本 | 包路径 | kernel .o SHA256 | tiling .so SHA256 | Block 数 |
|---|---|---|---|---:|
| V0 基线 | /home/gsh/ops-transformer/pkg/custom_transformer | 4b7ddcda… | 9c4b917f… | 32（硬编码） |
| V2-default 最终优化 | /home/gsh/ops-transformer/pkg_final/flat | b89465f3… | b44b0957… | 36（动态 B=min(aicNum,aivNum/2)） |
| V2-B32 强制32 | /home/gsh/ops-transformer/pkg_b32/flat | b89465f3… | cac428b7… | 32（临时 Host 补丁强制） |
| V2-B28 强制28 | /home/gsh/ops-transformer/pkg_b28/flat | b89465f3… | c81c9c19… | 28（scratch 补丁 + 资源守卫 aicNum≥28、aivNum≥56） |

- V0 = 优化前生产版本（固定 BLOCK_DIM=32）。
- V2 = 三项优化后（动态核数 + first_task 轮转调度 + 解除 E/N/D 限制），commit ce247e5 + 未提交 opt1 diff。
- B28/B32 与 V2 仅 tiling .so 不同，kernel 二进制与 V2-default 完全一致（b89465f3），隔离"Block 数"单变量。
- B28 实际启动核数已用 msprof 逐库核验：12 个用例全部 blockNum=28；资源守卫未触发（无 insufficient cores 报错）。
- 生产源码已恢复并核验：tiling.cpp SHA256 与备份逐字节一致（dcd3b88b…），git diff 回到 opt1 状态，临时补丁无残留。

## 2. 测试条件复现（严格对照原始 12 场景）

- 权重类型：全 W2（"GS32X32" = W2 的 N32×K32 pair LUT 格式，见算子文档；历史表 decode group_list=[1]×8 与 cmp_base_main 全 W2 配置一致）
- 4 模型形状（k/n/d，取自原始 run_manifest.json）：
  - ds4: 4096/4096/4096；ds41: 5120/4608/5120；glm53: 6144/4096/6144；kimi_k3: 3584/6144/3584
- 负载：decode [1]×8；prefill1 [800,400,256,256,128,128,128,32]；prefill2 [512,386,255,257,128,160,128,32]
- E=8，seed 1234–1245，swiglu_variant：ds4=1、ds41=1、glm53=0、kimi_k3=2
- 计时口径：msprof TASK 表 kernel 时间（startNs/endNs），warmup=10，test_iters=100，
  每用例恰好 100 条有效样本（脚本校验），四版本共用同一输入缓存（symlink，SHA256 记录于 input_sha256_biz12.json）

## 3. 核心对比表（median，µs）

| 模型 | 场景 | 历史值 | V0 (B32基线) | V2-B28 | V2-B32 | V2-B36(default) | 总加速比 V0→B36 |
|---|---|---:|---:|---:|---:|---:|---:|
| ds4 | decode | 56.05 | 56.024 | 58.441 | 56.152 | **55.112** | 1.017x |
| ds4 | prefill1 | 166.51 | 166.014 | 212.019 | 165.957 | **157.798** | 1.052x |
| ds4 | prefill2 | 149.03 | 150.606 | 179.355 | 150.185 | **140.988** | 1.068x |
| ds41 | decode | 78.69 | 78.431 | 75.009 | **69.765** | 70.013 | 1.120x |
| ds41 | prefill1 | 252.42 | 250.108 | 324.585 | 247.131 | **232.637** | 1.075x |
| ds41 | prefill2 | 221.71 | 221.742 | 267.292 | 217.334 | **205.023** | 1.082x |
| glm53 | decode | 72.29 | 72.055 | 75.135 | **71.718** | 71.718 | 1.005x |
| glm53 | prefill1 | 241.78 | 241.428 | 303.377 | 241.394 | **223.135** | 1.082x |
| glm53 | prefill2 | 217.76 | 217.267 | 255.661 | 217.803 | **200.312** | 1.085x |
| kimi_k3 | decode | 68.08 | 67.885 | 70.632 | 65.945 | **64.524** | 1.052x |
| kimi_k3 | prefill1 | 236.67 | 238.415 | 312.286 | 237.679 | **228.243** | 1.045x |
| kimi_k3 | prefill2 | 212.71 | 212.658 | 260.226 | 212.971 | **203.453** | 1.045x |

**历史值可比性**：V0 实测与历史值 12 项全部吻合，最大偏差 1.1%，说明历史表的计时口径与本轮 msprof 方法一致，环境可比。

## 4. Block 数三档扩展分析

### 4.1 核数扩展收益（同为轮转调度代码，仅 Block 数不同）

| 模型 | 场景 | 28→32 | 32→36 | 28→36 |
|---|---|---:|---:|---:|
| ds4 | decode | 1.041x | 1.019x | 1.060x |
| ds4 | prefill1 | **1.278x** | 1.052x | 1.344x |
| ds4 | prefill2 | **1.194x** | 1.065x | 1.272x |
| ds41 | decode | 1.075x | 0.996x | 1.071x |
| ds41 | prefill1 | **1.314x** | 1.062x | 1.395x |
| ds41 | prefill2 | **1.230x** | 1.060x | 1.304x |
| glm53 | decode | 1.044x | 1.003x | 1.048x |
| glm53 | prefill1 | **1.257x** | 1.082x | 1.359x |
| glm53 | prefill2 | **1.174x** | 1.087x | 1.276x |
| kimi_k3 | decode | 1.071x | 1.022x | 1.095x |
| kimi_k3 | prefill1 | **1.314x** | 1.041x | 1.368x |
| kimi_k3 | prefill2 | **1.222x** | 1.047x | 1.279x |
| **平均** | decode | 1.058x | 1.010x | 1.069x |
| **平均** | prefill1 | **1.291x** | 1.059x | 1.366x |
| **平均** | prefill2 | **1.205x** | 1.065x | 1.259x |

### 4.2 first_task 轮转调度独立收益（V0 → V2-B32，同为 32 Block）

| 模型 | decode | prefill1 | prefill2 |
|---|---:|---:|---:|
| ds4 | 0.998x | 1.000x | 1.003x |
| ds41 | **1.124x** | 1.012x | 1.020x |
| glm53 | 1.001x | 1.000x | 0.998x |
| kimi_k3 | 1.029x | 1.003x | 0.999x |
| 平均 | **1.038x** | 1.004x | 1.005x |

### 4.3 总收益（V0 → V2-B36/default）

| 模型 | decode | prefill1 | prefill2 | 模型平均 |
|---|---:|---:|---:|---:|
| ds4 | 1.017x | 1.052x | 1.068x | 1.046x |
| ds41 | 1.120x | 1.075x | 1.082x | 1.092x |
| glm53 | 1.005x | 1.082x | 1.085x | 1.057x |
| kimi_k3 | 1.052x | 1.045x | 1.045x | 1.047x |
| 负载平均 | 1.048x | 1.063x | 1.070x | **1.061x** |

## 5. 结论

1. **28→32 Block**：收益最大的扩展档。prefill1 平均 **+29.1%**、prefill2 平均 **+20.5%**、decode 平均 +5.8%。M≈2.3K 的 prefill 负载对 Block 数高度敏感，8 个 prefill 用例全部获得 +17~+31% 提升。
2. **32→36 Block**：收益明显放缓。prefill1 +5.9%、prefill2 +6.5%、decode +1.0%。
3. **模型扩展表现**：28→36 全档收益 ds41 > ds4 ≈ kimi_k3 > glm53（decode 例外，kimi_k3 +9.5% 最高）；prefill 类形状越大（ds41/glm53）核数扩展收益越高。
4. **B28 特有回退**：存在，且集中于 prefill——B28 相对 B32/B36 全面回退（prefill1 +21~31%、prefill2 +17~23%），甚至比 V0（同为 32 Block、无轮转调度）慢 19~31%；decode 也有 4~7% 回退（唯一例外 ds41 decode，轮转调度收益 +12.4% 超过核数损失）。**若部署在 28 AIC/56 AIV 的设备上需要特别注意 prefill 性能**。
5. **调度独立收益**：集中在 decode（平均 +3.8%，ds41 decode +12.4%），prefill 基本无收益（+0.4~0.5%）。
6. **总体**：V2-default(B36) 相对 V0：12 场景平均 **+6.1%**，decode +4.8% / prefill1 +6.3% / prefill2 +7.0%，无任何场景回退。
7. **波动检查**：四轮 48 次 msprof 的 std 均在 0.5–1.7µs（≤0.7%），无异常波动用例，未触发独立进程复测条件。

## 6. 证据归档

- 原始 msprof 数据库：/dev/shm/perf_runs/{v0,v2,v2b32,v2b28}_biz12_r1/<case>/prof/PROF_*/msprof_*.db（48 组 ×100 样本）
- 汇总：/dev/shm/perf_runs/{v0,v2,v2b32,v2b28}_biz12_r1/perf_summary.json
- 输入 SHA256：/dev/shm/perf_runs/input_sha256_biz12.json（四版本共用同一缓存）
- 用例配置：perf_biz12.json（与原始 cmp_base_main run_manifest.json 逐字段一致）
- 核数探针证据：/home/gsh/ops-transformer/w2a8_probe_log_evidence.log（aicNum=36 aivNum=72 blockDim=36）
- B28 scratch 流程：/dev/shm/w2a8_scratch_b28/（tiling.cpp.orig 备份 + 补丁副本）
- 工作区 diff 备份：/home/gsh/ops-transformer/w2a8_worktree_diff_ce247e5.patch
