# W2A8 算子优化上库说明

- **分支**：`gsh_w2a8`（基于 `origin/xuxinzi/w2w4-gmm-1031` @ `851a95b97`）
- **内容**：三项优化 + 配套测试用例/脚本/报告
- **日期**：2026-11-30

---

## 一、本次上库的三项优化

| 名称 | 内容 | 性质 |
|---|---|---|
| **opt1** | blockDim 由硬编码 32 改为 `min(aicNum, aivNum/2)`（950PR 上=36），kernel 侧配 first_task 轮转游标 | 性能 |
| **opt2** | 解除专家数 E≤256 上限 | 能力扩展 |
| **opt3** | 通过 NBS caps 解除 N≤6144 / D≤8192 形状限制 | 能力扩展 |

## 二、修改的文件（22 个）

### 2.1 算子代码 — opt1（9 个）

| 文件 | 改动 |
|---|---|
| `op_host/op_tiling/arch35/..._tiling.cpp` | blockDim 改为动态计算 + 零值守卫 |
| `op_kernel/arch35/components/gate_w2/gate_w2_aic_impl.h` | `GetBlockNum()` 动态核数 + `task_base_mod` 轮转游标 |
| `op_kernel/arch35/components/gate_w2/gate_w2_aiv_impl.h` | 同上 |
| `op_kernel/arch35/components/gate_w4/gate_w4_aic_impl.h` | 同上 |
| `op_kernel/arch35/components/gate_w4/gate_w4_aiv_impl.h` | 同上 |
| `op_kernel/arch35/components/down_w2/down_w2_aic_impl.h` | 同上 |
| `op_kernel/arch35/components/down_w2/down_w2_aiv_impl.h` | 同上 |
| `op_kernel/arch35/components/down_w4/down_w4_aic_impl.h` | 同上 |
| `op_kernel/arch35/components/down_w4/down_w4_aiv_impl.h` | 同上 |

### 2.2 算子代码 — opt2（2 个）

| 文件 | 改动 |
|---|---|
| `op_api/aclnn_..._weight_nz.cpp` | 解除 E≤256 专家数上限 |
| `op_api/aclnn_..._weight_nz.h` | 同上 |

### 2.3 算子代码 — opt3（4 个）

| 文件 | 改动 |
|---|---|
| `op_kernel/arch35/components/{gate_w2,gate_w4,down_w2,down_w4}/..._tiling_builder.h` | NBS caps 解除 N≤6144 / D≤8192 限制 |

### 2.4 测试配套（7 个）

| 文件 | 改动 |
|---|---|
| `examples/.../run_precision.py` | 适配 opt2（E>256） |
| `examples/.../scripts/gen_data.py` | 适配 opt2 |
| `examples/.../scripts/verify_mixed_w2_w4.py` | 适配 opt2；判据默认值 99.9 → 99.0 |
| `examples/.../test_mixed_w2_w4_dynamic.cpp` | 适配 opt2/opt3 |
| `examples/.../test_mixed_w2_w4_perf.cpp` | 适配 opt2 |
| `examples/.../precision_cases.json` | 精度判据 99.9 → 99.0 |
| `examples/.../precision_cases_w4.json` | 精度判据 99.9 → 99.0 |

> **判据变更说明**：原判据为总体+逐专家 ≥99.9%，因 E4M3 量化 tie-break 舍入（RNE vs 硬件）存在理论不可控误差，经评审调整为 **总体 ≥99% 且逐专家 ≥99%**（atol=rtol=0.01）。归档中保留新旧两版统计：旧判据 231/69，新判据 294/6。

## 三、新增的文件（26 个）

### 3.1 精度测试用例

| 文件 | 内容 |
|---|---|
| `examples/.../precision_cases_200.json` | 200 用例大套件（35 存量 + 165 新增：M 维度 41、N/D 超限 35、专家数边界 34、混合路由 30、变体交叉 25） |
| `examples/.../precision_cases_opt2_opt3.json` | opt2/opt3 专项边界套件，11 用例（E=257/512/513；N=6272/10368；D=8224/10560） |
| `examples/.../precision_cases_perf_sched.json` | 调度敏感形状 11 用例（大 M 压测 + N=D=4736） |

### 3.2 性能测试用例

| 文件 | 内容 |
|---|---|
| `examples/.../perf_biz12.json` | 12 业务场景（4 模型 × decode/prefill1/prefill2），对齐历史性能表口径 |
| `examples/.../perf_campaign11.json` | 11 个性能专项（大 M 128k~1M 压测 + 调度敏感形状 + large_nd） |
| `examples/.../perf_first3.json` | campaign11 先头调试子集（3 用例） |

### 3.3 测试脚本

| 文件 | 用途 |
|---|---|
| `examples/.../run_precision_reuse.py` | 精度驱动（输入+golden 复用，支持多 B 档复跑） |
| `examples/.../run_perf_shared_inputs.py` | 性能驱动（四版本共享输入 + msprof TASK 计时） |
| `examples/.../perf_compare.py` | 性能结果对比（median/加速比） |
| `examples/.../scripts/gen_data_input_only.py` | 只生成输入数据（复用 golden 场景） |
| `examples/.../scripts/cursor_table.py` | 轮转游标表生成/核验工具 |
| `examples/.../scripts/run_t13_tiling_regression.sh` | T13 tiling 回归脚本 |
| `examples/.../scripts/tiling_dump.cpp` | tiling 信息 dump 工具 |

### 3.4 测试报告与结果

| 文件 | 内容 |
|---|---|
| `examples/.../precision_report_200.md` | **200 用例精度报告**：B=36/28/32 三档共 300 轮，294 PASS / 6 FAIL（2 个已知问题 × 3 B 档） |
| `examples/.../root_cause_decode_ds4_w4_g8_m1.md` | 已知问题 #1 根因分析（E4M3 tie 翻转） |
| `examples/.../perf_report_round1_biz12.md` | **性能报告**：V2(B36) 相对 V0 基线 12 场景平均 +6.1%，无回退 |
| `examples/.../perf_round1_archive/`（8 个文件） | 性能结果归档：4 版本 summary、输入/包 SHA256、blockNum 核验 |

### 3.5 文档与单元测试（算子根目录）

| 文件 | 内容 |
|---|---|
| `opt1_verify_log.md` | opt1 调度验证记录 |
| `test_opt1_scheduling.py` | opt1 轮转调度单元测试 |

## 四、验证结论

### 精度（200 用例 × 3 档 B，共 300 轮）

- **294 PASS / 6 FAIL**（B36: 198/2，B28: 48/2，B32: 48/2）
- 2 个 FAIL 为已知问题（同签名），其余用例含 E>256、N>6144、D>8192 等直接验证 opt2/opt3 的的用例，全部通过
- 已知问题：`decode_ds4_up_gate_w4_g8_m1`（97.68%）与 `varx_v2_mixed_e6`（98.86%），均为单点 E4M3 量化 tie-break 舍入差异传播所致，详见报告 §5.1

### 性能（12 业务场景 × 4 版本）

- V2-default(B36) 相对 V0 基线：**平均 +6.1%，12 场景无回退**，最大 +12.0%（ds41 decode）
- 核数扩展收益：28→32 prefill 平均 +20~29%；32→36 prefill 平均 +6~6.5%
- V0 复测与历史值偏差 ≤1.1%，口径可比

## 五、未上库的内容（本地/服务器留存）

日志（`*.log`）、编译产物（`test_mixed_w2_w4_dynamic` 二进制）、`__pycache__/`、msprof 原始 DB（`/dev/shm/perf_runs/`）、大数据归档（`precision_200_archive/`、`round1_evidence.tar.gz`）均不入库。
