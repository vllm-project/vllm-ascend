# VQ2A8 v0.4

本分支基于现有 vLLM Ascend v0.30.0 集成，使用 source-v3 无 perm 混精权重和
标准 ACLNN 完整 FFN。默认 decode 图回放，prefill eager；通过 `quantization=vq2a8` 接入。

当前 `feat/vq2a8-gs32-28core` 基于 `feat/test_vq2a8_v0.4_v2` 的 `961940602`，
完整导入 PR 15071 泛化核数算子并适配其单输出接口，详见[迁移与验收说明](operator_pr15071_migration.md)。
v0.4 基线曾于 2026-11-20 rebase 到官方 `releases/v0.30.0` 的 `0c002b4b4`；
该基线相对上游的改动与验证边界见[分支审计](vq2a8_v0.4_review.md)。
运行、评测与 profiling 统一使用以下 scale repack 输出：

```bash
export MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
```

原始 `20261113` 目录仅作为 [scale repack](../../tools/repack_vq2a8_scales.py) 的输入。
已有完整 `-scale13zero` 副本时直接使用；切换模型路径后需重启服务，无需因此重编译算子。
如果加载时报 `out_dim_scale requires the low 13 FP32 bits to be zero`，先核对实际启动的模型路径；
目录后缀本身不证明内容已转换，加载器仍会检查真实 scale。Baseline 使用原始 `DeepSeek-V4-Flash-0731`。

| 工作 | 入口 |
| --- | --- |
| 功能、模型格式与支持边界 | [集成说明](vq2a8_gs32.md)、[运行时契约](vq2a8_gs32_runtime.md) |
| 新版算子与 28/32 核验收 | [PR 15071 完整替换及框架适配](operator_pr15071_migration.md) |
| VQ2A8 1/2/4/8 卡吞吐 | [启动、测评命令与统计口径](vq2a8_batch_throughput.md) |
| VQ2A8 + 原始 DSpark 草稿 TP4 / DP4 | [DSpark NPU 验收](vq2a8_npu_ci.md#dspark) |
| 原始权重 baseline TP4 / DP4 | [baseline 命令](baseline_batch_throughput.md) |
| Baseline / VQ2A8 单步 decode profiling | [命令、采集边界与分析](decode_profiling.md) |
| 精度评测环境安装 | [EvalScope 与可选 τ-bench](vq2a8_eval_environment.md) |
| GPQA Diamond / AIME25 / τ-bench 精度 | [精度评测](vq2a8_accuracy.md) |
| 原始模型 baseline 精度 | [TP4/EP4、B64/C64、每题 10 次](baseline_accuracy.md) |
| NPU 回归 | [NPU 验收](vq2a8_npu_ci.md) |
| 权重检查与导出 | [检查](vq2a8_checkpoint_inspect.md)、[规范](vq2_mixed_gs32_export_spec_20261112.md) |

当前五种吞吐负载是 1K/1K（共享前缀 0%）、16K/1K（0%）、64K/1K（0%）、64K/1K（90%）、
256K/1K（90%），K=1024 tokens。可选单个、多个或全部场景，输出默认 1K，也可改为 128 加快测试。
输入长度包含共享前缀；实际缓存命中率以服务 usage 为准。
旧 `run_vq2a8_throughput.py` 的 1024/128 默认值保留，用于已有性能记录的同口径回归。

核心脚本和独立数值 oracle 保留。`stage` 制品名称仍用于完整 FFN bridge；
测试中的 `reference` / `staged` 名称用于独立数值对照。支持情况以契约和验收结果为准。
