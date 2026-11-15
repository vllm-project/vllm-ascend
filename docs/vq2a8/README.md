# VQ2A8 v0.3

本分支基于现有 vLLM Ascend v0.30.0 集成，使用 source-v3 无 perm 混精权重和
标准 ACLNN 完整 FFN。默认 decode 图回放，prefill eager；通过 `quantization=vq2a8` 接入。

| 工作 | 入口 |
| --- | --- |
| 功能、模型格式与支持边界 | [集成说明](vq2a8_gs32.md)、[运行时契约](vq2a8_gs32_runtime.md) |
| VQ2A8 1/2/4/8 卡吞吐 | [启动、测评命令与统计口径](vq2a8_batch_throughput.md) |
| 原始权重 baseline TP4 / DP4 | [baseline 命令](baseline_batch_throughput.md) |
| Baseline / VQ2A8 单步 decode profiling | [命令、采集边界与分析](decode_profiling.md) |
| GPQA Diamond / AIME 精度 | [精度评测](vq2a8_accuracy.md) |
| NPU 回归 | [NPU 验收](vq2a8_npu_ci.md) |
| 权重检查与导出 | [检查](vq2a8_checkpoint_inspect.md)、[规范](vq2_mixed_gs32_export_spec_20261112.md) |

当前五种吞吐负载是 1K/1K（共享前缀 0%）、16K/1K（0%）、64K/1K（0%）、64K/1K（90%）、
256K/1K（90%），K=1024 tokens。可选单个、多个或全部场景，输出默认 1K，也可改为 128 加快测试。
输入长度包含共享前缀；实际缓存命中率以服务 usage 为准。
旧 `run_vq2a8_throughput.py` 的 1024/128 默认值保留，用于已有性能记录的同口径回归。

核心脚本和独立数值 oracle 保留。`stage` 制品名称仍用于完整 FFN bridge；
测试中的 `reference` / `staged` 名称用于独立数值对照。支持情况以契约和验收结果为准。
