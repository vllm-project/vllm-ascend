# VQ2A8 精度评测指南

评测说明见 [VQ2A8 精度评测](../../docs/vq2a8/vq2a8_accuracy.md)，
EvalScope、下载排错与可选 τ-bench 安装见[评测环境安装](../../docs/vq2a8/vq2a8_eval_environment.md)。

精度文档包含指定 NPU 卡启动服务、上下文与采样参数、`--thinking` / `--no-thinking`、
GPQA Diamond / AIME25 / τ-bench 选择、内网离线数据、结果审计和 baseline 对比。
GPQA/AIME25 示例使用 `--offline-data-dir /mnt/share/g00872988/vq2a8-eval-data`。
τ-bench 另行安装固定任务环境包，两边共用 baseline 模拟用户服务。
具体输出预算以精度评测文档中的当前命令为准；不同预算分别建立基线。
官方 DeepSeek-V4-Flash-0731 的四卡服务启动命令和两种模式的离线评测命令见
[与原始模型对比](../../docs/vq2a8/baseline_accuracy.md)。
本目录中的脚本路径保持不变。

其他测试指南：

- [NPU CI 回归](../../docs/vq2a8/vq2a8_npu_ci.md)
- [1/2/4/8 卡吞吐测试与指定卡启动服务](../../docs/vq2a8/vq2a8_batch_throughput.md)
