# VQ2A8 gather 对照实验

本实验对照 16K 并发 2 的 gather 崩溃。脚本依次启动两个全新的 TP4 服务，每组运行一次：

| 设置 | A：triton | B：torch |
| --- | --- | --- |
| gather | 上游 Triton 实现 | PyTorch 参考实现 |
| 权重 | 同一个 VQ2A8 0731 路径 | 相同 |
| 并行 | TP4、DP1、EP4 | 相同 |
| MoE 通信 | AllGather，跳过 MC2 初始化 | 相同 |
| 输入 / 输出 | 16384 / 1024 tokens | 相同 |
| 并发 | 先 1，后 2 | 相同 |
| 正式请求数 | 每档并发 × 4，即 4、8 | 相同 |
| 每步 token 预算 | 8192 | 相同 |
| 最大活动序列 / 上下文 | 64 / 136192 | 相同 |
| 内存比例 / block size | 0.8 / 32 | 相同 |
| Prefix cache / DSpark | 关闭 | 相同 |
| 阶段同步 / decode graph | 开启 / FULL_DECODE_ONLY | 相同 |

输入仍使用官方 `prefix_repetition`，种子与原复现脚本一致。
每档先执行一次输出 1 token 的预热，然后执行正式请求；四个 rank 都需要遇到 `1+8191`。
这些结果用于判断是否崩溃，不用于比较吞吐、TTFT 或 TPOT。

根据 [serve.md 启动失败分析](serve_startup_analysis.md)，对照脚本现在默认使用 MoE AllGather，
避开模型构造阶段的 MC2 通信器初始化。EP4 仍然开启，普通 HCCL 通信仍需正常工作。
这里的 MoE AllGather 是专家并行通信；A/B 比较的 block-table gather 是 KV 块表整理，两者是不同操作。
通信方式会影响执行时序，两组都通过时只能说明本轮没有复现，不能据此认定上一轮段错误已经修复。

## 一次执行两组

先停止之前手动启动的诊断服务，释放本次使用的四张卡和 8003 端口。
在服务器的现有 Python 环境中执行：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
python -m tools.compare_vq2a8_gather
```

默认权重路径已经固定为：

```text
/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
```

默认使用卡 `0,1,2,3`。需要换成另外四张卡时：

```bash
python -m tools.compare_vq2a8_gather --devices 4,5,6,7
```

A 组崩溃后，脚本仍会保存其摘要、清理自己创建的进程组，然后启动 B 组。
脚本不会按进程名批量杀进程，也不会停止其他服务。Ctrl+C 会清理本脚本启动的服务并停止后续组。
两组都通过时退出码为 0；任一组失败时为 1，但仍会完成另一组并保存结果。

## 保存结果

原始日志位于：

```text
benchmark-results/gather-ab/<时间戳>/
├── summary.json
├── triton/
│   ├── serve.log
│   ├── client.log
│   ├── commands.txt
│   ├── service-runtime.json
│   ├── workers/
│   └── direct16k/summary.json
└── torch/
    └── 同上
```

每档客户端请求结束时更新该组的 `direct16k/summary.json`；每组结束时更新总 `summary.json` 和对比文档。
报告写入 `docs/vq2a8`：

- `vq2a8-heap-<时间戳>-triton.md`：A 组诊断摘要。
- `vq2a8-heap-<时间戳>-torch.md`：B 组诊断摘要。
- `vq2a8-gather-ab-<时间戳>.md`：对照结果，包含两组摘要，优先发送这个文件。

终端会打印服务日志、请求日志和最终报告的完整路径。

## 如何判断

| 结果 | 含义 |
| --- | --- |
| A 失败、B 通过，且均覆盖目标形状 | 原 gather 路径参与触发，继续区分设备指针、kernel、launcher 或历史损坏 |
| A、B 都失败 | 对比首个错误和停止阶段，替换尚未消除故障 |
| A、B 都通过 | 本轮未复现，不能认定已修复 |
| A 通过、B 失败 | 先看参考实现的设备兼容性、语义和失败位置 |
| 缺少四个 rank 的实现确认或目标形状 | 对照证据不足 |

PyTorch 参考实现按请求索引取行，仅覆盖有效 block counts 范围，保留有效范围之后的旧值，清零 padding 行。
它写入原有输出缓冲区，保持图回放引用的地址。参考实现绕过原 Triton kernel 和设备指针数组，
因此 B 组通过尚不能单独区分这两者谁有问题。

两组都会在目标混合步记录实际请求映射、counts、设备指针数组、stride 及其预期值；
`gather_block_tables validated` 表示 counts 与请求映射核对已经完成，随后才调用选定实现。
指针和 stride 的实际值与预期值只记录，不自动修正。
致命信号只记录当前线程，避免大量线程池线程挤掉故障线程；手动 SIGUSR2 仍记录全部线程。

## 单独运行或查看命令

只重跑 B 组：

```bash
python -m tools.compare_vq2a8_gather --variants torch
```

需要恢复原来的自动通信选择时，两组一起使用：

```bash
python -m tools.compare_vq2a8_gather --moe-comm-method auto
```

`auto` 允许符合条件的 GS32 使用 MC2，也会恢复其初始化过程。该选项在总 `summary.json`、对照报告及每组
`service-runtime.json` 的 `serving_config.moe_comm_method` 中记录。
普通 `tools.serve_vq2a8` 启动仍默认 `auto`；手动服务可添加 `--moe-comm-method allgather` 使用相同的绕过方式。

只查看两组命令，不启动服务：

```bash
python -m tools.compare_vq2a8_gather --dry-run
```

启动等待默认 1800 秒，每个请求测试点最多等待 3600 秒，可通过 `--startup-timeout`、`--bench-timeout` 调整。
`--port` 修改服务端口，`--model` 修改权重路径，`--output` 指定新的原始结果目录，`--report-dir` 指定 Markdown 目录。
该脚本不安装依赖、不升级软件、不执行 lint 或全量测试。参考实现的 950DT 行为需以实际 A/B 结果为准。
