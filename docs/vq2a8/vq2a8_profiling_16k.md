# VQ2A8 16K 输入 profiling

用于分析 TTFT、TPOT 和吞吐瓶颈。脚本为 [run_vq2a8_profile_16k.sh](../../tools/run_vq2a8_profile_16k.sh)，
默认 950DT 四卡 TP4/EP4，输入 **16384 token**，每条请求输出 **10 token**，并发默认 1。
输入使用官方 `prefix_repetition`，共享前缀长度为 0，关闭 Prefix Cache；`--ignore-eos` 防止提前结束。

服务沿用 [吞吐测试](vq2a8_batch_throughput_2.md) 的 VQ2A8 权重、MRV2 和 decode 图：
`max-num-batched-tokens=8192`、`max-num-seqs=64`、`max-model-len=136192`、block size 32、显存比例 0.9。
DSpark、异步调度和 DSA 多流保持关闭。当前脚本只做 TP4，不循环切换并行模式。

## 1. 启动服务

先停止占用卡 `0,1,2,3` 或端口 `8003` 的服务，在原有能运行 VQ2A8 的环境执行：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
bash tools/run_vq2a8_profile_16k.sh serve
```

脚本调用 `tools/serve_vq2a8.py --profile-dir ...`，由现有启动工具生成官方 `--profiler-config`，
通过 `/start_profile`、`/stop_profile` 控制 CPU/NPU 采集。实现依据见仓库的
[服务 profiling 指南](../source/developer_guide/performance_and_debug/service_profiling_guide.md)。
加载权重、启动图捕获和客户端预热均在采集窗口之外；不额外安装 profiler。

终端打印 `PROFILE_SERVE_DIR`，其中保存 `serve.log`、服务配置、版本和 `traces/`。
不要直接复用未配置 profiler 的普通吞吐服务，否则采集接口不可用。

## 2. 发起采集

服务就绪后，在另一个终端执行：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
CONCURRENCY=1 bash tools/run_vq2a8_profile_16k.sh run
```

每次只测一档，并按以下顺序执行：

| 阶段 | 请求数 | 每条输入 / 输出 | profiler |
| --- | --- | --- | --- |
| 预热 | 并发数 C | 16384 / 10 | 关闭 |
| 延迟和吞吐参考 | C × 4 | 16384 / 10 | 关闭 |
| 时间线采集 | C | 16384 / 10 | 开启 |

参考轮保持原吞吐测试的四波请求；采集轮只发一波，减少 trace 体积。两轮使用相同 seed 和输入构造规则。
每轮完成后校验请求成功数和每条输入、输出 token 数。参考轮完成就更新 `summary.json`，无需等待采集轮。
采集中报错或收到 Ctrl+C 时，脚本会尝试停止 profiler，保留已完成结果。SIGKILL 或机器断连不保证完成清理。

C1 先看没有其他请求干扰时的耗时，再手动选当前吞吐测试中有问题的并发档，例如：

```bash
CONCURRENCY=16 bash tools/run_vq2a8_profile_16k.sh run
# 需要时改为 32 或 64，范围为 1～64；不用重启服务。
```

客户端并发不代表每一步都以相同 batch 执行。16K prefill 会分块；C1、8192 token 预算下通常至少需要两个 prefill 调度步。
并发升高后，prefill 与其他请求的 decode 可能混跑，实际 batch 和等待以时间线为准。
输出只有 10 token 时，早到达 decode 的请求可能在后续请求完成 prefill 前就结束，因此 C64 不能保证采到稳定的 B64 decode。
同一服务只允许一个本脚本客户端采集，期间也应暂停其他压测和业务请求。

**10 是总输出 token 数**：首 token 计入 TTFT，通常剩余 9 个 decode 步用于观察 TPOT/ITL。
这份短输出 trace 用来定位瓶颈；16K/10 的输出 TPS 受 prefill 影响很大，不能替代原来的 16K/1K 吞吐测试。

## 3. 结果和分析

终端打印 `PROFILE_RUN_DIR`。每次运行都创建新目录，不覆盖之前的结果：

```text
benchmark-results/vq2a8-profile-16k/serve-tp4-<时间戳>-<随机串>/
  serve.log
  service-runtime.json
  traces/
  run-c1-<时间戳>-<随机串>/
    summary.json
    warmup/result.json
    16k-10-p0-unprofiled_c1_r1/result.json
    16k-10-p0-profiled_c1_r1/result.json
    trace-manifest.json
```

`summary.json` 的 `runs` 按 `case` 区分未采集轮和采集轮，记录输出 TPS、QPS、TTFT/TPOT/ITL/E2EL。
**评估优化收益时看 `unprofiled`**；`profiled` 的延迟受采集开销影响。两轮请求数不同，也不要用它们的延迟差直接估算 profiler 开销。
`complete=true` 表示两轮请求结果通过校验，不代表 trace 已导出；trace 完整性单独看 `trace-manifest.json` 的 `exports_complete`。
失败时参考轮仍保留。预热不计入 summary。

TP4 正常应有 4 份本次新生成的 worker trace。`trace-manifest.json` 列出本次路径，避免混入同一服务之前的采集。
用 MindStudio Insight 打开各 rank 的 `ASCEND_PROFILER_OUTPUT/trace_view.json`，结合 `kernel_details.csv`、`op_statistic.csv` 查看：

| 现象 | 重点检查 |
| --- | --- |
| C1 TTFT 高 | 两个及后续 prefill 分块中的 attention/indexer、完整 FFN、通信和 CPU 下发间隙 |
| C1 TPOT 高 | decode 图回放、VQ2A8 完整 FFN、attention、采样及同步开销 |
| 并发升高后 TTFT/TPOT 变差 | 请求排队、prefill/decode 混跑、实际 batch、KV 抢占及慢 rank |
| HCCL/dispatch/combine 占比高 | EP 通信、专家负载不均、rank 间等待和计算通信重叠 |

关注最慢 rank 和关键路径；不要把多 stream 或四个 rank 的 kernel 时长相加当作请求延迟。
TTFT 还包含客户端到服务端的处理和排队，不能只用 worker 上的 prefill kernel 时间解释全部差异。
采集窗口从正式客户端启动前开始，首尾还包含客户端准备等待和 profiler 控制开销；按实际模型执行区间分析，不用整份 trace 的时长计算 TPOT。
输出只有 10 token，样本较短；优化后用关闭采集的原吞吐脚本验证收益。

若原始 `*_ascend_pt` 已生成，但 trace 为空，或日志出现 daemon process 无法解析的错误，
先停止本轮服务，再在同一环境独立解析。下面路径替换为终端打印的 `PROFILE_SERVE_DIR`：

```bash
SERVE_DIR=/home/g00872988/vllm-ascend-vq2a8/benchmark-results/vq2a8-profile-16k/serve-tp4-实际目录
python -c 'import sys; from torch_npu.profiler.profiler import analyse; analyse(sys.argv[1])' "$SERVE_DIR/traces"
find "$SERVE_DIR/traces" -name trace_view.json -size +0c -print
```

离线解析不会改写之前的 summary 或 manifest。若启动/停止采集返回失败，先检查 `serve.log`，不能仅凭 benchmark 请求成功认定采集成功。
