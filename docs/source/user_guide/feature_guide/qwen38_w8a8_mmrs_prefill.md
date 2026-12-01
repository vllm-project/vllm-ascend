# Qwen3.8 W8A8 纯 Prefill 端到端实测

真实模型纯 Prefill 有小幅收益：并发 32、输入 2048/4096 时，相对合并基线的输入吞吐提升为 2.72% / 2.69%。
收益明显小于单个 down projection 的算子微基准加速；低并发的部分结果
存在较大波动。本结论限于以下配置和有限请求批次。

## 测试范围

2026-12-01 在 A3 服务器使用已有的
`/mnt/weight/Qwen3.8-27B-w8a8` 全量真实权重进行测试，未下载或修改权重。
逻辑设备 4、5 是物理 NPU 2 的两个 die，TP=2，不能称为两张物理卡。
环境为 CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7，
A3 r148 镜像中的 vLLM 0.33.0。Ascend 修改按镜像配套源码移植，
没有用本地不同版本的完整源码覆盖运行环境。

两组均启用 FlashComm1 dense SP，使用 eager、纯文本、完整 64 层模型。
`max_model_len=8192`、`max_num_batched_tokens=4096`、`max_num_seqs=32`，
`gpu_memory_utilization=0.80`，关闭 prefix caching。唯一切换项为：

```json
{"ascend_compilation_config":{"fuse_quantized_mm_reduce_scatter":true}}
```

基线设置为 `false`。两组都经过模型真实请求验证，不使用 dummy 权重。
融合日志覆盖 64 个 MLP `down_proj` 和 16 个 Full Attention `o_proj`，
共 80 个量化投影。此 checkpoint 的 48 个 GDN `out_proj` 为 BF16，
继续使用原路径。

## 测量方法

- 使用官方 `vllm bench serve`，输入为固定长度随机 token，长度 2048/4096，
  并发 1/8/32，`request_rate=inf`，`random_range_ratio=0`。
- 每轮预热 4 个请求，正式请求数为 `max(8, concurrency)`，每组重复三次，
  随机种子为 42/43/44。A/B 两组使用相同种子及参数。
- 所有 smoke、预热和正式请求均限制生成 1 token，设置 `ignore_eos=true`。
  核验正式请求 `output_lens` 全为 1，成功数等于请求数，失败数为 0。
- 输入吞吐按 `total_input_tokens / duration` 计算，不用包含输出 token 的
  `total_token_throughput` 替代。TTFT 包含服务端排队和调度等待。
- 顺序为基线 A、融合、基线 B；回测基线用于观察时间漂移。服务器其他设备
  上仍有任务。这里测量有限请求批次，不代表长时间生产流量的稳态性能。

## 结果

基线列取前后两轮共六次结果的中位数，融合列取三次中位数。
吞吐单位为 input tokens/s，收益按未取整数值计算。

| 输入 tokens | 并发 | 基线 | 融合 | 输入吞吐提升 |
| --- | --- | --- | --- | --- |
| 2048 | 1 | 7215.8 | 7350.5 | +1.87% |
| 2048 | 8 | 8830.1 | 8990.1 | +1.81% |
| 2048 | 32 | 9116.8 | 9364.9 | +2.72% |
| 4096 | 1 | 7983.0 | 8092.4 | +1.37% |
| 4096 | 8 | 8962.1 | 9203.5 | +2.69% |
| 4096 | 32 | 9159.9 | 9406.5 | +2.69% |

TTFT 单位为 ms；分别取每轮 mean/p95 的中位数，并非合并所有请求后重新计算 p95。

| 输入 tokens | 并发 | 基线 mean | 融合 mean | 基线 p95 | 融合 p95 |
| --- | --- | --- | --- | --- | --- |
| 2048 | 1 | 282.98 | 277.59 | 299.86 | 290.18 |
| 2048 | 8 | 1167.40 | 1143.96 | 1772.73 | 1742.05 |
| 2048 | 32 | 3869.14 | 3769.41 | 6927.54 | 6744.74 |
| 4096 | 1 | 512.24 | 505.23 | 524.06 | 516.73 |
| 4096 | 8 | 2102.34 | 2048.07 | 3491.59 | 3401.73 |
| 4096 | 32 | 7428.66 | 7242.91 | 13583.24 | 13226.67 |

高并发的 A/B/A 核验如下，各列均为各自三次中位数：

| 输入 tokens | 并发 | 基线 A | 融合 | 基线 B | 相对 A / B 的提升 |
| --- | --- | --- | --- | --- | --- |
| 2048 | 32 | 9106.7 | 9364.9 | 9129.8 | +2.84% / +2.58% |
| 4096 | 32 | 9159.8 | 9406.5 | 9160.1 | +2.69% / +2.69% |

2048 输入、并发 1 的基线 A/B 中位数为 7291.9/6983.5 tokens/s，
漂移约 4.2%，超过该点相对合并基线的融合收益。该点只能视为观察值，
不能认定已有稳定加速；并发 32 的基线回测用于支持本次较小的性能收益。

### 请求与资源核验

共计入 54 轮、864 个正式请求，全部成功，输出长度全部为 1。
三组保留的 smoke 记录中，生成 token 均为 `partial`，生成 token logprob 为
`-0.0071010589599609375`，top-5 token 及其 logprobs 完全相同。
两个基线均无 MMRS 激活记录，融合组覆盖全部 80 个目标投影。

启动 profile 上报每 die 权重 14.47 GiB、torch reserved 48.19 GiB，
基线与融合组一致；这些是启动阶段统计，未单独测量压测期间的显存峰值。

## 复现

服务启动命令见[接入说明](qwen38_w8a8_mmrs.md#环境与启动)。切换融合开关后
重启服务，保持其余配置不变。以下为一个测试点，2048 输入同理：

```bash
vllm bench serve --backend vllm \
  --base-url http://127.0.0.1:18038 --endpoint /v1/completions \
  --model /models/Qwen3.8-27B-w8a8 --served-model-name qwen38-w8a8 \
  --tokenizer /models/Qwen3.8-27B-w8a8 --dataset-name random \
  --random-input-len 4096 --random-output-len 1 --random-range-ratio 0 \
  --num-prompts 32 --max-concurrency 32 --request-rate inf --ignore-eos \
  --num-warmups 4 --seed 42 --metric-percentiles 50,95,99 \
  --save-result --save-detailed --result-dir /workspace/prefill-results \
  --result-filename fused-in4096-c32-r0.json --disable-tqdm
```

本次驱动脚本在同一 Python 进程内逐组调用官方 benchmark 的 `main`，
避免每轮重复导入运行环境；每组重新解析上述参数并保存独立 JSON。

## 原始记录与边界

记录位于服务器 `/home/ubuntu/qwen38-mmrs-20261201/workspace/`，
容器 `lsh_main_1123` 内对应 `/workspace/`：

- `prefill-results/{baseline-a,fused,baseline-b}-in*-c*-r*.json`：正式请求及详细延迟。
- `prefill-results/combined-{baseline-a,fused,baseline-b}.json`：按模式汇总的原始数据。
- `prefill-results/smoke-*.json`：4096-token 确定性首请求及 top-5 logprobs。
- `prefill-results/summary.json`：吞吐、延迟中位数和融合投影清单。
- `prefill-server-baseline-a-retry.log`、`prefill-server-fused.log`、
  `prefill-server-baseline-b.log`、`prefill-server-baseline-b-resume.log`：
  启动参数、权重加载与推理日志。
- `r148-mmrs-runtime.patch`：镜像配套源码上的最小运行时补丁。
- `prefill-unit.log`：包含新开关的 321 项标准 Linux UT。

首次基线加载期间其他任务占用了设备，触发显存检查失败；相关任务自行退出后
重新启动，未计入性能样本，也未终止其他用户任务。此前上游
`PassConfig.fuse_gemm_comms` 已移除导致的参数错误已通过 Ascend 类型化开关修复。

基线 B 的最后一组（4096 输入、并发 32）运行时容器停止，退出码 137，
Docker 标记 `OOMKilled=false`，事件记录为容器收到 `kill signal=9`，调用方未确认。
确认设备空闲后重启容器，
使用相同参数仅补测这一组的三轮；中断轮次不纳入统计，保留其日志。

本次仅验证纯 Prefill、输出长度 1，不涵盖多 token decode、ACLGraph、MTP、
图像输入、128k 上下文或评测集精度。单请求 logprobs 一致不能替代完整精度评测。
性能结果也不能用于推断底层计算通信重叠比例；该比例还需 profiler 证据。
