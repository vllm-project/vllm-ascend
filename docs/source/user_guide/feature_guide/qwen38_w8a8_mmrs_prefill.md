# Qwen3.8 W8A8 纯 Prefill 端到端实测

## 2026-12-07：最新 A3 Nightly 四组对照

最新镜像上已完成全关、仅 MMRS、仅 QKV AGMM、两者全开以及全关回测。
并发 32、输入 2048–16384 时，MMRS 相对首尾基线提升约 2.4%–2.8%，
QKV AGMM 约 0.45%–0.56%，组合约 3.0%–3.3%；组合相对仅 MMRS 的额外提升
为 0.47%–0.56%。这些是同配置的组合实测结果。

### 环境与候选代码

- 服务器 `199.203.1.3`，A3 逻辑设备 8、9，同一物理 NPU 4 的两个 die，TP=2。
- 官方 `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a3`，
  构建时间 `2026-12-06T14:03:17Z`；拉取后固定为
  `sha256:5aeaf9ba3a04ac5f78781ba2b9ded776d731f46357774905260050e31c4536fa`。
- CANN `9.3.0.P253` / `V100R001C13SPC001B200`，torch `2.13.0+cpu`，
  torch_npu `2.13.0.post1`，transformers `5.19.0`，vLLM `0.34.0+empty`。
- vLLM commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`；镜像配套 Ascend base
  `6c6c551857ddd80f4ddd97126d03c4681cb275a3`。将私仓 `b301c40d4` 相对
  `89a6a8e09` 的融合实现和测试增量干净应用到该基线，保留镜像配套依赖与原有源码更新。
  本轮没有将旧分支的完整源码替换进新镜像。
- 完整 64 层真实 `/mnt/weight/Qwen3.8-27B-w8a8`，只读挂载；纯文本、eager、
  FlashComm dense SP，关闭 prefix cache，无 PD KV 传输。
- `max_model_len=32768`、`max_num_batched_tokens=4096`、`max_num_seqs=32`、
  `gpu_memory_utilization=0.65`。8K/16K 输入经过 chunked prefill。

所有模式使用同一份候选代码、设备、模型和启动参数，只切换
`ascend_compilation_config.fuse_quantized_mm_reduce_scatter` 和
`ascend_compilation_config.fuse_quantized_all_gather_mm`。顺序为基线 A、MMRS、
AGMM、组合、基线 B，每个模式重启服务。FFN gate/up 不安装 AGMM。

使用镜像自带的官方 `vllm bench serve`，固定长度随机 token，输入
2048/4096/8192/16384，并发 1/8/32，每点三轮，种子 42/43/44；
`request_rate=inf`、`random_range_ratio=0`、`ignore_eos=true`，输出长度 1。
每轮预热 4 个请求，正式请求数 `max(8, concurrency)`。共 180 轮、2880 个正式请求，
全部成功，逐轮核验输入长度及输出长度。它测量有限请求批次的性能。

### 吞吐结果

下表为各模式三轮中位数，单位 input tokens/s。额外收益比较组合与仅 MMRS。

| 输入 | 并发 | 基线 A | MMRS | AGMM | 组合 | 基线 B | 组合相对 MMRS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | 1 | 8188.38 | 8406.78 | 8212.48 | 8423.28 | 8151.37 | +0.20% |
| 2048 | 8 | 9029.16 | 9268.43 | 9083.89 | 9317.78 | 9030.66 | +0.53% |
| 2048 | 32 | 9228.36 | 9476.39 | 9272.52 | 9526.00 | 9221.24 | +0.52% |
| 4096 | 1 | 8721.38 | 8966.98 | 8759.62 | 8996.77 | 8680.80 | +0.33% |
| 4096 | 8 | 9140.13 | 9393.45 | 9185.45 | 9436.97 | 9145.18 | +0.46% |
| 4096 | 32 | 9216.59 | 9468.32 | 9260.64 | 9512.97 | 9217.53 | +0.47% |
| 8192 | 1 | 8600.01 | 8826.51 | 8630.80 | 8865.82 | 8590.58 | +0.45% |
| 8192 | 8 | 8986.53 | 9227.28 | 9029.22 | 9268.97 | 8986.65 | +0.45% |
| 8192 | 32 | 9035.50 | 9269.74 | 9080.48 | 9320.71 | 9035.45 | +0.55% |
| 16384 | 1 | 8291.97 | 8504.59 | 8336.14 | 8533.97 | 8301.71 | +0.35% |
| 16384 | 8 | 8630.23 | 8840.64 | 8665.03 | 8890.18 | 8634.20 | +0.56% |
| 16384 | 32 | 8670.91 | 8882.19 | 8711.91 | 8931.85 | 8672.81 | +0.56% |

并发 32 时，相对首尾基线分别计算的收益如下。区间不是置信区间。

| 输入 | MMRS | AGMM | 组合 | 首尾基线漂移 |
| --- | --- | --- | --- | --- |
| 2048 | +2.69%–2.77% | +0.48%–0.56% | +3.23%–3.30% | -0.077% |
| 4096 | +2.72%–2.73% | +0.47%–0.48% | +3.21%–3.22% | +0.010% |
| 8192 | +2.59% | +0.50% | +3.16% | -0.001% |
| 16384 | +2.41%–2.44% | +0.45%–0.47% | +2.99%–3.01% | +0.022% |

高并发点的首尾基线最大绝对漂移为 0.077%。低并发结果需结合漂移解释：
2048/4096、并发 1 的基线漂移分别约 -0.45%/-0.47%，不能将其较小增量视为
同样稳定的收益。逐轮吞吐、mean/p95/p99 TTFT 与详细请求结果均已保存。

### 正确性与验证边界

- 465 项相关 Linux UT、10 项两 rank 原生算子测试通过，后者覆盖 ND/NZ 和 padding。
- 组合组运行时命中 80 个量化 MMRS 投影（64 FFN down、16 Full Attention o）和
  16 个 Full Attention QKV AGMM 投影；两个全关基线均无对应融合激活。
- 每模式 5 个单 token smoke 的生成 token 与基线相同。基线 A/B 的生成 token、
  logprobs、top-20 全部一致；融合相对基线存在数值差异：MMRS/组合的共同 top-20
  最大绝对 logprob 差约 0.461842，AGMM 约 0.331182。组合相对仅 MMRS 也有差异，
  最大绝对 logprob 差约 0.323355。完整任务精度仍未验证。
- 本轮没有验证多 token decode、图模式、TP4/TP8、A2 或跨物理卡的整模性能，
  没有单独测量运行时显存峰值或底层计算通信重叠比例。

原始记录位于 `199.203.1.3:/home/ubuntu/qwen38-fusion-latest-20261207/`。
`results.tar.gz` 包含各模式完整启动命令、逐轮 benchmark 命令及 JSON、服务日志、
实际应用补丁、源码哈希、软件版本和模型元数据指纹；SHA256 为
`f5246863b450945c6eb9352d3d67d101f2fadb800b27cccc9cbfd6b897d1a334`。
独立实验容器已停止，设备已释放。

## 2026-12-01：仅 MMRS 历史实验

真实模型纯 Prefill 有小幅收益：并发 32、输入 2048/4096 时，相对合并基线的输入吞吐提升为 2.72% / 2.69%。
收益明显小于单个 down projection 的算子微基准加速；低并发的部分结果
存在较大波动。本结论限于以下配置和有限请求批次。

### 测试范围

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

### 测量方法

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

### 结果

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

#### 请求与资源核验

共计入 54 轮、864 个正式请求，全部成功，输出长度全部为 1。
三组保留的 smoke 记录中，生成 token 均为 `partial`，生成 token logprob 为
`-0.0071010589599609375`，top-5 token 及其 logprobs 完全相同。
两个基线均无 MMRS 激活记录，融合组覆盖全部 80 个目标投影。

启动 profile 上报每 die 权重 14.47 GiB、torch reserved 48.19 GiB，
基线与融合组一致；这些是启动阶段统计，未单独测量压测期间的显存峰值。

### 复现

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

### 原始记录与边界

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
