# DeepSeek-V4-Flash-0731 四卡吞吐测试

使用四张 950DT，环境为 vLLM / vLLM Ascend v0.30.0，权重路径固定为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731`。
通过 `vllm serve` 启动服务，使用 `vllm bench serve` 压测。命令在 `/home/g00872988/vllm-ascend-vq2a8` 下使用 Bash 执行。
精度测试见 [baseline_accuracy.md](baseline_accuracy.md)。

## 测试配置

启动参数参考 [Ascend v0.30.0 模型教程](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/DeepSeek-V4-Flash.html)，保留 MRV2、FP8 KV/indexer 和 decode 图，将 8 卡 DP8/EP8 改为下面的四卡配置。DSpark 默认关闭，开启方法保留在启动命令后。四卡容量和性能尚未实测。

| 模式 | Attention / 普通层 | routed MoE | 每引擎 `max-num-seqs` | 全局活动序列上限 |
| --- | --- | --- | ---: | ---: |
| `tp4` | TP4 / DP1 | EP4 | 64 | 64 |
| `dp4` | TP1 / DP4 | EP4 | 16 | 64 |

两种模式均为 EP4、PP1、PCP1、DCP1，使用同一组四张卡。EP 与 TP/DP 的关系见 [专家并行说明](https://docs.vllm.ai/en/v0.30.0/serving/expert_parallel_deployment/#single-node-deployment)。
两种模式的 `max-num-batched-tokens` 都设为每引擎 `8192`，上下文上限都是 `136192`，与 [VQ2A8 吞吐测试](vq2a8_batch_throughput_2.md) 一致。表中的 64 是全局活动序列上限，实际 decode batch 取决于调度。

DP4 每引擎最多 16 条序列，但长输入的 prefill 仍可使用 8K token 预算，因此预算不必随序列数同比缩小。
本次固定的是每引擎预算：TP4 合计 8192，DP4 合计上限 32768。若另测相同全局预算，DP4 可设为每引擎 2048，两种权重都同步修改并另存结果。

`K=1024 tokens`。前三项关闭前缀缓存（APC）；最后一项开启 APC，并逐个预热 DP rank 的公共前缀。

| 用例 | 总输入 | 输出 | 公共前缀 | 独立后缀 | APC |
| --- | ---: | ---: | ---: | ---: | --- |
| `4k-2k-p0` | 4096 | 2048 | 0 | 4096 | 关闭 |
| `16k-1k-p0` | 16384 | 1024 | 0 | 16384 | 关闭 |
| `64k-1k-p0` | 65536 | 1024 | 0 | 65536 | 关闭 |
| `128k-1k-p90` | 131072 | 1024 | 117964 | 13108 | 开启 |

P90 的公共前缀取 `floor(131072 × 0.9)=117964`，占输入的 89.9994%。实际命中率受混合 KV cache 块对齐和缓存淘汰影响，从 `/metrics` 读取。
总上下文设为 `136192`，容纳最大用例的 `131072+1024=132096`，并给 DSpark 留出余量。

两种权重都用官方 `prefix_repetition` 构造输入，使用相同版本的客户端、相同 seed 和相同 tokenizer 文件。先核对 tokenizer 文件哈希，避免同长度、同 seed 却产生不同负载。
P0 统一关闭 APC；P90 统一在每轮清缓存后逐 rank 预热公共前缀。

默认使用物理卡 `0,1,2,3`；若使用 `4,5,6,7`，修改启动命令中的 `ASCEND_RT_VISIBLE_DEVICES`。

## 启动服务（终端 A）

下面默认启动 TP4+EP4。先用 `CACHE_MODE=off` 测前三项，再停止服务，改为 `CACHE_MODE=on` 测 P90。
切换缓存开关或并行配置都需要重启服务。

```bash
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8
CACHE_MODE=off                 # 128K/1K P90 改为 on，并重启服务
MODEL_PATH=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
SERVED_MODEL=deepseek-v4-flash-0731
PORT=8006

case "$CACHE_MODE" in
  off) CACHE_ARGS=(--no-enable-prefix-caching) ;;
  on) CACHE_ARGS=(--enable-prefix-caching) ;;
  *) echo 'CACHE_MODE 必须是 off 或 on' >&2; exit 1 ;;
esac

SERVE_DIR="benchmark-results/dsv4-throughput/tp4/serve-$CACHE_MODE-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SERVE_DIR"
python -m pip freeze > "$SERVE_DIR/packages.txt"
python - <<'PYENV' | tee "$SERVE_DIR/environment.txt"
from importlib.metadata import version
import vllm
import vllm_ascend
for package in ('vllm', 'vllm-ascend', 'torch', 'torch-npu'):
    print(package, version(package))
print('vllm:', vllm.__file__)
print('vllm_ascend:', vllm_ascend.__file__)
PYENV
sha256sum "$MODEL_PATH/config.json" "$MODEL_PATH/model.safetensors.index.json" \
  > "$SERVE_DIR/model-files.sha256"
printf '%s\n' "mode=tp4 ep=4 cache=$CACHE_MODE port=$PORT model=$MODEL_PATH" \
  > "$SERVE_DIR/settings.txt"

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_SERVER_DEV_MODE=1
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=1024
export VLLM_USE_FASTOKENS=1

vllm serve "$MODEL_PATH" \
  --host 127.0.0.1 --port "$PORT" --served-model-name "$SERVED_MODEL" \
  --tensor-parallel-size 4 --data-parallel-size 1 --enable-expert-parallel \
  --pipeline-parallel-size 1 --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 1 --distributed-executor-backend mp --api-server-count 1 \
  --dtype auto --safetensors-load-strategy prefetch \
  --max-model-len 136192 --max-num-batched-tokens 8192 \
  --max-num-seqs 64 --gpu-memory-utilization 0.9 \
  --enable-chunked-prefill "${CACHE_ARGS[@]}" --block-size 32 \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --tool-call-parser deepseek_v4 --enable-auto-tool-choice \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --no-disable-hybrid-kv-cache-manager \
  --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true}' \
  --generation-config vllm --seed 0 \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

需要测 DP4 时，停止服务后手动修改启动命令和 [客户端脚本](../../run_official_dsv4_throughput.sh)：

- 服务端并行参数改为 `--tensor-parallel-size 1 --data-parallel-size 4`，增加 `--data-parallel-size-local 4 --data-parallel-backend mp`，保留 `--enable-expert-parallel`；`--max-num-seqs` 改为 `16`。
- 服务端和客户端脚本的 `PORT` 都改为 `8007`；客户端的 `RANKS=(0)` 改为 `RANKS=(0 1 2 3)`，用于逐个预热 DP rank。
- 两端结果路径、`mode=tp4` 标签和客户端汇总初始化参数 `--mode tp4` 中的 `tp4` 改为 `dp4`，然后重新启动服务和压测。

原始 0731 的量化方式由框架自动识别，FP8 KV/indexer 通过启动参数指定。
服务日志会保存并行配置、图配置、KV 容量和显存信息。默认不传 `--speculative-config`，即关闭 DSpark。
需要测 DSpark 5 时，在上面的 `vllm serve` 参数中加入 `--speculative-config '{"num_speculative_tokens":5,"method":"dspark"}'`，重启服务，并将服务端、客户端结果路径中的 `tp4` 改为 `tp4-dspark5`（DP4 对应 `dp4-dspark5`）。

## 运行压测（终端 B）

脚本每轮先清缓存，再预热，最后发送正式请求。`/reset_prefix_cache` 需要服务端设置 `VLLM_SERVER_DEV_MODE=1`；上面的启动命令已设置，并绑定本机地址。
压测期间不要发送其他请求，等上一轮结束后再清缓存。DP reset 会广播到所有引擎，但返回值不能证明每个 rank 都已清空；脚本检查 `success=true`，并在每轮更换种子。

仓库根目录已提供 [run_official_dsv4_throughput.sh](../../run_official_dsv4_throughput.sh)，在同一环境的另一个终端直接运行：
脚本默认连接 TP4 服务，只需传入 `GROUP`：`pc0` 对应服务的 `CACHE_MODE=off`，`pc90` 对应 `on`。

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc0 \
  bash /home/g00872988/vllm-ascend-vq2a8/run_official_dsv4_throughput.sh
# 重启为 APC on 后，改为 GROUP=pc90。
```

首次运行加上 `CONCURRENCIES=1 REPEATS=1 NUM_PROMPTS=1`，先确认这组用例能跑通。
正式测试去掉这些覆盖项，按 C=1/2/4/8/16/32/64 扫描。每档请求数为 `4×C`，默认只跑 1 次；预热不计入正式请求数和耗时。
也可用 `CONCURRENCIES=16` 单独跑某个并发，保持请求数和重复次数一致。

| 并发 C | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式请求数 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |

## 查看结果

脚本启动时在本次时间戳目录创建 `summary.json` 并打印完整路径；每完成一个“用例 × 并发 × 轮次”且校验通过，就立即更新一次。
默认 TP4、PC0 的位置为 `benchmark-results/dsv4-throughput/tp4/pc0/<时间戳>/summary.json`。
文件记录模型名称和路径、并行模式、缓存分组，以及 `runs` 中各测试点的输入输出长度、请求数、seed、TPS、QPS、耗时和延迟统计。
`completed_points` / `expected_points` 表示进度；默认 PC0 为 21 点、PC90 为 7 点，全部正式测试点通过后 `complete=true`。
失败或中断会保留已完成结果，未跑齐时 `complete=false`。汇总通过临时文件替换更新，PC0、PC90 和不同启动次数分别保存，预热不计入。

每轮目录包含 `result.json`、预热和压测日志，以及前后的 `/metrics` 快照。脚本会检查成功请求数和输入、输出 token 数；失败的轮次不要计入吞吐比较。

默认每档只跑 1 次，直接记录该轮 `output_throughput`，同时查看 `request_throughput` 和 TTFT/TPOT/ITL/E2EL 的 p50/p90/p95/p99。一轮结果不反映轮间波动；出现异常时可单独重跑该档。
`output_throughput` 是整组四卡的输出 token/s；`total_token_throughput` 包含缓存命中的输入 token，不代表实际 prefill 计算量。

需要比较 TP4、DP4 时，先看相同并发下的结果，再分别报告峰值。C=1/2 时，DP4 的四个 Attention rank 不会全部同时工作。某个并发显存不足时记录失败，调整配置后另测。

两种权重已对齐用例、请求数、缓存策略、上下文和每引擎 token 预算。服务端仍有差异：VQ2A8 使用同步调度并关闭共享专家多流，本页保留原始权重的运行配置；实际 KV/indexer dtype、图桶和线程配置需结合启动日志记录，吞吐差值仍包含这些运行差异。

缓存命中率用前后快照的计数增量计算：`Δprefix_cache_hits_total / Δprefix_cache_queries_total`。
DP4 按 engine 标签分别计算，再用查询 token 数加权汇总。PC0 的查询数若为 0，记为缓存关闭；PC90 同时记录设定的共享比例和实际命中率。
确认末尾快照已包含本轮统计；计数尚未刷新时，稍后重新抓取。指标完整名称为 `vllm:prefix_cache_hits_total` 和 `vllm:prefix_cache_queries_total`，版本变化时以 `/metrics` 的 HELP 为准。

## 版本与源码

- 固定版本：[vLLM Ascend v0.30.0](https://github.com/vllm-project/vllm-ascend/tree/c09d3e20b9c45c80b34ae3781440d90904a44023)、[vLLM v0.30.0](https://github.com/vllm-project/vllm/tree/ced6857afa0ea7b2e3f0846a62e1394e90f15607)。
- [0731 模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/config.json)：MXFP8/MXFP4 权重、1M 上下文、DSpark block size 5。
- [prefix_repetition](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/benchmarks/datasets/datasets.py#L4380) 先生成公共前缀。预热和正式请求使用相同 seed，前缀一致。
- [bench 内置预热](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/benchmarks/serve.py#L838)会重复第一条完整请求，所以脚本关闭 `num-warmups` 和 ready check，单独预热公共前缀。
- [DP 路由请求头](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/generate/base/serving.py#L238)：`X-data-parallel-rank`，用于逐 rank 预热。
- [add_special_tokens](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/protocol.py#L115)：设为 false，避免自动添加 BOS 改变输入长度。
- 缓存重置接口：[reset_prefix_cache](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/serve/dev/cache/api_router.py#L20)、[dev router](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/launchers/api_server/routers.py#L34)。
