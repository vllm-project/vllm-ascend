# 无 perm VQ2A8 混精模型：四卡吞吐测试

使用四张 Ascend 950，模型为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`。
所有命令在 `/home/g00872988/vllm-ascend-vq2a8` 下使用 Bash 执行。服务端使用当前分支的 `tools/serve_vq2a8.py` 和配套 GS32 构建产物，客户端使用官方 vLLM v0.30.0 `vllm bench serve`。
原始权重的命令见 [baseline 吞吐测试](baseline_batch_throughput_2.md)。两边使用相同版本的压测客户端。

默认 TP4+EP4，需要 DP4 时按第 5 节手动修改。两种权重都先关闭 DSpark，使用 MRV2 和 decode 图。
本页 VQ2A8 命令沿用同步调度、关闭共享专家多流的测试配置；baseline 仍有不同的运行配置，比较时记录实际 KV/indexer dtype、图桶和线程配置。

| 参数 | TP4 / DP1 / EP4 | TP1 / DP4 / EP4 |
| --- | --- | --- |
| 每引擎活动序列上限 | 64 | 16，合计 64 |
| 每引擎 token 预算 | 8192 | 8192，合计上限 32768 |
| 总上下文上限 | 136192 | 136192 |
| 设备内存预算 | 每卡 0.8 | 每卡 0.8 |
| KV block size | 32 | 32 |

DP 每引擎序列数较少，不代表 prefill 需要的 token 预算也同比减少。本次统一每引擎 8192；它是每步上限，实际处理量取决于请求和调度。
若另测与 TP4 相同的全局预算，DP4 可设为每引擎 2048，VQ2A8 和 baseline 都要同步修改并另存结果。

HTTP 测试统一为以下四项，`K=1024 tokens`：

| 用例 | 总输入 | 输出 | 公共前缀 | 独立后缀 | APC |
| --- | ---: | ---: | ---: | ---: | --- |
| `4k-2k-p0` | 4096 | 2048 | 0 | 4096 | 关闭 |
| `16k-1k-p0` | 16384 | 1024 | 0 | 16384 | 关闭 |
| `64k-1k-p0` | 65536 | 1024 | 0 | 65536 | 关闭 |
| `128k-1k-p90` | 131072 | 1024 | 117964 | 13108 | 开启 |

输入由官方 `prefix_repetition` 构造，两边使用同一生成方式和 seed，并先核对 tokenizer 文件哈希。
P0 直接关闭 APC，不再用独立 `cache_salt` 模拟零命中。P90 每轮清缓存后预热公共前缀，再发送完整输入；DP4 需预热全部 rank。
117964 / 131072 约为 89.9994%，实际命中率仍受压缩缓存对齐和淘汰影响，从 `/metrics` 统计。

每次手动运行一个用例，正式请求数默认 `4×并发`。前三项直接测量，不额外预热；只有 P90 单独预热公共前缀，预热不计入正式吞吐。

| 并发 C | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式请求数 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |

本页 HTTP 测试统计端到端输出 TPS，包含排队、prefill、decode 和响应交付。
旧的 `run_vq2a8_long_context_throughput.py` 保留用于历史五用例复测，本页主对照不再调用它。

模型需符合[导出规范](vq2_mixed_gs32_export_spec_20261112.md)。只接受自然输入列顺序，旧 `.perm` 张量会被拒绝。
已有完整 `scale13zero` 副本时无需重复 [scale repack](../../tools/repack_vq2a8_scales.py)；该步骤只清零 routed `out_dim_scale` 的低 13 位，不修改其他权重。
首次使用新权重先执行 [EP4/B64 验收](vq2a8_npu_ci.md#新-repack-权重四卡验收)。本次长上下文和 8K 调度预算仍需在目标 NPU 验证。

## 0. 构建标准 ACLNN 算子

在已准备好运行及构建依赖、匹配当前硬件的 CANN、Torch/TorchNPU、vLLM 环境中，从仓库根目录构建：

```bash
COMPILE_CUSTOM_KERNELS=1 python -m pip install -e . --no-build-isolation --no-deps -v
```

完整 FFN 通过 `_C_ascend` 扩展调用自定义 ACLNN 包，无需指定 GS32 `.o/.so` 路径。
`--no-deps` 保留既有 Python 依赖；算子实现小改可按[增量构建说明](vq2a8_gs32_runtime.md#小改后如何重建)只重建 ACLNN 包。
首次迁移必须重建，并先通过 [NPU 验收](vq2a8_npu_ci.md)。支持的权重和 scale 约束见
[运行时接口](vq2a8_gs32_runtime.md#来源与接口)；不会自动修改 checkpoint。

比较前后性能时固定服务器、设备、模型、CANN、图桶、显存比例、调度预算与预热策略。与 baseline 对比时也使用相同 seed 和预热策略；本页前三项已取消脚本额外预热，不能直接与旧的预热结果混比。
同时记录图捕获时间、峰值显存、吞吐及 TTFT/TPOT。
运行服务时不要将仓库 `csrc/build` 加入 `LD_LIBRARY_PATH`，其中的构建用库可能覆盖 CANN 正式库；此前临时添加过的路径应先移除。

## 1. 终端 A：精简启动 TP4 服务

下面只启动服务并保存一份日志和运行配置，不再创建版本快照目录、导出 `pip freeze`、计算额外哈希或更新软链接。
先用 `--no-enable-prefix-caching` 测前三项；测试 P90 前停止服务，将它替换为 `--enable-prefix-caching` 后重新启动。

```bash
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero

cd /home/g00872988/vllm-ascend-vq2a8 &&
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
VLLM_SERVER_DEV_MODE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" --no-dspark \
  --parallel-mode tp-ep --ep-size 4 \
  --max-model-len 136192 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --memory-fraction 0.8 --block-size 32 \
  --no-enable-prefix-caching \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record serve-tp4-runtime.json \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee serve-tp4.log
```

服务在前台运行，显示 `Application startup complete` 后再到终端 B 发请求。日志写入仓库根目录的 `serve-tp4.log`，运行配置写入 `serve-tp4-runtime.json`；再次启动会覆盖这两个文件，需要保留的现场先另存。
`--memory-fraction 0.8` 和原来的调度、图执行配置保持一致，不保证同时容纳 64 条长请求。
DSA 多流仍默认关闭，单独对照见 [decode profiling](decode_profiling.md#14-多流对照)。

### 原来那些设置分别做什么

`NAME=value python ...` 只给本次命令及其子进程设置环境变量；行末 `\` 是续行符。这些变量并非全部是推理必需项。

| 原设置 | 用途 | 本页处理 |
| --- | --- | --- |
| `set -euo pipefail` | 遇到未处理的失败、未定义变量时退出，管道中间失败也计入失败 | 不再使用，不修改交互 Shell 的选项 |
| `CACHE_MODE`、`CACHE_ARGS` | 在两种 APC 开关间选择 | 改为直接写 `--no-enable-prefix-caching` 或 `--enable-prefix-caching` |
| `RESULT_ROOT`、`SERVE_DIR`、`SERVE_LINK` | 管理记录目录和“当前服务”软链接 | 移除；不参与模型计算 |
| `git ...`、`pip freeze`、`sha256sum` | 留档代码、依赖和模型版本 | 移除额外命令；启动工具本身仍记录版本、模型配置哈希等信息 |
| `TMPDIR=/tmp`、`VLLM_RPC_BASE_PATH=/tmp` | 固定临时文件与进程间通信文件的目录 | 省略，使用系统临时目录；仅环境默认目录不合适时再指定 |
| `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3` | 指定使用的四张卡及顺序 | 保留，避免选错卡组 |
| `VLLM_USE_V2_MODEL_RUNNER=1` | 选择 MRV2 | 本仓库启动工具在未设置时默认设为 `1`，省略重复设置 |
| `VLLM_USE_BREAKABLE_CUDAGRAPH=0` | 选择非 breakable 图路径；不等于关闭 decode 图 | 当前 Ascend 平台在未设置时默认设为 `0`，省略重复设置 |
| `VLLM_WORKER_MULTIPROC_METHOD=spawn` | 选择 Worker 子进程启动方式 | 配套 vLLM CLI 在未设置时使用 `spawn`，省略重复设置 |
| `VLLM_SERVER_DEV_MODE=1` | 启用 `/reset_prefix_cache` 等开发接口 | 为 P90 清缓存保留；前三个 P0 用例自身不需要此接口 |
| `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` | 限制 CPU 线程数，保持测试线程条件 | 保留；不是 NPU 推理的硬性要求 |

省略默认变量的前提是当前环境没有把它们设为其他值。旧终端若已导出相反设置，仍需显式恢复 MRV2=`1`、breakable=`0`、多进程方式=`spawn`。
本页命令不再使用 `set -euo pipefail`；如果当前交互终端之前已经开启，执行 `set +e +u; set +o pipefail` 可撤销这些选项。
简化启动和压测流程用于减少外围操作，不能据此认定已解决 Worker 原生段错误。

## 2. 终端 B：四个独立用例

下面是四段可独立复制运行的 Bash 脚本，仍直接放在文档中，不依赖额外的总控 `.sh` 文件。
每段只修改开头的 `CONCURRENCY` 即可设置本次并发；`NUM_PROMPTS` 默认取其 4 倍，也可以直接填写固定请求数。
`SEED` 固定为 `20271142`，改变并发不会自动改变输入随机种子。执行前确认服务已就绪、没有其他压测正在运行。

前三项只调用一次官方 `vllm bench serve`：不额外发预热请求，不调用缓存重置、模型查询或 metrics 接口。
四项都设置 `--num-warmups 0 --ready-check-timeout-sec 0`，关闭官方客户端额外的预热和初始测试请求。
脚本中的括号只隔离变量；没有 `set -euo pipefail`。结果保留 `--save-detailed`，便于检查每条请求是否完整。

### 2.1 4K 输入 / 2K 输出 / P0

服务使用 `--no-enable-prefix-caching`。修改 `CONCURRENCY`，然后运行整个代码块。

```bash
(
cd /home/g00872988/vllm-ascend-vq2a8 || exit
CONCURRENCY=2
NUM_PROMPTS=$((4 * CONCURRENCY))
SEED=20271142
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_DIR="benchmark-results/batch-throughput/4k-2k-p0-c${CONCURRENCY}-$(date +%Y%m%d_%H%M%S)"

mkdir -p "$RESULT_DIR" &&
vllm bench serve \
  --backend openai --base-url http://127.0.0.1:8003 --endpoint /v1/completions \
  --model "$MODEL" --served-model-name vq2a8 \
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4 \
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-prefix-len 0 \
  --prefix-repetition-suffix-len 4096 \
  --prefix-repetition-output-len 2048 \
  --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONCURRENCY" \
  --request-rate inf --seed "$SEED" --disable-shuffle --temperature 0 --ignore-eos \
  --extra-body '{"add_special_tokens":false}' \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --save-result --save-detailed --result-dir "$RESULT_DIR" --result-filename result.json \
  2>&1 | tee "$RESULT_DIR/bench.log"
)
```

### 2.2 16K 输入 / 1K 输出 / P0

服务使用 `--no-enable-prefix-caching`。修改 `CONCURRENCY`，然后运行整个代码块。

```bash
(
cd /home/g00872988/vllm-ascend-vq2a8 || exit
CONCURRENCY=2
NUM_PROMPTS=$((4 * CONCURRENCY))
SEED=20271142
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_DIR="benchmark-results/batch-throughput/16k-1k-p0-c${CONCURRENCY}-$(date +%Y%m%d_%H%M%S)"

mkdir -p "$RESULT_DIR" &&
vllm bench serve \
  --backend openai --base-url http://127.0.0.1:8003 --endpoint /v1/completions \
  --model "$MODEL" --served-model-name vq2a8 \
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4 \
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-prefix-len 0 \
  --prefix-repetition-suffix-len 16384 \
  --prefix-repetition-output-len 1024 \
  --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONCURRENCY" \
  --request-rate inf --seed "$SEED" --disable-shuffle --temperature 0 --ignore-eos \
  --extra-body '{"add_special_tokens":false}' \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --save-result --save-detailed --result-dir "$RESULT_DIR" --result-filename result.json \
  2>&1 | tee "$RESULT_DIR/bench.log"
)
```

### 2.3 64K 输入 / 1K 输出 / P0

服务使用 `--no-enable-prefix-caching`。修改 `CONCURRENCY`，然后运行整个代码块。

```bash
(
cd /home/g00872988/vllm-ascend-vq2a8 || exit
CONCURRENCY=2
NUM_PROMPTS=$((4 * CONCURRENCY))
SEED=20271142
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_DIR="benchmark-results/batch-throughput/64k-1k-p0-c${CONCURRENCY}-$(date +%Y%m%d_%H%M%S)"

mkdir -p "$RESULT_DIR" &&
vllm bench serve \
  --backend openai --base-url http://127.0.0.1:8003 --endpoint /v1/completions \
  --model "$MODEL" --served-model-name vq2a8 \
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4 \
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-prefix-len 0 \
  --prefix-repetition-suffix-len 65536 \
  --prefix-repetition-output-len 1024 \
  --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONCURRENCY" \
  --request-rate inf --seed "$SEED" --disable-shuffle --temperature 0 --ignore-eos \
  --extra-body '{"add_special_tokens":false}' \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --save-result --save-detailed --result-dir "$RESULT_DIR" --result-filename result.json \
  2>&1 | tee "$RESULT_DIR/bench.log"
)
```

### 2.4 128K 输入 / 1K 输出 / P90

先在终端 A 停止 P0 服务，将 `--no-enable-prefix-caching` 改为 `--enable-prefix-caching` 后重新启动。
这一项保留清缓存和公共前缀预热，因为它们是 P90 用例的一部分：先生成 117964-token 公共前缀并输出 1 token，再测 131072-token 完整输入。
两次调用使用同一个 tokenizer、seed 和一个公共前缀；正式请求的后缀长度为 13108。
清缓存或预热失败时，下面的 `&&` 链会停止，不进入正式测量。预热的并发固定为 1，正式并发由 `CONCURRENCY` 控制。

```bash
(
cd /home/g00872988/vllm-ascend-vq2a8 || exit
CONCURRENCY=2
NUM_PROMPTS=$((4 * CONCURRENCY))
SEED=20271142
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
BASE_URL=http://127.0.0.1:8003
RESULT_DIR="benchmark-results/batch-throughput/128k-1k-p90-c${CONCURRENCY}-$(date +%Y%m%d_%H%M%S)"

mkdir -p "$RESULT_DIR" &&
curl --fail --silent --show-error --max-time 30 -X POST \
  "$BASE_URL/reset_prefix_cache" > "$RESULT_DIR/reset.json" &&
python -c 'import json,sys; assert json.load(open(sys.argv[1])).get("success") is True, "Cache reset failed"' \
  "$RESULT_DIR/reset.json" &&
vllm bench serve \
  --backend openai --base-url "$BASE_URL" --endpoint /v1/completions \
  --model "$MODEL" --served-model-name vq2a8 \
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4 \
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-prefix-len 117964 --prefix-repetition-suffix-len 0 \
  --prefix-repetition-output-len 1 --num-prompts 1 --max-concurrency 1 \
  --header X-data-parallel-rank=0 \
  --request-rate inf --seed "$SEED" --disable-shuffle --temperature 0 --ignore-eos \
  --extra-body '{"add_special_tokens":false}' \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --save-result --save-detailed --result-dir "$RESULT_DIR" --result-filename warmup.json &&
python -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["completed"] == 1 and r["failed"] == 0 and r["output_lens"] == [1], "Prefix warmup failed"' \
  "$RESULT_DIR/warmup.json" &&
curl --fail --silent --show-error --max-time 10 \
  "$BASE_URL/metrics" > "$RESULT_DIR/metrics-before.prom" &&
vllm bench serve \
  --backend openai --base-url "$BASE_URL" --endpoint /v1/completions \
  --model "$MODEL" --served-model-name vq2a8 \
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4 \
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-prefix-len 117964 --prefix-repetition-suffix-len 13108 \
  --prefix-repetition-output-len 1024 \
  --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONCURRENCY" \
  --request-rate inf --seed "$SEED" --disable-shuffle --temperature 0 --ignore-eos \
  --extra-body '{"add_special_tokens":false}' \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --save-result --save-detailed --result-dir "$RESULT_DIR" --result-filename result.json \
  2>&1 | tee "$RESULT_DIR/bench.log" &&
curl --fail --silent --show-error --max-time 10 \
  "$BASE_URL/metrics" > "$RESULT_DIR/metrics-after.prom"
)
```

这里约 90% 指输入的共享前缀比例，实际缓存命中率还受块对齐、分词和淘汰影响。
两份 metrics 快照均在预热之后采集，其增量才对应正式测量。仅此用例调用 metrics；前三项不采集。

## 3. 查看结果

每段脚本将结果保存到 `benchmark-results/batch-throughput/<用例>-c<并发>-<时间戳>/`，包含官方 `result.json` 和终端输出 `bench.log`。
P90 额外保存 `reset.json`、`warmup.json` 和前后 metrics 快照。不再自动汇总多个用例，也不依赖“当前服务”软链接。

**请求返回 200、进度条 100%、命令退出码 0，都不能单独证明本轮成功。** 尤其流式请求可能只有部分输出；报告性能前必须检查请求数和输出长度。
下面的检查单独执行，不参与发压。将路径及后面的请求数、输入长度、输出长度改成本轮值；示例为 C2/N8 的 4K/2K。

```bash
python - /实际结果目录/result.json 8 4096 2048 <<'PY'
import json
import sys

path, n, input_tokens, output_tokens = sys.argv[1:]
n, input_tokens, output_tokens = map(int, (n, input_tokens, output_tokens))
with open(path) as f:
    result = json.load(f)
assert result["completed"] == n and result["failed"] == 0, "Benchmark requests failed"
assert result["input_lens"] == [input_tokens] * n, "Input token mismatch"
assert result["output_lens"] == [output_tokens] * n, "Output token mismatch"
assert len(result["errors"]) == n and not any(result["errors"]), "Request errors found"
print(f'PASS: {n} requests; output TPS={result["output_throughput"]:.2f}')
PY
```

| 指标 | 统计方式 |
| --- | --- |
| 请求完整性 | `completed` 等于正式请求数，`failed` 为 0，每条输入/输出长度符合用例 |
| E2E 输出 TPS | `output_throughput`，正式输出 token 总数 / 整轮测量时间，四卡合计 |
| QPS | `request_throughput`，正式完成请求数 / 整轮测量时间 |
| 延迟 | TTFT、TPOT、ITL、E2EL 的 p50/p90/p95/p99，由官方客户端计算 |
| P90 实际缓存命中率 | 前后快照的 `Δprefix_cache_hits_total / Δprefix_cache_queries_total` |

P0 已关闭 APC；P90 的设定共享比例与实际命中率分别记录。计数尚未刷新时可稍后重新抓取末尾快照；服务退出导致快照缺失时，不计算命中率。
指标名称见 [baseline 结果说明](baseline_batch_throughput_2.md#查看结果)。`total_token_throughput` 包含命中缓存的输入，不能直接当成实际 prefill 计算量。
重复一个用例时重新执行对应脚本；每次保存新目录。提高客户端并发不改变服务端活动序列上限。
服务停止生成或报错时先保留现场；单轮吞吐不代表稳定性，也不代替精度评测。
16K 下的 TTFT/TPOT 瓶颈可使用 [16K/10 profiling](vq2a8_profiling_16k.md) 定位。
Worker 原生崩溃的取证步骤见 [原生崩溃定位](heap_crash_diagnostics.md)。

## 4. 完整融合 eager 对照与数值验证

需要隔离图捕获或回放问题时，在第 1 节启动命令中添加 `--enforce-eager`，保持模型、卡组、容量和完整 FFN 算子一致。
`serve-tp4-runtime.json` 中的 `execution.enforce_eager` 记录实际选择。第 2 节仍使用相同客户端命令；重启前另存服务日志与运行配置，区分两次实验。
该开关只改变图执行方式，仍调用完整 FFN，不再提供分阶段或 reference 服务路径。

独立数值参考仅存在于测试中：`tests/support/vq2a8_oracle.py` 定义量化和裁剪语义，
NPU 测试以解码后的权重及官方 GMM 对照完整 FFN。按 [NPU 验收指南](vq2a8_npu_ci.md)
检查真实混精专家、动态路由、图桶和整模型 eager/graph 一致性；这些检查不由吞吐压测代替。

## 5. 手动切换 DP4

完成 TP4 后停止服务，需要 DP4 时修改对应命令中的以下参数：

| 位置 | TP4 默认值 | DP4 改为 |
| --- | --- | --- |
| 服务端 `--parallel-mode` | `tp-ep` | `dp-ep` |
| 服务端 `--max-num-seqs` | 64 | 16 |
| 服务端 `--port` | 8003 | 8005 |
| 服务日志、运行配置文件名 | `serve-tp4...` | `serve-dp4...` |
| 四个客户端的 URL 端口 | 8003 | 8005 |
| 客户端 `RESULT_DIR` | 本页路径 | 另存到 `benchmark-results/batch-throughput/dp4/...` |

`--ep-size 4`、`--max-num-batched-tokens 8192`、`--max-model-len 136192` 保持不变。
DP4 为 TP1/DP4/EP4，每引擎 B16，全局活动序列上限 64；Attention 等普通层按 DP 复制，routed experts 按 EP 分片。
P0 仍关闭 APC；P90 仍开启 APC。P90 脚本当前只预热 rank 0，不能只改端口就作为 DP4 P90 测试。
DP4 P90 需要在清缓存之后、抓取 `metrics-before.prom` 之前，将预热调用及其结果检查依次对 rank 0、1、2、3 各执行一次；分别修改 `--header X-data-parallel-rank=...` 并保存不同的 `warmup-rank*.json`。
正式请求不绑定 rank；DP reset 接口返回 `success=true` 不能单独证明每个 rank 都已清空。缓存计数按 engine 分别查看，再以查询 token 数加权汇总。

如果另测每引擎 B32/B64，修改服务端 `--max-num-seqs` 并另存结果。
当前 [DP 整模型验收](vq2a8_npu_ci.md#dp-ep-整模型验收) 的边界是每引擎 B16，更大容量需在目标机验证。
