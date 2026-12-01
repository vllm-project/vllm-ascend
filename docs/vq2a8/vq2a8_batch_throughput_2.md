# 无 perm VQ2A8 混精模型：四卡吞吐测试

使用四张 950DT，模型为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`。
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
若另测与 TP4 相同的全局预算，DP4 可设为每引擎 2048，VQ2A8 和 baseline 都要同步修改并另存结果；本页客户端启动记录校验中的预算也要改为 2048。

HTTP 测试统一为以下四项，`K=1024 tokens`：

| 用例 | 总输入 | 输出 | 公共前缀 | 独立后缀 | APC |
| --- | ---: | ---: | ---: | ---: | --- |
| `4k-2k-p0` | 4096 | 2048 | 0 | 4096 | 关闭 |
| `16k-1k-p0` | 16384 | 1024 | 0 | 16384 | 关闭 |
| `64k-1k-p0` | 65536 | 1024 | 0 | 65536 | 关闭 |
| `128k-1k-p90` | 131072 | 1024 | 117964 | 13108 | 开启 |

输入由官方 `prefix_repetition` 构造，两边使用同一生成方式和 seed，并先核对 tokenizer 文件哈希。
P0 直接关闭 APC，不再用独立 `cache_salt` 模拟零命中。P90 每轮清缓存后逐 rank 预热公共前缀，再发送完整输入。
117964 / 131072 约为 89.9994%，实际命中率仍受压缩缓存对齐和淘汰影响，从 `/metrics` 统计。

每档默认跑 1 次，正式请求数为 `4×并发`；预热单独执行，不计入吞吐。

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

比较前后性能时固定服务器、设备、模型、CANN、图桶、显存比例与调度预算，预热后测量。
同时记录图捕获时间、峰值显存、吞吐及 TTFT/TPOT。

## 1. 终端 A：启动 TP4 服务

先用 `CACHE_MODE=off` 测前三项，完成后停止服务，改为 `CACHE_MODE=on` 测 P90。
默认物理卡 `0,1,2,3`，与 baseline 使用同一组设备，顺序测试。
下面整个括号块在子 Shell 中运行，`set -euo pipefail` 只对该块生效，不改变当前交互终端的 Shell 选项。

```bash
(
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8
CACHE_MODE=off
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_ROOT="$PWD/benchmark-results/batch-throughput"
SERVE_DIR="$RESULT_ROOT/serve-native-tp4-$CACHE_MODE-$(date +%Y%m%d_%H%M%S)"
SERVE_LINK="$RESULT_ROOT/current-native-tp4-8003"
case "$CACHE_MODE" in
  off) CACHE_ARGS=(--no-enable-prefix-caching) ;;
  on) CACHE_ARGS=(--enable-prefix-caching) ;;
  *) echo 'CACHE_MODE 必须是 off 或 on' >&2; exit 1 ;;
esac
mkdir -p "$RESULT_ROOT"
mkdir "$SERVE_DIR"
git rev-parse HEAD > "$SERVE_DIR/commit.txt"
git status --short > "$SERVE_DIR/worktree.txt"
python -m pip freeze > "$SERVE_DIR/packages.txt"
sha256sum "$MODEL/config.json" "$MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256"
ln -sfnT "$SERVE_DIR" "$SERVE_LINK"

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_SERVER_DEV_MODE=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" --no-dspark \
  --parallel-mode tp-ep --ep-size 4 \
  --max-model-len 136192 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --memory-fraction 0.8 \
  --block-size 32 "${CACHE_ARGS[@]}" \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$SERVE_DIR/serve.log"
)
```

`--memory-fraction 0.8` 按每卡总内存规划模型执行预算，扣除非 KV 开销后分配 KV。它不保证同时容纳 64 条长请求，先跑 C1 再提高并发。
当前恢复测试固定使用 0.8；这不是内存故障已经修复的结论。
服务每次启动都更新 `SERVE_LINK`。客户端将链接解析为固定目录，保存该轮配置和算子哈希；扫描期间不要重启服务或更换模型。
DSA 多流默认关闭。单独验证时可添加 `--dsa-overlap`，仅用于 MRV2、TP/DP1、无 DSpark，并先完成 [NPU 对照](decode_profiling.md#14-多流对照)。

## 2. 终端 B：选择并发测试

服务启动并显示 `Application startup complete` 后，在同一 Python/CANN 环境的另一个 Bash 终端执行客户端命令。
以下命令使用 TP4 服务 `http://127.0.0.1:8003`，服务名为 `vq2a8`。
客户端脚本会读取第 1 节生成的服务启动记录，校验模型、并行配置和缓存开关；只启动服务但没有对应记录时不能直接运行该脚本。

### 2.1 逐项测试：并发 2、8 个正式请求、重复 1 次

以下四条命令每次只选择一个用例，按需复制其中一条。`NUM_PROMPTS=8` 不包含脚本额外发送的 1 条预热请求。
前三项要求服务端 `CACHE_MODE=off`。

**4K 输入 / 2K 输出 / 无公共前缀：**

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc0 CONCURRENCIES=2 NUM_PROMPTS=8 REPEATS=1 \
BASE_URL=http://127.0.0.1:8003 MODEL_NAME=vq2a8 \
bash ./run_official_vq2a8_throughput.sh --cases 4k-2k-p0
```

**16K 输入 / 1K 输出 / 无公共前缀：**

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc0 CONCURRENCIES=2 NUM_PROMPTS=8 REPEATS=1 \
BASE_URL=http://127.0.0.1:8003 MODEL_NAME=vq2a8 \
bash ./run_official_vq2a8_throughput.sh --cases 16k-1k-p0
```

**64K 输入 / 1K 输出 / 无公共前缀：**

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc0 CONCURRENCIES=2 NUM_PROMPTS=8 REPEATS=1 \
BASE_URL=http://127.0.0.1:8003 MODEL_NAME=vq2a8 \
bash ./run_official_vq2a8_throughput.sh --cases 64k-1k-p0
```

**128K 输入 / 1K 输出 / 约 90% 公共前缀：**

先停止 PC0 服务，按第 1 节重新执行启动命令，将 `CACHE_MODE=off` 改为 `CACHE_MODE=on`。
确认新服务启动完成后，再执行：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc90 CONCURRENCIES=2 NUM_PROMPTS=8 REPEATS=1 \
BASE_URL=http://127.0.0.1:8003 MODEL_NAME=vq2a8 \
bash ./run_official_vq2a8_throughput.sh --cases 128k-1k-p90
```

P90 正式请求由 `117964` 个公共前缀 tokens 和 `13108` 个后缀 tokens 组成。
脚本清缓存后只预热公共前缀，再发 8 个完整请求；实际缓存命中率从 metrics 差值统计。

单项测试之间若保持同一个服务进程，图和内存池仍会复用；单独调用客户端脚本不等于重启服务。
排查挂起时记录服务是否重启，并先确认前一轮已经结束。服务已无生成进展时，先保留现场和日志，不再追加下一轮请求。

### 2.2 连续测试多个用例或并发

服务端保持 `CACHE_MODE=off`。依次测试 4K、16K、64K，每项并发 2、8 个正式请求、重复 1 次，共 3 个测试点：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc0 CONCURRENCIES=2 NUM_PROMPTS=8 REPEATS=1 \
BASE_URL=http://127.0.0.1:8003 MODEL_NAME=vq2a8 \
bash ./run_official_vq2a8_throughput.sh \
  --cases 4k-2k-p0 16k-1k-p0 64k-1k-p0
```

扫描并发 1、2、4，三个 PC0 用例各测 3 档，共 9 个测试点。
每档请求数分别为 4、8、16；使用 `env -u NUM_PROMPTS` 清除可能继承的固定请求数，让脚本按 `4×并发` 计算：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
env -u NUM_PROMPTS GROUP=pc0 CONCURRENCIES="1 2 4" REPEATS=1 \
  BASE_URL=http://127.0.0.1:8003 MODEL_NAME=vq2a8 \
  bash ./run_official_vq2a8_throughput.sh \
    --cases 4k-2k-p0 16k-1k-p0 64k-1k-p0
```

`--cases` 按填写顺序执行，每个用例内再依次执行所选并发和重复轮次。
`CONCURRENCIES` 可以跳档，例如 `"2 8 16"`；省略时默认测 `1 2 4 8 16 32 64`。
省略 `--cases` 时，PC0 测 4K、16K、64K，PC90 测 128K/P90；用例必须属于所选 `GROUP`，不能重复。
显式设置 `NUM_PROMPTS` 会让所有并发档位使用同一个请求数。客户端并发是请求上限，不等于每步实际 decode batch。
每次脚本调用创建独立的时间戳结果目录；`summary.json` 按所选用例、并发和轮次计算总测试点数，并在每点完成后更新。

首次只验证一条短请求时，可以执行下面的 4K 用例。它只做连通性和执行检查，不用于报告吞吐：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc0 CONCURRENCIES=1 NUM_PROMPTS=1 REPEATS=1 \
BASE_URL=http://127.0.0.1:8003 MODEL_NAME=vq2a8 \
bash ./run_official_vq2a8_throughput.sh --cases 4k-2k-p0
```

脚本每轮先清缓存，再逐 rank 预热，最后发正式请求。P0 预热完整输入，但 APC 已关闭。
服务设置 `VLLM_SERVER_DEV_MODE=1` 以开放 `/reset_prefix_cache`，并绑定本机地址。压测期间暂停其他流量，等上一轮结束后再清缓存。
DP reset 会广播到各引擎，但 API 返回值不能证明每个 rank 都已清空；脚本检查 `success=true`，并按用例、并发和轮次更换种子。
恢复测试的完整启动、执行和单文件结果提取见 [1.md](1.md)。

### 2.3 直接运行官方客户端：64K/1K、并发 2

需要逐项核对客户端参数时，可在 `CACHE_MODE=off` 的 TP4 服务上直接执行下面的完整命令块。
它与脚本的 `64k-1k-p0`、C2、N8、R1 使用相同的长度和 seed：先清缓存，再发送 1 条 64K 输入、1 token 输出的预热请求，最后发送 8 条正式请求。
预热和正式测试分别保存日志；本块使用独立的 `manual` 目录，不覆盖脚本结果。

```bash
(
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
BENCH_DIR="$PWD/benchmark-results/batch-throughput/manual/64k-1k-p0_c2_r1-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BENCH_DIR"
printf 'Results: %s\n' "$BENCH_DIR"

curl --fail --silent --show-error http://127.0.0.1:8003/health
curl --fail --silent --show-error -X POST \
  http://127.0.0.1:8003/reset_prefix_cache > "$BENCH_DIR/reset.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1])).get("success") is True, "Cache reset failed"' \
  "$BENCH_DIR/reset.json"

# 预热：完整 64K 输入，只生成 1 token；不计入正式吞吐。
vllm bench serve \
  --backend openai --base-url http://127.0.0.1:8003 \
  --endpoint /v1/completions \
  --model "$MODEL" --served-model-name vq2a8 \
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4 \
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-prefix-len 0 \
  --prefix-repetition-suffix-len 65536 \
  --prefix-repetition-output-len 1 \
  --num-prompts 1 --max-concurrency 1 --request-rate inf \
  --seed 20291142 --disable-shuffle --temperature 0 --ignore-eos \
  --extra-body '{"add_special_tokens":false}' \
  --header 'X-data-parallel-rank=0' \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --save-result --save-detailed \
  --result-dir "$BENCH_DIR" --result-filename warm-rank0.json \
  2>&1 | tee "$BENCH_DIR/warm-rank0.log"
python -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["completed"] == 1 and x["failed"] == 0, "Warmup failed"' \
  "$BENCH_DIR/warm-rank0.json"

curl --fail --silent --show-error http://127.0.0.1:8003/metrics > "$BENCH_DIR/metrics-before.prom"

# 正式测试：8 条请求，每条输入 65536、输出 1024 tokens，客户端并发上限为 2。
vllm bench serve \
  --backend openai --base-url http://127.0.0.1:8003 \
  --endpoint /v1/completions \
  --model "$MODEL" --served-model-name vq2a8 \
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4 \
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1 \
  --prefix-repetition-prefix-len 0 \
  --prefix-repetition-suffix-len 65536 \
  --prefix-repetition-output-len 1024 \
  --num-prompts 8 --max-concurrency 2 --request-rate inf \
  --seed 20291142 --disable-shuffle --temperature 0 --ignore-eos \
  --extra-body '{"add_special_tokens":false}' \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
  --save-result --save-detailed \
  --result-dir "$BENCH_DIR" --result-filename result.json \
  --metadata mode=tp4 ep=4 case=64k-1k-p0 concurrency=2 repeat=1 seed=20291142 \
  2>&1 | tee "$BENCH_DIR/bench.log"

if ! curl --fail --silent --show-error http://127.0.0.1:8003/metrics > "$BENCH_DIR/metrics-after.prom"; then
  printf 'Final metrics unavailable; inspect %s/bench.log\n' "$BENCH_DIR" >&2
fi
python -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["completed"] == 8 and x["failed"] == 0, "Benchmark requests failed"' \
  "$BENCH_DIR/result.json"
)
```

直接调用官方 CLI 不自动生成仓库 `summary.json`，也不执行客户端脚本的服务身份和逐条 token 长度校验。
上面的检查只确认预热、正式请求的成功和失败数量；正式性能汇总使用第 2.1、2.2 节的脚本命令。
客户端退出码为 0 或进度条达到 100% 都不能单独证明请求全部成功，仍须检查 `completed`、`failed` 和错误详情。

## 3. 结果

需要定位 16K 输入下的 TTFT/TPOT 瓶颈时，使用 [16K/10 profiling 脚本](vq2a8_profiling_16k.md)，先记录未采集的参考值，再采集 CPU/NPU 时间线。
遇到 `corrupted size vs. prev_size` 或 Worker `-6` 退出时，按[原生崩溃定位](heap_crash_diagnostics.md)记录阶段、块表边界和各 rank 回溯。

脚本启动时在本次时间戳目录创建 `summary.json`，并打印完整路径。每完成一个“用例 × 并发 × 轮次”且校验通过，就立即更新一次，不等待后续用例。
例如默认 TP4、PC0 的文件位于 `benchmark-results/batch-throughput/tp4/pc0/<时间戳>/summary.json`。

汇总记录模型名称和路径、并行模式、缓存分组，以及每个测试点的输入输出长度、请求数、seed、输出 TPS、QPS、耗时和延迟统计。
`completed_points` / `expected_points` 表示完成进度，`runs` 保存各点结果及对应 `result.json` 的相对路径，延迟字段以毫秒为单位。
默认 PC0 为 21 点，PC90 为 7 点；全部正式测试点通过后 `complete` 才变为 `true`。
失败或正常信号中断时，已完成结果仍保留，`complete=false`。VQ2A8 脚本还会把失败点写入 `runs`，
标为 `status=failed`，记录 `failure.stage`、退出码和服务/客户端日志位置；失败点不填 TPS 等性能指标。
`completed_points` 只计成功点，`failed_points` 计失败点；测试前的连接或配置失败记录在顶层 `failure`。
强制 `kill -9` 或掉电无法执行退出处理，汇总保留最后一次已发布状态。写入使用临时文件替换，读取时不会看到只写了一半的 JSON。
PC0、PC90 及不同启动次数分别汇总；不跨用例平均 TPS，也不把预热算入结果。

每轮目录保存 `result.json`、`bench.log`、各 rank 预热日志，以及 `metrics-before.prom`、`metrics-after.prom`。
脚本检查成功请求数、失败数和每条输入输出长度，失败时停止，保留日志。默认一轮，直接记录该轮数值；出现异常时单独重跑。

| 指标 | 统计方式 |
| --- | --- |
| E2E 输出 TPS | `output_throughput`，正式输出 token 总数 / 整轮测量时间，四卡合计 |
| QPS | `request_throughput`，正式完成请求数 / 整轮测量时间 |
| 延迟 | TTFT、TPOT、ITL、E2EL 的 p50/p90/p95/p99，由官方客户端计算 |
| 实际缓存命中率 | 前后快照的 `Δprefix_cache_hits_total / Δprefix_cache_queries_total` |

DP4 的缓存计数按 engine 分别查看，再以查询 token 数加权汇总。PC0 查询数为 0 时记为关闭；P90 同时记录设定的共享比例和实际命中率。
末尾快照需覆盖本轮统计；计数尚未刷新时稍后重新抓取。指标完整名称和刷新说明见 [baseline 结果说明](baseline_batch_throughput_2.md#查看结果)。
`total_token_throughput` 包含命中缓存的输入，不能直接当成实际 prefill 计算量。

根目录还保存 `models.json`、软件版本、代码版本、tokenizer 文件哈希及本轮 `service-runtime.json`。
客户端复用启动记录校验，检查模型 root、并行配置、缓存开关、上下文和调度预算；记录只证明启动配置和产物身份，实际内核执行仍由服务日志及 NPU 验收确认。
`summary.json` 由客户端脚本调用仓库汇总工具增量生成，指标取自官方客户端的每轮 JSON。缓存命中率仍由 Prometheus 快照计算，不生成旧脚本的 `summary.csv`、`actual_prefix_cache_ratio` 或每 0.5 秒的队列采样。

先比较同用例、同并发，再报告各自测得的峰值。
如需按时延筛选结果，两边使用相同阈值和同一统计方式。单轮结果不代表跨轮稳定性，吞吐测试也不代替精度评测。

## 4. 完整融合 eager 对照与数值验证

需要隔离图捕获或回放问题时，在第 1 节启动命令中添加 `--enforce-eager`，
保持模型、卡组、容量和完整 FFN 算子一致，重新创建本轮服务记录及结果目录。
客户端 `RUN_DIR` 中的 `tp4` 改为 `tp4-eager`；服务记录中 `execution.enforce_eager` 会记录实际选择。
该开关只改变图执行方式，仍调用完整 FFN，不再提供分阶段或 reference 服务路径。

独立数值参考仅存在于测试中：`tests/support/vq2a8_oracle.py` 定义量化和裁剪语义，
NPU 测试以解码后的权重及官方 GMM 对照完整 FFN。按 [NPU 验收指南](vq2a8_npu_ci.md)
检查真实混精专家、动态路由、图桶和整模型 eager/graph 一致性；这些检查不由吞吐压测代替。

## 5. 手动切换 DP4

完成 TP4 后停止服务，需要 DP4 时修改第 1 节启动命令和 [客户端脚本](../../run_official_vq2a8_throughput.sh)：

| 位置 | TP4 默认值 | DP4 改为 |
| --- | --- | --- |
| 服务端 `--parallel-mode` | `tp-ep` | `dp-ep` |
| 服务端 `--max-num-seqs` | 64 | 16 |
| 服务端 `--port`、客户端 `PORT` | 8003 | 8005 |
| 客户端 `RANKS` | `(0)` | `(0 1 2 3)` |
| 客户端汇总初始化参数 | `--mode tp4` | `--mode dp4` |
| 两端路径、`SERVE_LINK`、客户端 `mode=tp4` 标签 | `tp4` / `8003` | `dp4` / `8005` |

`--ep-size 4`、`--max-num-batched-tokens 8192`、`--max-model-len 136192` 保持不变。
DP4 为 TP1/DP4/EP4，每引擎 B16，全局活动序列上限 64；Attention 等普通层按 DP 复制，routed experts 按 EP 分片。
`GROUP=pc0`、`GROUP=pc90` 仍分别匹配服务的 `CACHE_MODE=off`、`on`，切换缓存开关需要重启服务。

如果另测每引擎 B32/B64，将服务端 `--max-num-seqs` 和客户端启动记录校验中的对应期望值一起修改，再提高 `CONCURRENCIES`，另存结果。
当前 [DP 整模型验收](vq2a8_npu_ci.md#dp-ep-整模型验收) 的边界是每引擎 B16，更大容量需在目标机验证。保持本页 8K token 预算起步；只提高客户端并发不会扩大服务的活动序列上限。
