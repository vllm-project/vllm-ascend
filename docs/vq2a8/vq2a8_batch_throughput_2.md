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
运行服务时不要将仓库 `csrc/build` 加入 `LD_LIBRARY_PATH`，其中的构建用库可能覆盖 CANN 正式库；此前临时添加过的路径应先移除。

## 1. 终端 A：启动 TP4 服务

先用 `CACHE_MODE=off` 测前三项，完成后停止服务，改为 `CACHE_MODE=on` 测 P90。
默认物理卡 `0,1,2,3`，与 baseline 使用同一组设备，顺序测试。
下面整个括号块在子 Shell 中运行，`set -euo pipefail` 只对该块生效，不改变当前交互终端的 Shell 选项。
如果当前交互终端此前开启了 `set -e`，先在该终端执行 `set +e`，避免子命令失败导致终端退出。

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
服务每次启动都更新 `SERVE_LINK`，目录中保存 `serve.log`、`service-runtime.json`、代码版本和依赖版本。每轮测试记录对应的服务目录；测试过程中不要重启服务或更换模型。
DSA 多流默认关闭。单独验证时可添加 `--dsa-overlap`，仅用于 MRV2、TP/DP1、无 DSpark，并先完成 [NPU 对照](decode_profiling.md#14-多流对照)。

## 2. 终端 B：直接运行官方客户端

服务显示 `Application startup complete` 后，在同一 Python/CANN 环境的另一个 Bash 终端执行下面的完整命令块。
每次只测一个用例和一个并发档位，直接调用 `vllm bench serve`，无需额外的压测 Shell 脚本。
修改块开头的 `CASE`、`C` 即可；默认 `C=2`、`N=8`，另有 1 条预热请求，不计入正式吞吐。

| 要测的负载 | `CASE` 设置 | 终端 A 的 `CACHE_MODE` |
| --- | --- | --- |
| 4K 输入 / 2K 输出 | `CASE=4k-2k-p0` | `off` |
| 16K 输入 / 1K 输出 | `CASE=16k-1k-p0` | `off` |
| 64K 输入 / 1K 输出 | `CASE=64k-1k-p0` | `off` |
| 128K 输入 / 1K 输出 / 90% 公共前缀 | `CASE=128k-1k-p90` | `on` |

P90 需要先停止 PC0 服务，按第 1 节把 `CACHE_MODE` 改为 `on` 后重新启动。
客户端不会自动切换服务配置；执行前核对服务使用的模型、缓存开关和端口。
确认上一轮请求已经结束、没有其他压测流量后再清缓存。

```bash
(
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8

# 每次修改这里，运行一个测试点。
CASE=4k-2k-p0
C=2
N=$((4 * C))
REPEAT=1
MODE=tp4
PORT=8003
RANKS=(0)
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
BASE_URL="http://127.0.0.1:$PORT"

case "$CASE" in
  4k-2k-p0)     INPUT=4096;   OUTPUT=2048; PREFIX=0;      CASE_ID=1 ;;
  16k-1k-p0)    INPUT=16384;  OUTPUT=1024; PREFIX=0;      CASE_ID=2 ;;
  64k-1k-p0)    INPUT=65536;  OUTPUT=1024; PREFIX=0;      CASE_ID=3 ;;
  128k-1k-p90)  INPUT=131072; OUTPUT=1024; PREFIX=117964; CASE_ID=4 ;;
  *) printf 'Unknown case: %s\n' "$CASE" >&2; exit 1 ;;
esac
SUFFIX=$((INPUT - PREFIX))
SEED=$((20261121 + CASE_ID * 10000 + C * 10 + REPEAT))
BENCH_DIR="$PWD/benchmark-results/batch-throughput/manual/$MODE/${CASE}_c${C}_r${REPEAT}-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname "$BENCH_DIR")"
mkdir "$BENCH_DIR"
printf 'Results: %s\n' "$BENCH_DIR"
readlink -f "$PWD/benchmark-results/batch-throughput/current-native-$MODE-$PORT" > "$BENCH_DIR/service-dir.txt"

curl --fail --silent --show-error --max-time 10 "$BASE_URL/health"
curl --fail --silent --show-error --max-time 10 "$BASE_URL/v1/models" > "$BENCH_DIR/models.json"
curl --fail --silent --show-error --max-time 30 -X POST \
  "$BASE_URL/reset_prefix_cache" > "$BENCH_DIR/reset.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1])).get("success") is True, "Cache reset failed"' \
  "$BENCH_DIR/reset.json"

# 预热与正式测试共用的官方 CLI 参数。
COMMON=(
  --backend openai --base-url "$BASE_URL" --endpoint /v1/completions
  --model "$MODEL" --served-model-name vq2a8
  --tokenizer "$MODEL" --tokenizer-mode deepseek_v4
  --dataset-name prefix_repetition --prefix-repetition-num-prefixes 1
  --seed "$SEED" --disable-shuffle --temperature 0 --ignore-eos
  --extra-body '{"add_special_tokens":false}'
  --request-rate inf --num-warmups 0 --ready-check-timeout-sec 0
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99
  --save-result --save-detailed --result-dir "$BENCH_DIR"
)

# P0 预热完整输入；P90 只预热公共前缀。每个 DP rank 生成 1 token。
WARM_SUFFIX=0
if (( PREFIX == 0 )); then WARM_SUFFIX=$INPUT; fi
for RANK in "${RANKS[@]}"; do
  vllm bench serve "${COMMON[@]}" \
    --header "X-data-parallel-rank=$RANK" \
    --prefix-repetition-prefix-len "$PREFIX" \
    --prefix-repetition-suffix-len "$WARM_SUFFIX" \
    --prefix-repetition-output-len 1 \
    --num-prompts 1 --max-concurrency 1 \
    --result-filename "warm-rank${RANK}.json" \
    2>&1 | tee "$BENCH_DIR/warm-rank${RANK}.log"
  python -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["completed"] == 1 and x["failed"] == 0, "Warmup failed"' \
    "$BENCH_DIR/warm-rank${RANK}.json"
done

curl --fail --silent --show-error --max-time 10 "$BASE_URL/metrics" > "$BENCH_DIR/metrics-before.prom"

# 正式测试不传 rank header，让服务按默认策略分配请求。
vllm bench serve "${COMMON[@]}" \
  --prefix-repetition-prefix-len "$PREFIX" \
  --prefix-repetition-suffix-len "$SUFFIX" \
  --prefix-repetition-output-len "$OUTPUT" \
  --num-prompts "$N" --max-concurrency "$C" \
  --result-filename result.json \
  --metadata "mode=$MODE" ep=4 "case=$CASE" "concurrency=$C" "repeat=$REPEAT" "seed=$SEED" \
  2>&1 | tee "$BENCH_DIR/bench.log"

if ! curl --fail --silent --show-error --max-time 10 "$BASE_URL/metrics" > "$BENCH_DIR/metrics-after.prom"; then
  printf 'Final metrics unavailable; inspect %s/bench.log\n' "$BENCH_DIR" >&2
fi
python - "$BENCH_DIR/result.json" "$N" "$INPUT" "$OUTPUT" <<'PY'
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
print(f'PASS: {n} requests; output TPS={result["output_throughput"]:.2f}; result={path}')
PY
)
```

例如测试 64K/1K、并发 2、8 个正式请求，将开头改为 `CASE=64k-1k-p0`、`C=2`，其余保持不变。
测试 16K 时改为 `CASE=16k-1k-p0`。扫描并发 1、2、4 时，依次修改 `C=1`、`C=2`、`C=4` 并重新执行完整命令块，请求数自动变为 4、8、16。
需要重复同一点时把 `REPEAT` 改为 2、3；该值只标记本轮并改变 seed，不会自动循环。连通性检查可临时把 `C=1`、`N=1`，不用于报告吞吐。

P90 正式请求由 117964 个公共前缀 tokens 和 13108 个后缀 tokens 组成。
预热和正式测试使用相同 seed，前后 metrics 快照均不包含预热阶段的增量。
`--num-warmups 0`、`--ready-check-timeout-sec 0` 用于关闭客户端额外的预热和初始测试请求，预热由上面的独立命令完成。

每次执行会打印独立的结果目录。客户端退出码为 0 或进度条达到 100% 都不能单独证明请求全部成功，最后的 Python 检查必须通过。
这些命令不自动生成跨用例 `summary.json`，直接保留官方 `result.json`。
单独执行客户端也不会清空服务的图或内存池；若服务停止生成或报错，先保留现场和日志，再决定是否重启，不继续追加下一轮请求。

## 3. 查看结果

终端 B 打印的 `Results: ...` 是本轮目录，例如 `benchmark-results/batch-throughput/manual/tp4/64k-1k-p0_c2_r1-<时间戳>`。
每轮保存正式 `result.json`、`bench.log`、各 rank 预热结果和日志、`metrics-before.prom`、`metrics-after.prom`。
`service-dir.txt` 记录对应的服务目录，结合其中的 `serve.log` 和 `service-runtime.json` 检查服务配置；客户端仅保存路径，不自动核验服务身份。

| 指标 | 统计方式 |
| --- | --- |
| 请求完整性 | `completed` 等于 N，`failed` 为 0，每条输入/输出长度符合用例 |
| E2E 输出 TPS | `output_throughput`，正式输出 token 总数 / 整轮测量时间，四卡合计 |
| QPS | `request_throughput`，正式完成请求数 / 整轮测量时间 |
| 延迟 | TTFT、TPOT、ITL、E2EL 的 p50/p90/p95/p99，由官方客户端计算 |
| 实际缓存命中率 | 前后快照的 `Δprefix_cache_hits_total / Δprefix_cache_queries_total` |

只报告通过检查的完整测试点；例如 8 条请求只有 4 条成功时，保存错误日志，不能把该轮 TPS 当成成功结果。
DP4 的缓存计数按 engine 分别查看，再以查询 token 数加权汇总。PC0 查询数为 0 时记为关闭；P90 同时记录设定的共享比例和实际命中率。
末尾快照需覆盖本轮统计，计数尚未刷新时稍后重新抓取；若服务已退出导致快照缺失，不计算命中率。
指标完整名称和刷新说明见 [baseline 结果说明](baseline_batch_throughput_2.md#查看结果)。
`total_token_throughput` 包含命中缓存的输入，不能直接当成实际 prefill 计算量。

先比较同用例、同并发，再报告各自测得的峰值。单轮结果不代表跨轮稳定性，吞吐测试也不代替精度评测。
16K 下的 TTFT/TPOT 瓶颈可使用 [16K/10 profiling](vq2a8_profiling_16k.md) 定位。
遇到 `corrupted size vs. prev_size` 或 Worker `-6` 退出时，按[原生崩溃定位](heap_crash_diagnostics.md)保存现场；其他恢复步骤见 [1.md](1.md)。

## 4. 完整融合 eager 对照与数值验证

需要隔离图捕获或回放问题时，在第 1 节启动命令中添加 `--enforce-eager`，保持模型、卡组、容量和完整 FFN 算子一致。
服务记录中的 `execution.enforce_eager` 会记录实际选择。第 2 节仍使用相同客户端命令；每次执行生成新目录，通过 `service-dir.txt` 区分对应的服务启动记录。
该开关只改变图执行方式，仍调用完整 FFN，不再提供分阶段或 reference 服务路径。

独立数值参考仅存在于测试中：`tests/support/vq2a8_oracle.py` 定义量化和裁剪语义，
NPU 测试以解码后的权重及官方 GMM 对照完整 FFN。按 [NPU 验收指南](vq2a8_npu_ci.md)
检查真实混精专家、动态路由、图桶和整模型 eager/graph 一致性；这些检查不由吞吐压测代替。

## 5. 手动切换 DP4

完成 TP4 后停止服务，需要 DP4 时修改第 1、2 节命令块中的以下参数：

| 位置 | TP4 默认值 | DP4 改为 |
| --- | --- | --- |
| 服务端 `--parallel-mode` | `tp-ep` | `dp-ep` |
| 服务端 `--max-num-seqs` | 64 | 16 |
| 服务端 `--port` | 8003 | 8005 |
| 服务端 `SERVE_DIR` 中的模式名 | `serve-native-tp4-...` | `serve-native-dp4-...` |
| 服务端 `SERVE_LINK` 末级目录名 | `current-native-tp4-8003` | `current-native-dp4-8005` |
| 客户端 `MODE`、`PORT` | `tp4`、8003 | `dp4`、8005 |
| 客户端 `RANKS` | `(0)` | `(0 1 2 3)` |

`--ep-size 4`、`--max-num-batched-tokens 8192`、`--max-model-len 136192` 保持不变。
DP4 为 TP1/DP4/EP4，每引擎 B16，全局活动序列上限 64；Attention 等普通层按 DP 复制，routed experts 按 EP 分片。
P0 用例仍要求服务 `CACHE_MODE=off`，P90 要求 `CACHE_MODE=on`；切换缓存开关需要重启服务。
预热命令通过 header 逐 DP rank 执行，正式请求不绑定 rank；DP reset 接口返回 `success=true` 不能单独证明每个 rank 都已清空。

如果另测每引擎 B32/B64，修改服务端 `--max-num-seqs` 并另存结果。
当前 [DP 整模型验收](vq2a8_npu_ci.md#dp-ep-整模型验收) 的边界是每引擎 B16，更大容量需在目标机验证。
只提高客户端并发不会扩大服务的活动序列上限。
