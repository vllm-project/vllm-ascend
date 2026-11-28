# 无 perm VQ2A8 混精模型：四卡吞吐测试

使用四张 950DT，模型为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`。
所有命令在 `/home/g00872988/vllm-ascend-vq2a8` 下使用 Bash 执行。服务端使用当前分支的 `tools/serve_vq2a8.py` 和配套 GS32 构建产物，客户端使用官方 vLLM v0.30.0 `vllm bench serve`。
原始权重的命令见 [baseline 吞吐测试](baseline_batch_throughput_2.md)。两边使用相同版本的压测客户端。

默认 TP4+EP4，需要 DP4 时按第 5 节手动修改。两种权重都先关闭 DSpark，使用 MRV2 和 decode 图。
本页 VQ2A8 命令沿用同步调度、关闭共享专家多流的测试配置；baseline 仍有不同的运行配置，比较时记录实际 KV/indexer dtype、图桶和线程配置。

| 参数 | TP4 / DP1 / EP4 | TP1 / DP4 / EP4 |
| --- | --- | --- |
| 每引擎活动序列上限 | 64 | 16，合计 64 |
| 每引擎 token 预算 | 16384 | 16384，合计上限 65536 |
| 总上下文上限 | 136192 | 136192 |
| 设备内存预算 | 每卡 0.9 | 每卡 0.9 |
| KV block size | 32 | 32 |

DP 每引擎序列数较少，不代表 prefill 需要的 token 预算也同比减少。本次统一每引擎 16384；它是每步上限，实际处理量取决于请求和调度。
若另测与 TP4 相同的全局预算，DP4 可设为每引擎 4096，VQ2A8 和 baseline 都要同步修改并另存结果；本页客户端启动记录校验中的预算也要改为 4096。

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

每档默认跑 1 次，正式请求数为 `max(128, 8×并发)`；预热单独执行，不计入吞吐。

| 并发 C | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式请求数 | 128 | 128 | 128 | 128 | 128 | 256 | 512 |

本页 HTTP 测试统计端到端输出 TPS，包含排队、prefill、decode 和响应交付。只测 decode 时使用[第 0.1 节](#01-只测-decode-tps)，两种 TPS 分开记录。
旧的 `run_vq2a8_long_context_throughput.py` 保留用于历史五用例复测，本页主对照不再调用它。

模型需符合[导出规范](vq2_mixed_gs32_export_spec_20261112.md)。只接受自然输入列顺序，旧 `.perm` 张量会被拒绝。
已有完整 `scale13zero` 副本时无需重复 [scale repack](../../tools/repack_vq2a8_scales.py)；该步骤只清零 routed `out_dim_scale` 的低 13 位，不修改其他权重。
首次使用新权重先执行 [EP4/B64 验收](vq2a8_npu_ci.md#新-repack-权重四卡验收)。本次长上下文和 16K 调度预算仍需在目标 NPU 验证。

## 0. 构建标准 ACLNN 算子

在已准备好运行及构建依赖、匹配当前硬件的 CANN、Torch/TorchNPU、vLLM 环境中，从仓库根目录构建：

```bash
python -m pip install -e . --no-build-isolation --no-deps -v
```

完整 FFN 通过 `_C_ascend` 扩展调用自定义 ACLNN 包，无需指定 GS32 `.o/.so` 路径。
`--no-deps` 保留既有 Python 依赖；算子实现小改可按[增量构建说明](vq2a8_gs32_runtime.md#小改后如何重建)只重建 ACLNN 包。
首次迁移必须重建，并先通过 [NPU 验收](vq2a8_npu_ci.md)。支持的权重和 scale 约束见
[运行时接口](vq2a8_gs32_runtime.md#来源与接口)；不会自动修改 checkpoint。

比较前后性能时固定服务器、设备、模型、CANN、图桶、显存比例与调度预算，预热后测量。
同时记录图捕获时间、峰值显存、吞吐及 TTFT/TPOT。

## 0.1 只测 decode TPS

先停止占用所选设备的推理服务，再从仓库根目录执行。此模式自行加载模型，不需要启动 HTTP 服务。
复用 decode profiling 工具的真实模型入口，但 `--mode throughput` **不开启 profiler**。

```bash
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
python -m tools.profile_vq2a8_decode \
  --mode throughput --variant vq2a8 --model "$MODEL" \
  --devices 0,1,2,3 \
  --batch-size 64 --input-tokens 1024 \
  --warmup-decode-steps 8 --decode-steps 128 --repeats 1 \
  --max-num-seqs 64 --max-num-batched-tokens 16384 \
  --max-model-len 136192 --memory-fraction 0.9 \
  --output-dir "$PWD/benchmark-results/decode-throughput/$(date +%Y%m%d_%H%M%S)-vq2a8-tp4-b64"
```

每轮先让整批请求完成 prefill，并让每条请求至少预热 8 个 decode 步，然后计时连续 128 个 decode 步。
正式计时开始前同步所有 worker；结束时等待所有 worker 完成。

`decode TPS = 正式窗口内整批请求新增的输出 token 总数 / 正式 decode 耗时（秒）`。
以上 B64 命令每轮计入 `64 × 128 = 8192` 个 token；首 token、prefill 和预热产生的 token 都不计入，TP4 不乘以 4。
加载、图捕获、prefill、预热和初始同步不计时；调度及其校验、模型执行、通信、采样和末尾同步 RPC 计时。
这是完整引擎 decode 吞吐，包含 host 开销，不能解释为纯 kernel 时间或 HTTP 服务吞吐。

- `--batch-size` 是每步实际 batch，支持 1～64；`--devices` 支持 1/2/4/8 卡，TP=EP、DP1。
- `--input-tokens` 设置起始输入长度；decode 过程中 KV 长度持续增长。分块 prefill 会使不同请求的预热后位置略有差异，逐请求位置写入结果。
- `--decode-steps` 设置正式测量步数，默认 128；`--repeats` 默认 1。每轮重新建请求、重新 prefill，模型只加载一次。
- 此模式使用同步调度、decode 图、无 DSpark、无 prefix cache、无文本反解码；DP/DSpark 仍用 HTTP 入口测端到端吞吐。
- KV 默认按总显存预算 `0.9` 自动规划，不固定为 16 GiB；不传 `--kv-cache-mib`。
- 如果实际 batch 缩小、发生 KV 抢占、混入 prefill 或 token 增量不符，直接报错，不产出有效 decode TPS。

终端打印 `DECODE_THROUGHPUT ... decode TPS=...`，结果目录中的 `summary.json` 保存每轮
`decode_output_throughput`、`decode_output_tokens`、`duration_s`、实际 batch、计时前后 token 位置，
以及汇总 `median_decode_output_throughput`。`status=complete` 才表示全部重复完成。
对照 baseline 时将 `--variant` 改为 `baseline`、模型改为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731`，并使用新的结果目录。
保持 batch、输入长度、测量步数和重复数一致；两模型的多流默认配置差异见 [decode 配置](decode_profiling.md#13-配置与调整)。

## 1. 终端 A：启动 TP4 服务

先用 `CACHE_MODE=off` 测前三项，完成后停止服务，改为 `CACHE_MODE=on` 测 P90。
默认物理卡 `0,1,2,3`，与 baseline 使用同一组设备，顺序测试。

```bash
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
  --max-num-batched-tokens 16384 --max-num-seqs 64 \
  --memory-fraction 0.9 \
  --block-size 32 "${CACHE_ARGS[@]}" \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

`--memory-fraction 0.9` 按每卡总内存规划模型执行预算，扣除非 KV 开销后分配 KV。它不保证同时容纳 64 条长请求，先跑 C1 再提高并发。
服务每次启动都更新 `SERVE_LINK`。客户端将链接解析为固定目录，保存该轮配置和算子哈希；扫描期间不要重启服务或更换模型。
DSA 多流默认关闭。单独验证时可添加 `--dsa-overlap`，仅用于 MRV2、TP/DP1、无 DSpark，并先完成 [NPU 对照](decode_profiling.md#14-多流对照)。

## 2. 终端 B：使用官方客户端扫描并发 1～64

将本节完整脚本保存为 `/home/g00872988/vllm-ascend-vq2a8/run_official_vq2a8_throughput.sh`，在同一环境的另一个终端执行：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
GROUP=pc0 \
  bash /home/g00872988/vllm-ascend-vq2a8/run_official_vq2a8_throughput.sh
# 服务重启为 CACHE_MODE=on 后，改为 GROUP=pc90。
```

首次可加上 `CONCURRENCIES=1 NUM_PROMPTS=1` 试跑，正式测试去掉这两个覆盖项。默认 `REPEATS=1`。
也可用 `CONCURRENCIES=16` 单独测一档。客户端并发是请求上限，不等于每步实际 decode batch。

脚本每轮先清缓存，再逐 rank 预热，最后发正式请求。P90 只预热公共前缀；P0 预热完整输入，但 APC 已关闭。
服务设置 `VLLM_SERVER_DEV_MODE=1` 以开放 `/reset_prefix_cache`，并绑定本机地址。压测期间暂停其他流量，等上一轮结束后再清缓存。
DP reset 会广播到各引擎，但 API 返回值不能证明每个 rank 都已清空；脚本检查 `success=true`，并按用例、并发和轮次更换种子。

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8

MODEL_PATH=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
PORT=8003
RANKS=(0)
: "${GROUP:?Set GROUP to pc0 or pc90 to match the server}"
MODEL_NAME=${MODEL_NAME:-vq2a8}
RESULT_ROOT=${RESULT_ROOT:-/home/g00872988/vllm-ascend-vq2a8/benchmark-results/batch-throughput}
RUN_DIR="$RESULT_ROOT/tp4/$GROUP/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
SERVE_LINK="$PWD/benchmark-results/batch-throughput/current-native-tp4-8003"
SERVE_DIR=$(readlink -e "$SERVE_LINK")
test -s "$SERVE_DIR/service-runtime.json"

case "$GROUP" in
    pc0) CASES=(4k-2k-p0 16k-1k-p0 64k-1k-p0) ;;
    pc90) CASES=(128k-1k-p90) ;;
    *) exit 2 ;;
esac

BASE_URL=${BASE_URL:-http://127.0.0.1:$PORT}
read -r -a CONCURRENCY_LIST <<< "${CONCURRENCIES:-1 2 4 8 16 32 64}"
REPEATS=${REPEATS:-1}
curl --fail --silent --show-error "$BASE_URL/health"
curl --fail --silent --show-error "$BASE_URL/v1/models" > "$RUN_DIR/models.json"
python - "$RUN_DIR/models.json" "$MODEL_NAME" "$MODEL_PATH" <<'PYMODEL'
import json
import sys
with open(sys.argv[1]) as stream:
    models = json.load(stream)['data']
assert any(m['id'] == sys.argv[2] and m.get('root') == sys.argv[3] for m in models), "Wrong model"
PYMODEL
python - "$SERVE_DIR/service-runtime.json" "$RUN_DIR" "$MODEL_NAME" "$MODEL_PATH" "$GROUP" "${#RANKS[@]}" "$PORT" <<'PYRUNTIME'
import json
import sys
from pathlib import Path

from tools.tests.vq2a8_benchmark_common import match_runtime_record

record_path, run_dir, model_name, model_path, group, dp, port = sys.argv[1:]
run_dir = Path(run_dir)
snapshot = json.loads((run_dir / 'models.json').read_text())
context = match_runtime_record(Path(record_path), model_name, snapshot)
record = context['record']
assert record['model_path'] == model_path
assert record['port'] == int(port)
dp = int(dp)
expected = {
    'tensor_parallel_size': 4 // dp,
    'data_parallel_size': dp,
    'expert_parallel_size': 4,
    'max_num_seqs': 64 // dp,
    'max_num_batched_tokens': 16384,
    'max_model_len': 136192,
    'block_size': 32,
    'enable_prefix_caching': group == 'pc90',
    'enable_log_stats': True,
}
for key, value in expected.items():
    assert record['serving_config'][key] == value, f'Startup record mismatch: {key}'
(run_dir / 'service-runtime.json').write_bytes(context['raw_record'])
PYRUNTIME
vllm --version > "$RUN_DIR/vllm-version.txt"
python -m pip freeze > "$RUN_DIR/pip-freeze.txt"
git rev-parse HEAD > "$RUN_DIR/commit.txt"
git status --short > "$RUN_DIR/worktree.txt"
for FILE in tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json; do
    if [[ -f "$MODEL_PATH/$FILE" ]]; then
        (cd "$MODEL_PATH" && sha256sum "$FILE")
    fi
done > "$RUN_DIR/tokenizer-files.sha256"

COMMON=(
    --backend openai
    --base-url "$BASE_URL"
    --endpoint /v1/completions
    --model "$MODEL_PATH"
    --served-model-name "$MODEL_NAME"
    --tokenizer "$MODEL_PATH"
    --tokenizer-mode deepseek_v4
    --dataset-name prefix_repetition
    --prefix-repetition-num-prefixes 1
    --disable-shuffle
    --temperature 0
    --ignore-eos
    --extra-body '{"add_special_tokens":false}'
    --request-rate inf
    --num-warmups 0
    --ready-check-timeout-sec 0
    --percentile-metrics ttft,tpot,itl,e2el
    --metric-percentiles 50,90,95,99
    --save-result
    --save-detailed
)

for CASE in "${CASES[@]}"; do
    case "$CASE" in
        4k-2k-p0) INPUT=4096; OUTPUT=2048; PREFIX=0; CASE_ID=1 ;;
        16k-1k-p0) INPUT=16384; OUTPUT=1024; PREFIX=0; CASE_ID=2 ;;
        64k-1k-p0) INPUT=65536; OUTPUT=1024; PREFIX=0; CASE_ID=3 ;;
        128k-1k-p90) INPUT=131072; OUTPUT=1024; PREFIX=117964; CASE_ID=4 ;;
    esac
    SUFFIX=$((INPUT - PREFIX))
    for C in "${CONCURRENCY_LIST[@]}"; do
        N=$((8 * C))
        if ((N < 128)); then N=128; fi
        N=${NUM_PROMPTS:-$N}
        for ((REP=1; REP<=REPEATS; REP++)); do
            # 两种权重和 TP/DP 使用相同的负载种子。
            SEED=$((20261121 + CASE_ID * 10000 + C * 10 + REP))
            ROUND_DIR="$RUN_DIR/${CASE}_c${C}_r${REP}"
            mkdir -p "$ROUND_DIR"
            curl --fail --silent --show-error -X POST \
                "$BASE_URL/reset_prefix_cache" > "$ROUND_DIR/reset.json"
            python -c 'import json,sys; assert json.load(open(sys.argv[1])).get("success") is True, "Cache reset failed; drain requests before retrying"' \
                "$ROUND_DIR/reset.json"

            # PC90 只预热共享前缀，不预热正式请求的随机后缀。
            # PC0 预热完整输入但 APC 已关闭，不会影响命中率。
            WARM_SUFFIX=0
            if [[ "$GROUP" == pc0 ]]; then WARM_SUFFIX=$INPUT; fi
            for RANK in "${RANKS[@]}"; do
                vllm bench serve "${COMMON[@]}" \
                    --seed "$SEED" \
                    --header "X-data-parallel-rank=$RANK" \
                    --prefix-repetition-prefix-len "$PREFIX" \
                    --prefix-repetition-suffix-len "$WARM_SUFFIX" \
                    --prefix-repetition-output-len 1 \
                    --num-prompts 1 --max-concurrency 1 \
                    --result-dir "$ROUND_DIR" \
                    --result-filename "warm-rank${RANK}.json" \
                    2>&1 | tee "$ROUND_DIR/warm-rank${RANK}.log"
                python -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["completed"] == 1 and x["failed"] == 0, "Warmup failed"' \
                    "$ROUND_DIR/warm-rank${RANK}.json"
            done

            curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-before.prom"
            # 不传 rank header，正式请求走官方的 DP 自动路由。
            vllm bench serve "${COMMON[@]}" \
                --seed "$SEED" \
                --prefix-repetition-prefix-len "$PREFIX" \
                --prefix-repetition-suffix-len "$SUFFIX" \
                --prefix-repetition-output-len "$OUTPUT" \
                --num-prompts "$N" --max-concurrency "$C" \
                --result-dir "$ROUND_DIR" \
                --result-filename result.json \
                --metadata "mode=tp4" "ep=4" "case=$CASE" "concurrency=$C" "repeat=$REP" "seed=$SEED" \
                2>&1 | tee "$ROUND_DIR/bench.log"
            curl --fail --silent --show-error "$BASE_URL/metrics" > "$ROUND_DIR/metrics-after.prom"
            python - "$ROUND_DIR/result.json" "$N" "$INPUT" "$OUTPUT" <<'PY'
import json
import sys

path, n, input_len, output_len = sys.argv[1:]
n, input_len, output_len = int(n), int(input_len), int(output_len)
with open(path) as stream:
    result = json.load(stream)
assert result["completed"] == n and result["failed"] == 0, "Incomplete run"
assert len(result["input_lens"]) == n
assert len(result["output_lens"]) == n
assert all(value == input_len for value in result["input_lens"]), "Input token mismatch"
assert all(value == output_len for value in result["output_lens"]), "Output token mismatch"
assert result["total_input_tokens"] == n * input_len
assert result["total_output_tokens"] == n * output_len
print(path, "validated:", result["output_throughput"], "output tokens/s")
PY
        done
    done
done
```

## 3. 结果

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
官方客户端不生成旧脚本的 `summary.csv`、`actual_prefix_cache_ratio` 或每 0.5 秒的队列采样；本页改用每轮 JSON 和 Prometheus 快照，比较两种权重时使用同一统计来源。

先比较同用例、同并发，再报告各自测得的峰值。纯 decode TPS 使用第 0.1 节单独记录；不要通过 E2E 耗时减去平均 TTFT 推算它。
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

完成 TP4 后停止服务，需要 DP4 时修改第 1 节和第 2 节：

| 位置 | TP4 默认值 | DP4 改为 |
| --- | --- | --- |
| 服务端 `--parallel-mode` | `tp-ep` | `dp-ep` |
| 服务端 `--max-num-seqs` | 64 | 16 |
| 服务端 `--port`、客户端 `PORT` | 8003 | 8005 |
| 客户端 `RANKS` | `(0)` | `(0 1 2 3)` |
| 两端路径、`SERVE_LINK`、客户端 `mode=tp4` 标签 | `tp4` / `8003` | `dp4` / `8005` |

`--ep-size 4`、`--max-num-batched-tokens 16384`、`--max-model-len 136192` 保持不变。
DP4 为 TP1/DP4/EP4，每引擎 B16，全局活动序列上限 64；Attention 等普通层按 DP 复制，routed experts 按 EP 分片。
`GROUP=pc0`、`GROUP=pc90` 仍分别匹配服务的 `CACHE_MODE=off`、`on`，切换缓存开关需要重启服务。

如果另测每引擎 B32/B64，将服务端 `--max-num-seqs` 和客户端启动记录校验中的对应期望值一起修改，再提高 `CONCURRENCIES`，另存结果。
当前 [DP 整模型验收](vq2a8_npu_ci.md#dp-ep-整模型验收) 的边界是每引擎 B16，更大容量需在目标机验证。保持本页 16K token 预算起步；只提高客户端并发不会扩大服务的活动序列上限。
