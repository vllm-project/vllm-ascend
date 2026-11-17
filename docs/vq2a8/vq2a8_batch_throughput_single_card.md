# VQ2A8 单卡 batch throughput：固定 16 GiB KV cache

适用分支：`feat/test_vq2a8_v0.3_op2`；更新日期：2026-11-17。
在内网 Linux 仓库根目录执行，复用已安装的运行环境和当前分支编译产物，无需重新准备环境。
模型使用 `DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`。

这里的 16G 指 **16 GiB = 16384 MiB = 17179869184 bytes**，只限制 KV cache 预算，不包含权重、图和工作区。
两种命令均显式传入 `--kv-cache-mib 16384`，覆盖按显存比例自动规划 KV 的方式；实际缓存块容量可能因对齐略小。
单卡独自持有全部专家权重，仍需足够显存容纳模型及非 KV 开销。

| 项目 | 默认设置 |
| --- | --- |
| 物理设备 | `4`，按实际空闲卡修改 |
| 拓扑 | 单卡 TP1 / DP1，本地持有全部专家，无跨卡 EP 通信 |
| KV cache | 固定 16 GiB |
| 输入长度 | 1024 tokens |
| Batch / HTTP 并发扫描 | `1 2 4 8 16 32 64` |
| 重复次数 | 每档 10 次 |
| 引擎 | MRV2、decode 图、无 DSpark、关闭 DSA/shared-expert overlap |
| 容量 | `max-num-seqs=64`、`max-num-batched-tokens=8192`、`max-model-len=8192` |

## 1. 固定实际 batch，只测 decode 吞吐

本节自行加载模型，不需要 HTTP 服务；先停止占用所选卡的服务。每档使用独立进程，依次运行，不能与第 2 节同时执行。
`BATCHES` 是每个正式 decode 步的实际请求数，不是客户端在途请求数。

```bash
(
set -euo pipefail
DEVICE=4
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
BATCHES=(1 2 4 8 16 32 64)
REPEATS=10
RUN_ROOT="$PWD/benchmark-results/single-card-kv16g/decode-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname "$RUN_ROOT")"
mkdir "$RUN_ROOT"
git rev-parse HEAD > "$RUN_ROOT/commit.txt"
git status --short > "$RUN_ROOT/worktree.txt"

for BATCH in "${BATCHES[@]}"; do
  python -u -m tools.profile_vq2a8_decode \
    --mode throughput --variant vq2a8 --model "$MODEL" \
    --devices "$DEVICE" --batch-size "$BATCH" --input-tokens 1024 \
    --warmup-decode-steps 8 --decode-steps 128 --repeats "$REPEATS" \
    --max-num-seqs 64 --max-num-batched-tokens 8192 --max-model-len 8192 \
    --kv-cache-mib 16384 \
    --no-dsa-overlap --no-shared-expert-overlap \
    --output-dir "$RUN_ROOT/b${BATCH}" \
    2>&1 | tee "$RUN_ROOT/b${BATCH}.log"
done

python - "$RUN_ROOT" <<'PY'
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
reports = [json.loads(path.read_text()) for path in root.glob("b*/summary.json")]
print("batch\tKV_GiB\tdecode_TPS_median\tdecode_step_ms_median\trepeats")
for report in sorted(reports, key=lambda item: item["requested_batch_size"]):
    assert report["status"] == "complete", report.get("error", report["status"])
    kv = report["engine_options"]["kv_cache_memory_bytes"]
    assert kv == 16 * 1024**3, kv
    runs = report["runs"]
    print(
        f"{report['requested_batch_size']}\t{kv / 1024**3:.0f}\t"
        f"{report['median_decode_output_throughput']:.2f}\t"
        f"{statistics.median(run['mean_decode_step_ms'] for run in runs):.3f}\t{len(runs)}"
    )
print(f"结果目录：{root}")
PY
)
```

每档模型加载一次，10 次重复复用模型；每次重新提交请求、完成 prefill，并让每个请求至少预热 8 个 decode 步。
正式测量连续 128 个 decode 步，B64 每轮计入 `64 × 128 = 8192` 个输出 token。
每档固定相同服务容量和图桶 `[1,2,4,8,16,32,64]`，只改变实际 batch。

| 输出字段 | 含义 |
| --- | --- |
| `median_decode_output_throughput` | 10 轮 decode TPS 的中位数；每轮为新增输出 token 总数 / 正式窗口秒数 |
| `runs[].mean_decode_step_ms` | 正式窗口毫秒数 / 128 步；固定 batch、无投机解码时也是每请求的平均 decode 步延迟 |
| `engine_options.kv_cache_memory_bytes` | 应为 `17179869184` |
| `status` | 必须为 `complete`；失败不能当作有效吞吐结果 |

加载、图捕获、prefill、预热和初始设备同步不计时；计时包含调度、模型执行、采样、host 开销和末尾同步。
不启用 profiler、HTTP 或文本反解码。若正式窗口出现 batch 缩小、KV 抢占或混入 prefill，脚本直接拒绝该结果。
每次切换 batch 都会重新加载模型和捕图，因此整套运行时间大于正式测量时间。只测 B64 可改为 `BATCHES=(64)`。
需要更快冒烟可临时将 `REPEATS=1`，正式对照时双方使用相同重复数。
追加 `--dry-run` 到 Python 测量命令可检查参数，不加载模型、不占卡；此时跳过末尾汇总，因为不会生成结果文件。

## 2. 可选：HTTP 并发吞吐、TTFT 和 TPOT

需要客户端 TPOT 时使用本节。HTTP 并发上限不保证每一步实际 decode batch 相同；本节的 `output_throughput` 是端到端输出 TPS，包含排队、prefill、decode 和交付，不能与第 1 节的纯 decode TPS 混用。
默认只测 1K 输入、1K 输出、0% 前缀复用。固定 16 GiB KV 不保证 B64 的所有长上下文都能同时驻留。

### 终端 A：启动单卡服务

```bash
(
set -euo pipefail
DEVICE=4
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_ROOT="$PWD/benchmark-results/single-card-kv16g"
SERVE_DIR="$RESULT_ROOT/serve-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULT_ROOT"
mkdir "$SERVE_DIR"
git rev-parse HEAD > "$SERVE_DIR/commit.txt"
git status --short > "$SERVE_DIR/worktree.txt"
sha256sum "$MODEL/config.json" "$MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256"
ln -sfnT "$SERVE_DIR" "$RESULT_ROOT/current-8003"

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES="$DEVICE" \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" --no-dspark --no-dsa-overlap \
  --parallel-mode tp-ep --ep-size 1 \
  --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --kv-cache-mib 16384 --reserve-gib 16 \
  --block-size 32 --no-enable-prefix-caching \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$SERVE_DIR/serve.log"
)
```

`--reserve-gib 16` 仅是启动器对固定 KV 参数的校验上限，不会额外预留 16 GiB。
`--kv-cache-mib 16384` 转成上游的 `--kv-cache-memory-bytes 17179869184`；不依靠 `--memory-fraction` 决定 KV 大小。
等待服务就绪后再执行终端 B；每次重启服务都会更新独立的 `current-8003` 链接，不依赖跨终端继承变量。

### 终端 B：扫描并发 1～64

```bash
(
set -euo pipefail
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_ROOT="$PWD/benchmark-results/single-card-kv16g"
SERVE_DIR=$(readlink -e "$RESULT_ROOT/current-8003")
test -s "$SERVE_DIR/service-runtime.json"
RUN_DIR="$RESULT_ROOT/http-$(date +%Y%m%d_%H%M%S)"
mkdir "$RUN_DIR"
curl -fsS --max-time 30 http://127.0.0.1:8003/health

python -u tools/tests/run_vq2a8_long_context_throughput.py \
  --base-url http://127.0.0.1:8003 --model vq2a8 --tokenizer "$MODEL" \
  --tokenizer-mode deepseek_v4 \
  --parallel-mode tp-ep --ep-size 1 --max-num-seqs 64 \
  --concurrency 1 2 4 8 16 32 64 \
  --workloads 1k-1k-p0 --output-len 1024 \
  --num-warmups 1 --repeats 10 --seed 0 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --result-dir "$RUN_DIR" \
  --note "single NPU; TP1/DP1; KV=16GiB; B64; MRV2; no DSpark; APC off; I1024/O1024" \
  2>&1 | tee "$RUN_DIR/benchmark.log"
)
```

每档每轮正式请求数为 `4 × 并发`，预热请求不计入结果，10 轮的指标取中位数。
结果保存在 `http-时间/long-context/summary.json`、同目录的 `summary.csv` 以及逐轮请求记录；每条正式输出须达到 1024 tokens，否则该轮失败。
TPOT 使用 `(末段文本到达时间 - 首段文本到达时间) / (输出 token 数 - 1)`，不包含本请求首段文本前的等待，但仍会受其他请求 prefill、调度及网络影响。
只查看命令计划可在客户端 Python 命令后加 `--dry-run`；完整 Shell 块仍会检查服务健康状态和启动记录。

本页只新增单卡固定 KV 的命令，未修改运行时代码。已做参数和 Shell 语法检查，实际显存容量、模型启动及性能仍需在目标 NPU 上验证。
