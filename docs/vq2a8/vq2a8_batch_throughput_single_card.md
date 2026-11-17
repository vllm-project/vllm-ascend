# VQ2A8 单卡服务吞吐：固定 16 GiB KV cache

适用分支：`feat/test_vq2a8_v0.3_op2`；更新日期：2026-11-17。
在内网 Linux 仓库根目录执行，沿用已安装的运行环境和当前分支编译产物。
**终端 A 启动一次服务，终端 B 测 TTFT、TPOT、输出 TPS 和 QPS。** 扫描并发和重复测量期间复用同一个服务，不再运行逐档加载模型的 decode profiler。

| 项目 | 默认设置 |
| --- | --- |
| 物理设备 | `DEVICE=0`，按实际空闲且健康的卡修改 |
| 拓扑 | 单卡 TP1 / DP1，全部专家在本卡，无跨卡 EP 通信 |
| KV cache | 固定 16 GiB，`--kv-cache-mib 16384` |
| 输入 / 输出 | 1024 / 1024 tokens，0% 前缀复用 |
| HTTP 并发 | `1 2 4 8 16` |
| 重复次数 | 每档 10 次 |
| 服务容量 | `max-num-seqs=16`、`max-model-len=2048` |
| 单步 token 预算 | `max-num-batched-tokens=512`，启用 chunked prefill |
| 引擎 | MRV2、decode 图、无 DSpark、关闭 DSA/shared-expert overlap |

## 1. 终端 A：启动服务

先停止本次测试在所选卡上的旧服务。以下服务前台运行，保留此终端。

```bash
(
set -euo pipefail
DEVICE=0
MAX_NUM_SEQS=16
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
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs "$MAX_NUM_SEQS" \
  --kv-cache-mib 16384 --reserve-gib 16 \
  --block-size 32 --no-enable-prefix-caching \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$SERVE_DIR/serve.log"
)
```

KV 预算为 **17179869184 bytes**，不包含权重、图、激活和工作区；实际缓存容量可能因块对齐略小。
`--reserve-gib 16` 只用于启动器校验 KV 参数上限，不额外预留 16 GiB。指定固定 KV 后，调低 `--memory-fraction` 不会缩小这份 KV。
新的启动日志应显示 fresh prefill 预热不超过 **512 tokens**，而不是 8192；等待服务就绪后执行终端 B。

## 2. 终端 B：测 TTFT、TPOT 和吞吐

终端 B 同样进入仓库根目录；命令会读取终端 A 写入的启动记录，不依赖跨终端继承 `SERVE_DIR`。

```bash
(
set -euo pipefail
MAX_NUM_SEQS=16
CONCURRENCIES=(1 2 4 8 16)
REPEATS=10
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
  --parallel-mode tp-ep --ep-size 1 --max-num-seqs "$MAX_NUM_SEQS" \
  --concurrency "${CONCURRENCIES[@]}" \
  --workloads 1k-1k-p0 --output-len 1024 \
  --num-warmups 1 --repeats "$REPEATS" --seed 0 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --result-dir "$RUN_DIR" \
  --note "single NPU; TP1/DP1; KV=16GiB; token budget=512; MRV2; no DSpark; APC off; I1024/O1024" \
  2>&1 | tee "$RUN_DIR/benchmark.log"

python - "$RUN_DIR/long-context/summary.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
report = json.loads(path.read_text())
assert report["complete"], f"测量未完整完成：{path}"
print("C\tTTFT_mean_ms\tTTFT_p99_ms\tTPOT_mean_ms\tTPOT_p99_ms\toutput_TPS\tQPS\trepeats")
for workload in report["workloads"]:
    for row in workload["by_concurrency"]:
        fields = (
            "median_mean_ttft_ms", "median_p99_ttft_ms",
            "median_mean_tpot_ms", "median_p99_tpot_ms",
            "median_output_throughput", "median_qps",
        )
        metrics = "\t".join(f"{row[key]:.3f}" for key in fields)
        print(f"{row['concurrency']}\t{metrics}\t{row['valid_repeats']}")
print(f"完整结果：{path}")
PY
)
```

每档每轮正式请求数为 `4 × 并发`，预热请求不计入结果。表中数值是 10 轮各自指标的中位数，P99 列也是各轮 P99 的中位数。
逐轮记录、`summary.json` 和 `summary.csv` 位于 `http-时间/long-context/`；每条正式输出须达到 1024 tokens，否则该轮失败。

| 指标 | 当前脚本的计算方式 |
| --- | --- |
| TTFT | 发出 HTTP 请求到收到首段非空文本，包含服务端排队、prefill 和网络交付 |
| TPOT | `(末段文本到达时间 - 首段文本到达时间) / (输出 token 数 - 1)`；仍受其他请求 prefill、调度和网络影响 |
| 输出 TPS | 正式轮次的输出 token 总数 / 该轮端到端耗时，包含 prefill 和 decode |
| QPS | 正式轮次完成请求数 / 该轮端到端耗时 |

HTTP 并发是客户端在途请求上限，不保证每一步实际 decode batch 相同；这里的输出 TPS 是客户端测得的端到端服务吞吐。
需要测 32/64 并发时，把两个终端的 `MAX_NUM_SEQS` 都改为 `64`，客户端改为 `CONCURRENCIES=(1 2 4 8 16 32 64)`，重启服务后测量。
固定 16 GiB KV 下，32/64 属于额外压力档，应结合服务日志中的 KV 使用率、抢占和 waiting/running 指标解释结果，不能按固定实际 batch 比较。

## 3. 之前启动 OOM 的原因

2026-11-17 的失败发生在 **8192-token fresh prefill 预热**，还没开始 B1 正式测量，也没进入后续图捕获。
`worker.py` 按 `min(max_num_batched_tokens, max_model_len)` 决定预热大小，因此 B1 仍使用旧配置的 8192 tokens。
当时模型加载占 90.81 GiB，KV 固定 16 GiB；预热的激活、attention 工作区及临时保存的 KV 页等使进程分配量升至 121.62 GiB，随后申请 70 MiB 失败。
失败退出后进程释放显存，所以随后 `npu-smi` 显示无进程和较低 HBM 用量，与启动时 OOM 不矛盾。

本页将单步 token 预算降为 512、上下文降为本场景需要的 2048、默认服务序列上限降为 16，以减少预热和图的内存开销，仍保留固定 16 GiB KV。
日志里的 KV 容量约 40164 tokens；按每请求 2048 tokens 粗算约 19.6 条完整请求，实际还受分组和块对齐影响，因此默认先测到并发 16。
较小的 prefill 分块会影响 TTFT/吞吐，对照测试应使用相同预算。
如果仍在 prefill 阶段 OOM，可把 token 预算进一步降为 128；如果在图捕获阶段失败，应单独评估图内存或降低服务序列上限，不能直接把两者归为同一错误。

旧命令选择物理卡 4 时，进程内的逻辑 `npu:0` 通常对应物理卡 4。你贴出的物理卡 4 为 `Warning`，需单独查看设备告警；本次堆栈直接报告的是显存分配失败，不能据此认定是硬件告警导致。
本次只调整测试文档及启动参数，未改运行时代码。参数和 Shell 语法可在 CPU 环境检查；目标 NPU 上的启动、图捕获及性能仍需实测确认。
