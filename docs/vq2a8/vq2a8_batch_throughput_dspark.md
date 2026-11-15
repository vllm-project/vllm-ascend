# VQ2A8 + DSpark5：四卡并发吞吐测试

适用分支：`feat/test_vq2a8_v0.3_op2`；更新日期：2026-11-15。在内网 Linux 仓库根目录执行。
主模型使用 `20261113-scale13zero`，草稿直接读取 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731`，本流程不需要另行打包草稿。
主模型使用标准 ACLNN 完整 FFN，草稿保持原始 FP8/FP4 格式；MRV2、DSpark5、decode 图、eager chunked prefill。

本文复用[普通解码吞吐脚本与统计口径](vq2a8_batch_throughput.md)，默认先测 1K 输入、128 输出、并发 1。
通过后再扫描并发 1～64及长上下文。以下是待实机验证的配置，不代表 DSpark 已通过 B64、长上下文验收或一定带来加速。

## 0. 模型与验证范围

- 主模型必须是完整的 `-scale13zero` 输出；已有副本无需重复 [scale repack](1.md#1-scale-repack)。不要对原始草稿执行这项 VQ2 scale 转换。
- 草稿目录应有原始配置、完整权重索引和对应分片。启动器要求 `dspark_block_size=5` 和原始 FP8 配置，不能把 VQ2A8 主模型目录当作草稿。
- 沿用已安装的新算子和当前环境；仅改变 DSpark 参数无需重编译。首次迁移仍按[普通吞吐文档](vq2a8_batch_throughput.md#0-构建标准-aclnn-算子)构建并验证。
- DSA 多流重叠保持关闭，不能同时添加 `--dsa-overlap`；`--no-dspark` 也不能与草稿参数同时使用。

如果目标模型导出时旋转了隐藏状态，需在第 1 节填写导出器提供的 `DRAFT_BASIS` 绝对路径。
文件应为 safetensors，仅包含名为 `basis` 的浮点方阵，表示 `target = original @ basis`；加载器检查维度、有限值及正交性。
`identity` 文件名或模型尺寸一致不能证明隐藏状态坐标一致；不要自行填单位矩阵或把任意旋转文件改名代替。
不需要转换时保持空字符串。参数入口为 `--dspark-draft-basis`。

现有独立 DSpark CI 覆盖 TP4/DP4、每 engine B16 和短上下文，对比关闭/开启 DSpark 的输出并检查实际图回放。
它不覆盖本文 TP4 B64 或长上下文，也没有草稿 basis 的 CLI 参数；需要 basis 的组合应另做带该参数的真实请求验证。
无 basis 的组合可先执行以下 TP4 验收；测试期间不要同时启动吞吐服务。

```bash
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
DRAFT=/mnt/share/g00872988/DeepSeek-V4-Flash-0731

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
python tools/tests/run_vq2a8_npu_ci.py \
  --devices 4,5,6,7 --model "$MODEL" --dspark-model "$DRAFT" \
  --suite dspark-tp4 \
  --result-dir benchmark-results/npu-ci-dspark-tp4-scale13zero
```

DP4 改为 `--suite dspark-dp4`，同时将结果目录改为 `benchmark-results/npu-ci-dspark-dp4-scale13zero`。

## 1. 终端 A：启动服务

两端均用 `PARALLEL_MODE=tp-ep` 测 TP4；两端均改为 `dp-ep` 测 DP4。先停止前一轮服务，再使用相同四张卡启动下一轮。

| 参数 | `tp-ep` | `dp-ep` |
| --- | --- | --- |
| 拓扑 | TP4 / EP4 / DP1 | TP1 / EP4 / DP4 |
| 每 engine max-num-seqs | 64 | 16 |
| 全局活动序列配置上限 | 64 | 64 |
| 每 engine token 预算 | 8192 | 2048 |
| 目标验证图桶，单位为 query tokens | `[6,12,24,48,96,192,384]` | `[6,12,24,48,96]` |
| 草稿最大图桶，单位为 query tokens | 320 | 80 |
| HTTP 端口 | 8003 | 8005 |

DSpark5 的目标验证宽度为 6，token 预算至少为 `6 × max-num-seqs`；启动器自动配置图桶，不手工填写 B64 的普通解码图桶。
默认上下文 `263168` 覆盖五种负载的 1K 输出，使用 `--memory-fraction 0.9` 自动规划 KV。
该参数透传上游 `--gpu-memory-utilization 0.9`，按每卡总显存的 90% 预算扣除非 KV 开销，并非空闲显存乘 0.9。
草稿和图会增加显存占用，DSpark 与普通解码的实际 KV 容量可能不同；保留两轮启动日志中的容量及峰值显存。
`service-runtime.json` 的 `kv_cache_memory_bytes=null` 表示自动规划，不保证所有长请求能同时驻留。

```bash
(
set -euo pipefail
PARALLEL_MODE=tp-ep
VARIANT=dspark
DEVICES=4,5,6,7
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
DRAFT=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
DRAFT_BASIS=""
MAX_MODEL_LEN=263168

case "$PARALLEL_MODE" in
  tp-ep) MAX_NUM_SEQS=64; TOKEN_BUDGET=8192; PORT=8003 ;;
  dp-ep) MAX_NUM_SEQS=16; TOKEN_BUDGET=2048; PORT=8005 ;;
  *) echo "PARALLEL_MODE must be tp-ep or dp-ep" >&2; exit 1 ;;
esac
case "$VARIANT" in
  dspark) SPEC_ARGS=(--dspark-model "$DRAFT" --num-speculative-tokens 5) ;;
  ordinary) SPEC_ARGS=(--no-dspark) ;;
  *) echo "VARIANT must be dspark or ordinary" >&2; exit 1 ;;
esac
if [ "$VARIANT" = dspark ] && [ -n "$DRAFT_BASIS" ]; then
  SPEC_ARGS+=(--dspark-draft-basis "$DRAFT_BASIS")
fi
IFS=, read -r -a DEVICE_IDS <<< "$DEVICES"
[ "${#DEVICE_IDS[@]}" -eq 4 ]

RESULT_ROOT="$PWD/benchmark-results/batch-throughput-dspark"
SERVE_DIR="$RESULT_ROOT/serve-${VARIANT}-${PARALLEL_MODE}-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULT_ROOT"
mkdir "$SERVE_DIR"
git rev-parse HEAD > "$SERVE_DIR/commit.txt"
git status --short > "$SERVE_DIR/worktree.txt"
sha256sum "$MODEL/config.json" "$MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256"
if [ "$VARIANT" = dspark ]; then
  sha256sum "$DRAFT/config.json" "$DRAFT/model.safetensors.index.json" > "$SERVE_DIR/draft-files.sha256"
  if [ -n "$DRAFT_BASIS" ]; then
    sha256sum "$DRAFT_BASIS" > "$SERVE_DIR/draft-basis.sha256"
  fi
fi
printf 'variant=%s\nmodel=%s\ndraft=%s\nbasis=%s\ndevices=%s\nparallel_mode=%s\n' \
  "$VARIANT" "$MODEL" "$DRAFT" "$DRAFT_BASIS" "$DEVICES" "$PARALLEL_MODE" > "$SERVE_DIR/launch-settings.txt"
ln -sfnT "$SERVE_DIR" "$RESULT_ROOT/current-${VARIANT}-${PARALLEL_MODE}-${PORT}"
echo "服务日志：$SERVE_DIR/serve.log"

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES="$DEVICES" \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" "${SPEC_ARGS[@]}" --no-dsa-overlap \
  --parallel-mode "$PARALLEL_MODE" --ep-size 4 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$TOKEN_BUDGET" --max-num-seqs "$MAX_NUM_SEQS" \
  --memory-fraction 0.9 \
  --block-size 32 --enable-prefix-caching \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port "$PORT" \
  2>&1 | tee "$SERVE_DIR/serve.log"
)
```

等待服务就绪后执行终端 B。链接和 `service-runtime.json` 的存在不代表服务已启动成功。
日志中的 speculative 配置应为 `method=dspark`、`num_speculative_tokens=5`，草稿路径应指向原始 `0731`。
不能仅凭服务名 `vq2a8` 判断 DSpark 生效；还需草稿加载、推测解码统计或独立 CI 的执行证据。

## 2. 终端 B：冒烟及并发扫描

在同一容器、同一仓库根目录执行，两端 `PARALLEL_MODE` 和 `VARIANT` 必须一致。
默认 `CONCURRENCY=(1)`、1K 输入、128 输出；成功后改为 `CONCURRENCY=(1 2 4 8 16 32 64)` 再完整执行本节，自动生成新目录。
客户端并发不等于每步实际 decode batch。测试期间暂停其他请求，保持服务和权重不变。

```bash
(
set -euo pipefail
PARALLEL_MODE=tp-ep
VARIANT=dspark
OUTPUT_LEN=128
WORKLOADS=(1k-1k-p0)
CONCURRENCY=(1)
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero

case "$PARALLEL_MODE" in
  tp-ep) MAX_NUM_SEQS=64; PORT=8003 ;;
  dp-ep) MAX_NUM_SEQS=16; PORT=8005 ;;
  *) echo "PARALLEL_MODE must be tp-ep or dp-ep" >&2; exit 1 ;;
esac
BASE_URL="http://127.0.0.1:$PORT"
RESULT_ROOT="$PWD/benchmark-results/batch-throughput-dspark"
if ! SERVE_DIR=$(readlink -e "$RESULT_ROOT/current-${VARIANT}-${PARALLEL_MODE}-${PORT}") || \
   [ ! -s "$SERVE_DIR/service-runtime.json" ]; then
  echo "未找到本轮启动记录，请先按第 1 节启动服务并等待就绪。" >&2
  exit 1
fi
RUN_DIR="$RESULT_ROOT/$(date +%Y%m%d_%H%M%S)-bench-${VARIANT}-${PARALLEL_MODE}-o${OUTPUT_LEN}"
mkdir "$RUN_DIR"
git rev-parse HEAD > "$RUN_DIR/commit.txt"
git status --short > "$RUN_DIR/worktree.txt"
printf '%s\n' "$SERVE_DIR" > "$RUN_DIR/serve-dir.txt"
cp "$SERVE_DIR/launch-settings.txt" "$SERVE_DIR/model-files.sha256" "$RUN_DIR/"
if [ "$VARIANT" = dspark ]; then
  cp "$SERVE_DIR/draft-files.sha256" "$RUN_DIR/"
  if [ -f "$SERVE_DIR/draft-basis.sha256" ]; then
    cp "$SERVE_DIR/draft-basis.sha256" "$RUN_DIR/"
  fi
fi
echo "结果目录：$RUN_DIR"

curl -fsS --max-time 30 "$BASE_URL/health"
curl -fsS --max-time 30 "$BASE_URL/v1/models" > "$RUN_DIR/models.json"
curl -fsS --max-time 30 "$BASE_URL/metrics" > "$RUN_DIR/metrics.before.prom"

python -u tools/tests/run_vq2a8_long_context_throughput.py \
  --base-url "$BASE_URL" --model vq2a8 --tokenizer "$MODEL" \
  --tokenizer-mode deepseek_v4 \
  --parallel-mode "$PARALLEL_MODE" --ep-size 4 --max-num-seqs "$MAX_NUM_SEQS" \
  --concurrency "${CONCURRENCY[@]}" \
  --workloads "${WORKLOADS[@]}" --output-len "$OUTPUT_LEN" \
  --num-warmups 1 --repeats 1 --seed 0 \
  --result-dir "$RUN_DIR" \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --note "variant=$VARIANT; topology=$PARALLEL_MODE; EP4; local_B=$MAX_NUM_SEQS; MRV2; FULL_DECODE_ONLY; output=$OUTPUT_LEN; block=32; APC on; KV=auto; gpu_memory_utilization=0.9; see launch-settings.txt" \
  2>&1 | tee "$RUN_DIR/benchmark.log"

curl -fsS --max-time 30 "$BASE_URL/metrics" > "$RUN_DIR/metrics.after.prom"
)
```

每档正式请求数默认 `4 × 并发`，预热不计入正式吞吐。使用合成 token IDs、流式 completions、temperature=0、seed=0、ignore-eos。
这组负载便于与普通解码保持同口径，但不能代表真实业务文本的草稿接受率；候选配置还需用业务请求验证。

## 3. 扩展到五种负载

将终端 B 中以下变量替换后重新执行；先保持 `CONCURRENCY=(1)` 完成各场景冒烟，再扫描并发。
输入长度包含公共前缀，K=1024 tokens；预设名称不随输出长度改变，结果名称会按实际输出长度生成。

```bash
OUTPUT_LEN=1024
WORKLOADS=(1k-1k-p0 16k-1k-p0 64k-1k-p0 64k-1k-p90 256k-1k-p90)
CONCURRENCY=(1 2 4 8 16 32 64)
```

| 预设 | 输入 tokens | 输出 tokens | 目标公共前缀比例 |
| --- | --- | --- | --- |
| `1k-1k-p0` | 1024 | 1024 | 0% |
| `16k-1k-p0` | 16384 | 1024 | 0% |
| `64k-1k-p0` | 65536 | 1024 | 0% |
| `64k-1k-p90` | 65536 | 1024 | 90% |
| `256k-1k-p90` | 262144 | 1024 | 90% |

可只保留部分预设，也可保持 `OUTPUT_LEN=128`。服务上下文必须覆盖所选最大输入加输出。
90% 是构造输入时的目标比例，实际命中以响应 usage 为准；脚本要求 0% 场景零命中、90% 场景存在命中。
DP 场景会按 engine 预热。若 DSpark 路径未满足实际缓存语义，保留失败结果分析，不应跳过这项检查后声称通过。
长上下文高并发可能排队或抢占；容量不足时先缩小负载或并发，不能把失败档位算作完成的吞吐测试。

## 4. 关闭 DSpark 做同模型对照

停止服务，在终端 A、B 中都将 `VARIANT=dspark` 改为 `VARIANT=ordinary`，重新执行两个代码块。
脚本会使用 `--no-dspark`，不传草稿或 basis 参数，服务记录与结果目录也会分别保存。
这里的对照仍是同一份 VQ2A8 主模型；[原始模型 baseline](baseline_batch_throughput.md)用于另一类比较。

保持设备、拓扑、主模型、上下文、KV、token 预算、前缀缓存和请求长度一致，先比较同并发曲线。
图桶随推测宽度改变是预期行为。比较最佳吞吐时同时报告 TTFT、TPOT、实际缓存命中率和 SLO，不能只比较各自最高 TPS。
候选峰值将 `--repeats` 提高到 3，并通过 `--num-prompts` 增加每档请求数后复测；少量请求的 P99 仅作参考。

## 5. 查看结果与 DSpark 执行证据

| 文件 | 内容 |
| --- | --- |
| `$RUN_DIR/long-context/summary.json`、`summary.csv` | 各场景、并发的 TPS/QPS、TTFT/TPOT、缓存与并发统计 |
| `$RUN_DIR/long-context/<场景>/c<C>-r<R>.json` | 每档原始结果及请求用量 |
| `$RUN_DIR/long-context/<场景>/c<C>-r<R>.metrics.jsonl` | 正式测量阶段的服务指标快照 |
| `$RUN_DIR/metrics.before.prom`、`metrics.after.prom` | 整轮测试前后原始指标，包含预热期间的变化 |
| `$RUN_DIR/launch-settings.txt`、`draft-files.sha256` | 所选草稿路径、模式及草稿 config/index 哈希；ordinary 无草稿哈希文件 |
| `$SERVE_DIR/serve.log`、`service-runtime.json` | 实际启动日志及启动器配置、算子产物记录 |

`service-runtime.json` 当前不单独记录 DSpark speculative 配置或草稿哈希，因此额外保留上述启动设置和草稿哈希。
这些记录不代替服务执行证据；`device_execution_verified=false` 仍保留。配置和索引哈希也不等于整份权重内容哈希。

除输出吞吐和 TPOT，还应查看当前版本暴露的推测 token 数、接受 token 数及接受率；具体指标名以服务日志和 `/metrics` 为准。
累计计数需比较同一次服务运行前后的增量，按实际字段定义计算，不能将历史累计值直接当成本轮结果。
上述 before/after 包含预热，不能作为每个并发档位的独立接受率；每档分析使用对应的 metrics 快照。
如果该版本未暴露所需指标，标记不可用，不能将其当作零接受率。

完整报告至少保留 `summary.json`、两端版本、启动设置、runtime 记录及服务日志。
`complete=false` 表示扫描未完成；命令执行成功和性能结果也不代表模型精度已验收。
