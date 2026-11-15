# VQ2A8 + DSpark5：四卡精度评测

适用分支：`feat/test_vq2a8_v0.3_op2`；更新日期：2026-11-15。在内网 Linux 仓库根目录执行。
沿用已安装的算子、EvalScope 1.12.0、τ-bench 和已准备的离线数据，本页从启动服务开始。
环境与数据准备需要时参阅[普通解码精度文档](vq2a8_accuracy.md)。

主模型使用 `20261113-scale13zero`，草稿直接读取 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731`，无需另行打包草稿。
DSpark 在服务端启用，精度客户端仍调用 `/v1/chat/completions`；不用给评测脚本添加 DSpark 参数。

| 数据集 | 完整任务数 | 本文完整评测 |
| --- | ---: | --- |
| GPQA Diamond | 198 | thinking / no-thinking 各每题 10 次，共 1980 条回答/模式 |
| AIME25 | 30 | thinking / no-thinking 各每题 10 次，共 300 条回答/模式 |
| 原版 τ-bench | airline 50、retail 115 | 单独评测，每次重复共 165 条多轮轨迹，固定 baseline 模拟用户 |

结果统一放入 `benchmark-results/accuracy-dspark/`，与普通精度文档的结果分开保存。
下面的 B64、256K 是评测目标配置；现有 DSpark CI 覆盖 B16 和短上下文，不能据此认定本配置已通过真机验收。

## 1. 终端 A：启动 DSpark 精度服务

默认使用物理卡 `4,5,6,7`，TP4 / EP4 / DP1，MRV2，完整 FFN，decode 图和 eager chunked prefill。
先停止占用同一组卡或端口的旧服务，再执行本节。服务名仍为 `vq2a8`。

| 服务参数 | 设置 |
| --- | --- |
| 总上下文 | `262144`（256K，输入含聊天模板及全部输出） |
| 每步 token 预算 / 活动序列上限 | `8192` / `64` |
| 草稿 | 原始 `DeepSeek-V4-Flash-0731`，DSpark5 |
| 目标验证图桶（query tokens） | `[6,12,24,48,96,192,384]`，启动器自动生成 |
| KV cache | 总显存预算比例 `0.9`，自动规划，不固定为 16 GiB |
| DSA 多流重叠 | 关闭；本入口不支持与 DSpark 同时启用 |
| API | `http://127.0.0.1:8003/v1` |

草稿目录需包含原始配置、权重索引及分片，配置满足 `dspark_block_size=5` 和 FP8 格式。
主模型没有 MTP 张量，不能将主模型目录作为草稿。
`DRAFT_BASIS` 默认留空；若导出时旋转了隐藏状态，填写导出器提供的基变换 safetensors 文件，
方向为 `target = original @ basis`。不能仅凭模型名中的 `identity` 判定，也不要自行生成单位矩阵代替。

```bash
(
set -euo pipefail
VARIANT=dspark
DEVICES=4,5,6,7
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
DRAFT=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
DRAFT_BASIS=""

case "$VARIANT" in
  dspark) SPEC_ARGS=(--dspark-model "$DRAFT" --num-speculative-tokens 5) ;;
  ordinary) SPEC_ARGS=(--no-dspark) ;;
  *) echo "VARIANT must be dspark or ordinary" >&2; exit 1 ;;
esac
if [ "$VARIANT" = dspark ] && [ -n "$DRAFT_BASIS" ]; then
  SPEC_ARGS+=(--dspark-draft-basis "$DRAFT_BASIS")
fi

RESULT_ROOT="$PWD/benchmark-results/accuracy-dspark"
SERVE_DIR="$RESULT_ROOT/serve-${VARIANT}-tp4-ep4-b64-$(date +%Y%m%d_%H%M%S)"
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
printf 'variant=%s\nmodel=%s\ndraft=%s\nbasis=%s\ndevices=%s\n' \
  "$VARIANT" "$MODEL" "$DRAFT" "$DRAFT_BASIS" "$DEVICES" > "$SERVE_DIR/launch-settings.txt"
ln -sfnT "$SERVE_DIR" "$RESULT_ROOT/current-${VARIANT}-8003"
echo "服务日志：$SERVE_DIR/serve.log"

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES="$DEVICES" \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" "${SPEC_ARGS[@]}" --no-dsa-overlap \
  --parallel-mode tp-ep --ep-size 4 \
  --max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --memory-fraction 0.9 \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --enable-auto-tool-choice --enable-log-stats \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$SERVE_DIR/serve.log"
)
```

`--memory-fraction 0.9` 透传上游 `--gpu-memory-utilization 0.9`，按总显存预算扣除非 KV 开销后规划 KV，
并非当前空闲显存乘 0.9。草稿和图会增加显存占用，实际 KV 容量以启动日志为准。
`service-runtime.json` 的 `kv_cache_memory_bytes=null` 表示自动规划，B64 不保证 64 条长请求同时驻留。

DSpark 必须使用 MRV2。目标验证宽度为 6，不能手工套用普通解码的 `[1,2,4,8,16,32,64]` 图桶。
服务日志应包含 `method=dspark`、`num_speculative_tokens=5` 和原始草稿路径；启动记录中的图桶应与上表一致。
服务名及启动记录不能单独证明草稿实际执行，还需检查草稿加载日志与真实生成后的推测解码统计。

## 2. 终端 B：就绪检查与冒烟

终端 B 在同一容器、同一仓库根目录执行。`VARIANT` 必须与当前服务一致；目录链接存在不代表服务已就绪。
GPQA/AIME25 使用已有的 `/mnt/share/g00872988/vq2a8-eval-data`，脚本会校验离线包，不会自动回退联网下载。

```bash
(
set -euo pipefail
VARIANT=dspark
SERVE_DIR=$(readlink -e "$PWD/benchmark-results/accuracy-dspark/current-${VARIANT}-8003")
test -s "$SERVE_DIR/service-runtime.json"
curl -fsS http://127.0.0.1:8003/health
curl -fsS http://127.0.0.1:8003/v1/models

python tools/tests/run_vq2a8_accuracy_suite.py \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --base-url http://127.0.0.1:8003 --model vq2a8 \
  --datasets gpqa aime25 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --thinking --reasoning-effort high \
  --temperature 1 --top-p 1 --seed 0 --repeats 10 \
  --limit 4 --concurrency 4 --max-tokens 131072 --timeout 7200 \
  --label "${VARIANT}-tp4-ep4-b64-c4-thinking-high-smoke-r10" \
  --result-dir "benchmark-results/accuracy-dspark/${VARIANT}/smoke"
)
```

`--limit 4` 表示每个数据集 4 题，每题重复 10 次，共 80 条回答，只用于检查服务、回答及评分链路。
确认没有请求错误、上下文超限，再执行完整评测。输出截断和空答案会计入评分分母，需单独查看统计。

## 3. GPQA Diamond / AIME25 完整评测

与普通解码精度文档保持相同参数：temperature=1、top-p=1、seed=0、每题 10 次、并发 64、每次最多 131072 输出 token。
以下循环依次运行 thinking-high 和 no-thinking，复用同一服务，无需切换服务参数。

```bash
(
set -euo pipefail
VARIANT=dspark
SERVE_DIR=$(readlink -e "$PWD/benchmark-results/accuracy-dspark/current-${VARIANT}-8003")
test -s "$SERVE_DIR/service-runtime.json"

for MODE in thinking-high no-thinking; do
  if [ "$MODE" = thinking-high ]; then
    THINK_ARGS=(--thinking --reasoning-effort high)
  else
    THINK_ARGS=(--no-thinking)
  fi
  python tools/tests/run_vq2a8_accuracy_suite.py \
    --runtime-record "$SERVE_DIR/service-runtime.json" \
    --base-url http://127.0.0.1:8003 --model vq2a8 \
    --datasets gpqa aime25 \
    --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
    "${THINK_ARGS[@]}" \
    --temperature 1 --top-p 1 --seed 0 --repeats 10 \
    --concurrency 64 --max-tokens 131072 --timeout 7200 \
    --label "${VARIANT}-tp4-ep4-b64-c64-${MODE}-t1-r10-o131072" \
    --result-dir "benchmark-results/accuracy-dspark/${VARIANT}/${MODE}"
done
)
```

只测一个数据集时将 `--datasets gpqa aime25` 改为 `--datasets gpqa` 或 `--datasets aime25`。
需要更低并发时修改 `--concurrency` 和标签，对照组同步修改；客户端并发不等于每一步实际 batch。
`--max-tokens` 包含思考和最终回答，输入含聊天模板加输出预算必须不超过服务上下文。
7200 秒是每个请求的超时；若长输出或排队超时，先处理超时并重跑，不能将不完整结果作为完整精度。
给评测命令追加 `--dry-run` 可以只预览配置，不连接服务、不校验离线包、不执行评测。

## 4. τ-bench：固定 baseline 模拟用户

被测 agent 使用 DSpark VQ2A8，模拟用户始终使用原始 `DeepSeek-V4-Flash-0731` 的普通解码 `baseline` 服务。
默认用户端点为 `http://127.0.0.1:8004/v1`；开启/关闭 DSpark 对照时保持该服务、参数和版本一致。
这是另一项服务，与 DSpark 内部加载的草稿不是同一角色；仅有草稿权重不会提供用户模拟 API。

若 baseline 尚未启动，使用[原始模型服务命令](baseline_accuracy.md)，
将物理卡从 `4,5,6,7` 改为另一组空闲卡，例如 `0,1,2,3`，或部署在另一台服务器。
τ-bench 需要两个服务同时在线；远端部署时修改下面的 `USER_API`。
本页被测服务已启用自动工具调用，baseline 也需保留原文中的工具调用 parser 设置。

用户模拟固定 temperature=0、no-thinking、每轮 4096 token；被测 agent 每轮最多 8192 token。
τ-bench 单独运行不需要 GPQA/AIME25 的 `--offline-data-dir`。

```bash
(
set -euo pipefail
VARIANT=dspark
SCOPE=smoke
REPEATS=10
USER_API=http://127.0.0.1:8004/v1
SERVE_DIR=$(readlink -e "$PWD/benchmark-results/accuracy-dspark/current-${VARIANT}-8003")
test -s "$SERVE_DIR/service-runtime.json"
curl -fsS http://127.0.0.1:8003/health
curl -fsS "${USER_API}/models"

case "$SCOPE" in
  smoke) LIMIT_ARGS=(--limit 2) ;;
  full) LIMIT_ARGS=() ;;
  *) echo "SCOPE must be smoke or full" >&2; exit 1 ;;
esac
python tools/tests/run_vq2a8_accuracy_suite.py \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --base-url http://127.0.0.1:8003 --model vq2a8 \
  --datasets tau_bench \
  --tau-user-api-url "$USER_API" --tau-user-model baseline \
  --tau-user-max-tokens 4096 \
  --no-thinking --temperature 0 --seed 0 --repeats "$REPEATS" \
  --max-tokens 8192 --timeout 7200 --concurrency 1 \
  "${LIMIT_ARGS[@]}" \
  --label "${VARIANT}-tau-bench-fixed-baseline-user-${SCOPE}-r${REPEATS}" \
  --result-dir "benchmark-results/accuracy-dspark/${VARIANT}/tau-${SCOPE}"
)
```

先用 `SCOPE=smoke`，airline / retail 各 2 个任务，重复 10 次共 40 条轨迹；成功后改为 `SCOPE=full` 重跑。
完整运行每次重复包含 165 条轨迹，重复 10 次共 1650 条。比较可靠性时，两组保持相同 `REPEATS`。
用户模拟服务、参数及任务环境 SHA256 会记录在评测产物中。评分由任务环境规则完成，不由用户模拟模型裁判。

## 5. 结果与对照

每次命令都会创建独立子目录，实时输出 EvalScope 日志，并自动生成 `summary.json`、`summary.csv` 和 `accuracy_audit.json`。
保留同目录的 `run.json`、`evalscope.log`、`predictions/`、`reviews/`、`reports/` 及服务启动记录。
`--runtime-record` 核对模型 root 并记录启动身份；相同模型可以开启或关闭 DSpark，不能仅凭 root 相同认定启动模式一致。
比较时同时核对 `launch-settings.txt`、启动命令及服务日志中的 speculative 配置。

- GPQA/AIME25：主指标为平均正确率，先检查完成题数、重复数、请求错误、截断和空答案。
- τ-bench：分别看 airline / retail，保留原生 pass^k 指标；pass^k 表示 k 次都成功，不是至少一次成功的 pass@k。
  任务环境异常会使审计失败，正常任务失败的 reward=0 仍是有效成绩。原始轨迹汇总不提供完整的每轮 token/停止原因，需结合轨迹排查截断。
- 退出码 0 表示评测完成且产物审计通过，不代表达到精度门槛；smoke 和中断结果不能作为完整成绩。

隔离 DSpark 的影响时，在第 1 节将 `VARIANT=dspark` 改为 `VARIANT=ordinary`，停止旧服务后重启。
客户端各段的 `VARIANT` 同样改为 `ordinary`，其余主模型、拓扑、请求参数和用户模拟服务保持一致。
两组结果分别位于 `accuracy-dspark/dspark/` 和 `accuracy-dspark/ordinary/`；实际自动规划 KV 容量可能因草稿占用而不同，随日志保留。
temperature=1 的随机评测不以逐 token 相同作为通过条件，应在相同采样和重复次数下比较分数与异常情况。

与原始 `0731` 主模型比较时，复用[原始模型精度入口](baseline_accuracy.md)，同步对齐数据、思考模式、
temperature、输出预算、重复次数和并发；baseline 完整评测现为 repeats=10、concurrency=64，修改本页参数时对照组也需同步修改。
原始模型、同一 VQ2A8 模型的普通解码、VQ2A8 + DSpark 是三种配置，结果标签应分别保留。
