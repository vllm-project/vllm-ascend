# 原始 DeepSeek-V4-Flash-0731：四卡 baseline 精度评测

所有命令在内网 Linux 仓库根目录执行，使用当前 `feat/test_vq2a8_v0.3_op2` 分支；更新日期：2026-11-16。
原始模型目录为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731`，保留 checkpoint 的原生量化配置，不能标记为 BF16 baseline。
环境安装与离线数据准备复用 [EvalScope 安装](vq2a8_eval_environment.md#evalscope-安装)和[离线数据](vq2a8_accuracy.md#内网离线数据)，不重复安装。
VQ2A8 命令见 [VQ2A8 精度评测](vq2a8_accuracy.md)。

## 与 VQ2A8 对齐的参数

GPQA Diamond / AIME25 完整评测使用下表；显存预算分别列出，其他参数保持对齐。旧 baseline 的 DP4/B4、客户端并发 4、每题 1 次示例已替换。

| 参数 | baseline / VQ2A8 的完整评测设置 |
| --- | --- |
| 设备与拓扑 | 四卡，MRV2，TP4/EP4、DP1、PP1 |
| 服务容量 / 客户端并发 | `max-num-seqs=64` / `concurrency=64` |
| 数据集与重复 | `gpqa aime25`，每题 `repeats=10`；GPQA 1980 条、AIME25 300 条 |
| 采样 | `temperature=1`、`top-p=1`、`seed=0` |
| 思考模式 | 分别测 no-thinking 和 thinking/high |
| 上下文 / 输出预算 | `max-model-len=262144` / `max-tokens=131072` |
| 请求超时 | `timeout=7200` 秒 |
| Prefill / KV | chunk 8192，block size 128；baseline 总显存预算 0.8，VQ2A8 为 0.9，均自动规划 KV |
| 缓存与调度 | 关闭 prefix cache、async scheduling、DSpark/MTP |
| 图执行 | compile mode 0、`FULL_DECODE_ONLY`，图桶 `[1,2,4,8,16,32,64]`，关闭 `npugraph_ex` |
| 多流 | DSA overlap、shared-expert overlap 均关闭，与普通 VQ2A8 命令一致 |
| 数据包 | `/mnt/share/g00872988/vq2a8-eval-data`，EvalScope 1.12.0 |

模型路径、服务名和端口分别使用各自值。baseline 由 vLLM 直接加载原始量化权重，`dtype=auto`；
VQ2A8 通过专用启动器加载 repack 模型，使用 `quantization=vq2a8`、`dtype=bfloat16`。
baseline 的总显存预算降为 0.8，为启动阶段图捕获和预热留出更多空间；VQ2A8 保持 0.9。
实际 KV 容量取决于权重和运行时开销，以服务日志为准。降低预算后仍需验证服务启动和真实请求。
并发 64 是客户端在途请求上限，B64 是服务活动序列上限，均不保证每步实际 decode batch 达到 64。
τ-bench 的交互冒烟参数单独见后文，不套用 GPQA/AIME25 的完整评测设置。

## 终端 A：启动 baseline 服务

默认物理卡 4、5、6、7，端口 `8004`，服务名 `baseline`。同组卡的 VQ2A8 服务需先停止；
τ-bench 需要两个服务同时在线时，baseline 改用另一组可用卡或另一台服务器。
本命令直接使用原始模型，不传 `--quantization vq2a8` 或 `--quantization ascend`。

```bash
set -o pipefail
export BASELINE_MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
SERVE_DIR="$PWD/benchmark-results/accuracy-baseline/serve-official-0731-mrv2-tp4-b64-$(date +%Y%m%d_%H%M%S)"
mkdir -p benchmark-results/accuracy-baseline &&
mkdir "$SERVE_DIR" &&
git rev-parse HEAD > "$SERVE_DIR/commit.txt" &&
git status --short > "$SERVE_DIR/worktree.txt" &&
printf '%s\n' "$BASELINE_MODEL" > "$SERVE_DIR/model-path.txt" &&
sha256sum "$BASELINE_MODEL/config.json" "$BASELINE_MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256" &&
echo "服务日志：$SERVE_DIR/serve.log" &&

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m vllm.entrypoints.cli.main serve "$BASELINE_MODEL" \
  --served-model-name baseline \
  --host 127.0.0.1 --port 8004 \
  --dtype auto --load-format safetensors \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --pipeline-parallel-size 1 --distributed-executor-backend mp \
  --enable-expert-parallel --expert-placement-strategy linear \
  --all2all-backend flashinfer_all2allv \
  --api-server-count 1 \
  --max-model-len 262144 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --gpu-memory-utilization 0.8 \
  --enable-chunked-prefill --no-enable-prefix-caching --no-async-scheduling \
  --block-size 128 \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v4 \
  --generation-config vllm --seed 0 --disable-log-stats \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64],"max_cudagraph_capture_size":64,"cudagraph_num_of_warmups":1}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false},"enable_cpu_binding":true,"enable_flashcomm1":false,"mix_placement":false,"multistream_overlap_shared_expert":false,"multistream_dsv4_dsa_overlap":false}' \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

启动后保留本轮服务日志、代码提交和模型 SHA256。更改拓扑、图桶或服务容量需要重启；
更改数据集、采样参数、重复次数或思考模式只需重跑客户端。
`mode=0` 关闭 torch.compile，`FULL_DECODE_ONLY` 保留 decode 图，prefill 以 eager 分块执行。
KV 自动预算不固定为 16 GiB，baseline 不执行 GS32 专用的额外图显存测量。
本次更新已核对命令与源码，尚待目标 NPU 的服务启动和真实请求验证。

## 终端 B：检查服务

```bash
curl -fsS http://127.0.0.1:8004/health
curl -fsS http://127.0.0.1:8004/v1/models
curl -fsS --max-time 180 http://127.0.0.1:8004/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"baseline","messages":[{"role":"user","content":"Reply with OK."}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"thinking":false,"reasoning_effort":"none"}}'
```

`/v1/models` 应返回 `baseline`，真实生成请求应成功且返回非空回答。
仅 `/health` 成功不足以证明推理正常。下面评测命令显式校验服务返回的模型路径，终端 B 无需继承终端 A 的变量。

## 终端 B：GPQA / AIME25 完整评测

No-thinking：

```bash
python tools/tests/run_evalscope_accuracy.py baseline \
  --base-url http://127.0.0.1:8004 --model baseline \
  --model-path /mnt/share/g00872988/DeepSeek-V4-Flash-0731 \
  --datasets gpqa aime25 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --no-thinking \
  --temperature 1 --top-p 1 --seed 0 --repeats 10 \
  --concurrency 64 \
  --max-tokens 131072 --timeout 7200 \
  --label official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-no-thinking-t1-r10-o131072 \
  --result-dir benchmark-results/accuracy-baseline
```

Thinking/high，复用同一个服务：

```bash
python tools/tests/run_evalscope_accuracy.py baseline \
  --base-url http://127.0.0.1:8004 --model baseline \
  --model-path /mnt/share/g00872988/DeepSeek-V4-Flash-0731 \
  --datasets gpqa aime25 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --thinking --reasoning-effort high \
  --temperature 1 --top-p 1 --seed 0 --repeats 10 \
  --concurrency 64 \
  --max-tokens 131072 --timeout 7200 \
  --label official-0731-mrv2-tp4-dp1-ep4-b64-c64-compile0-thinking-high-t1-r10-o131072 \
  --result-dir benchmark-results/accuracy-baseline
```

以上两条命令均不带 `--limit`，每题重复 10 次。修改重复次数、并发或输出预算时同步修改两侧命令和标签。
脚本默认并发仍为 4、重复 1 次，完整评测必须保留显式的 `--concurrency 64 --repeats 10`。
首次检查可将命令改为 `--limit 4 --concurrency 4 --repeats 10`，标签改为 `smoke`；这与 VQ2A8 冒烟设置一致，不作为完整成绩。
追加 `--dry-run` 只预览配置，不连接服务或读取离线数据。Shell 入口 `bash tools/tests/run_baseline_evalscope_accuracy.sh` 接收相同参数。

每次评测在 `benchmark-results/accuracy-baseline/` 下创建独立目录，保存 `run.json`、`evalscope.log`、
原始回答、评分报告及 `summary.json` / `summary.csv`。结果字段和退出码见[结果与退出状态](vq2a8_accuracy.md#结果与退出状态)。
baseline 使用 `--model-path` 校验原始模型路径，不传 VQ2A8 的 `--runtime-record`。
两边使用同一份离线数据，分别比较同思考模式的成绩；先检查请求错误、截断和空回答，再比较分数。

## τ-bench 交互评测

先完成[任务环境安装](vq2a8_eval_environment.md#τ-bench-任务环境)。被测 agent 和用户模拟均可使用本页的 `baseline` 服务；
与 VQ2A8 对比时，用户模拟始终固定为同一个 baseline 服务和版本。
以下为与 VQ2A8 相同的交互冒烟：并发 1、每个子域 2 个任务、重复 10 次，共 40 条轨迹。

```bash
python tools/tests/run_evalscope_accuracy.py baseline \
  --api-url http://127.0.0.1:8004/v1 --model baseline \
  --model-path /mnt/share/g00872988/DeepSeek-V4-Flash-0731 \
  --datasets tau_bench \
  --tau-user-api-url http://127.0.0.1:8004/v1 --tau-user-model baseline \
  --tau-user-max-tokens 4096 \
  --no-thinking --temperature 0 --seed 0 \
  --max-tokens 8192 --timeout 7200 --concurrency 1 \
  --limit 2 --repeats 10 \
  --label tau-bench-fixed-baseline-user-smoke-r10 \
  --result-dir benchmark-results/accuracy-tau/baseline
```

完整交互评测移除 `--limit 2`，标签改为 `tau-bench-fixed-baseline-user-full-r10`；每次重复共 165 条轨迹，重复 10 次共 1650 条。
需要 pass^k 时，两边同步修改 `--repeats`。模拟用户固定 temperature=0、no-thinking、每次最多 4096 token。
更换模拟用户会改变对话及分数，详细口径见[τ-bench 说明](vq2a8_accuracy.md#τ-bench-交互评测)。

## 启动 profiling 的 HC 形状错误

若启动栈包含 `profile_run`、`aot_autograd`、`npugraph_ex`，并报错
`The residual.shape[1] should be sequence, actual residual.shape[1] is 8192, sequence is 1`，
说明 `npu_hc_post` 收到的主分支与残差分支 token 维不一致。
这里的 `sequence` 是算子输入 `x.size(1)`，不是服务参数 `max-num-seqs`。
该日志本身不能确定哪个上游算子或编译环节产生了错误形状。

上面的启动配置通过 `mode=0` 和 `enable_npugraph_ex=false` 隔离本次报错的编译路径，
保留上下文、chunk、并行拓扑和原始权重。此配置已完成源码核对，尚待目标 NPU 启动及真实请求验证；
不能将它视为编译后端根因已修复的证据。仅修改启动参数，无需重新编译 GS32 算子。

如果仍然失败，可将整项 `--compilation-config` 替换为下面两项，其他参数保持不变，进行全 eager 对照：

```bash
--enforce-eager \
--compilation-config '{"mode":0,"cudagraph_mode":"NONE"}'
```

全 eager 对照同时关闭 decode 图，结果应单独记录，不能与 decode 图服务混作同配置性能数据。
若 `mode=0` 后仍在 `npu_hc_post` 报相同形状错误，需要继续定位实际前向张量，不能仅归因于编译优化。
