# 无 perm VQ2A8 混精模型：四卡精度评测

所有命令均在内网 Linux 仓库根目录执行。
当前 VQ2A8 示例适用分支为 `feat/test_vq2a8_v0.3_op2`，采用四卡 TP4/EP4、DP1、B64；更新日期：2026-11-15。
模型为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`，使用 source-v3 主模型和 `--no-dspark`。
Linux 路径按内网实际存放位置调整，启动记录与评测客户端须对应同一模型。已有完整副本时无需重复 [scale repack](1.md#1-scale-repack)。
本分支只接受自然输入列顺序，旧 `.perm` 张量（包括恒等排列）会被拒绝。

本页模型的非 routed 主矩阵使用 FP8，格式见[导出规范](vq2_mixed_gs32_export_spec_20261112.md)，首次使用先做 [EP4/B64 验收](vq2a8_npu_ci.md#新-repack-权重四卡验收)。
`scale13zero` 仅清零 routed VQ2 `out_dim_scale` 的低 13 位，保留其他权重字节，不进行非 routed BF16→FP8 转换。
运行时还包含动态 MXFP8 激活量化；scale repack 报告不能替代整模精度评测。

其他指南：[baseline 精度评测](baseline_accuracy.md) · [DSpark 精度评测](vq2a8_accuracy_dspark.md) · [NPU CI 回归](vq2a8_npu_ci.md) · [吞吐测试](vq2a8_batch_throughput.md) ·
[框架接入说明](vq2a8_gs32.md)。

通过已启动服务的 `/v1/chat/completions` 评测模型回答的正确率。
客户端使用固定版本 EvalScope 1.12.0 的数据适配器、提示词和规则评分，
不在客户端加载模型，不启动或重启推理服务。τ-bench 另外连接固定的 baseline 服务模拟用户，
评分仍由环境规则完成，不使用 LLM 裁判。
它与 NPU 算子回归 CI、TTFT/TPOT 性能测试互相补充。
本次权重没有 MTP 张量，即使配置包含 `num_nextn_predict_layers=1`，也不代表有可用草稿。
本文固定 `--no-dspark`。

| 参数 | 实际数据集 | 完整题数 |
| --- | --- | ---: |
| `gpqa` 或 `gpqa_diamond` | GPQA Diamond，`AI-ModelScope/gpqa_diamond` | 198 |
| `aime25` | AIME 2025，`evalscope/aime25` | 30 |
| `tau_bench` 或 `tau-bench` | 原版 τ-bench，airline / retail 的 test 任务 | 50 / 115 |

`gpqa` 明确指 Diamond 子集，不代表 GPQA 的所有子集。
默认运行表中的三个数据集，支持指定一个或多个；数据集别名不区分大小写。
AIME24 已从入口移除。下面将单轮 GPQA/AIME25 与多轮 τ-bench 分开执行，方便设置不同输出预算和并发。
τ-bench 的安装见[任务环境](vq2a8_eval_environment.md#τ-bench-任务环境)，双服务准备与命令见[交互评测](#τ-bench-交互评测)。

## 环境安装

首次使用先完成独立的[评测环境安装](vq2a8_eval_environment.md)，包含 EvalScope、PyArrow、LiteLLM、下载排错和可选 τ-bench 任务环境。
VQ2A8 与 baseline 共用同一客户端环境；已安装并通过导入检查时，直接从下面的服务启动步骤开始。

## 指定 NPU 卡并启动精度评测服务

在终端 A 使用 **物理卡 4、5、6、7，标准完整 FFN、MRV2、TP4/EP4、DP1、B64 decode 图** 启动服务。
首次安装或算子源码变更后，按[标准构建说明](vq2a8_batch_throughput.md#0-构建标准-aclnn-算子)构建并安装完整扩展与 ACLNN 包。
本次自动 KV 图显存预算及 `Forward context is not set` 修复仅涉及 Python；已有 editable 安装无需重装或重新编译算子。
停止旧服务后，在当前分支执行 `git pull --ff-only`，再运行下面的完整启动命令，参数不变。
卡号按实际空闲四卡调整，使用当前代码构建并安装的扩展与 ACLNN 包。
下面为精度评测配置 **262144（256K）总上下文、8192 prefill chunk**，为每题最多 128K 输出保留输入空间：

```bash
set -o pipefail
export MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
SERVE_DIR="$PWD/benchmark-results/accuracy/serve-noperm-mixed-nonrouted-fp8-native-tp4-b64-$(date +%Y%m%d_%H%M%S)"
mkdir -p benchmark-results/accuracy &&
mkdir "$SERVE_DIR" &&
git rev-parse HEAD > "$SERVE_DIR/commit.txt" &&
git status --short > "$SERVE_DIR/worktree.txt" &&
sha256sum "$MODEL/config.json" "$MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256" &&
echo "服务日志：$SERVE_DIR/serve.log" &&
ln -sfnT "$SERVE_DIR" "$PWD/benchmark-results/accuracy/current-native-8003" &&

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" --no-dspark \
  --parallel-mode tp-ep --ep-size 4 \
  --max-model-len 262144 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --memory-fraction 0.9 \
  --block-size 128 \
  --tokenizer-mode deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

服务日志目录以本机时间 `YYYYMMDD_HHMMSS` 结尾，同类目录可按名称排序。
准备命令通过 `&&` 衔接，失败时不再启动服务；若同一秒创建同名目录，等待一秒后重试即可，不会覆盖已有记录。

`service-runtime.json` 保存启动配置、版本及 native 产物 SHA256；请随精度结果保留。
它是启动记录，`device_execution_verified=false` 不表示已经通过设备数值验收。
VQ2A8 启动器默认使用 MRV2；显式设置 `VLLM_USE_V2_MODEL_RUNNER=0` 并重启可切换至 MRV1。服务名固定为 `vq2a8`。
以上命令显式使用 `--max-num-seqs 64`，允许最多 64 个活动序列，自动配置 `[1,2,4,8,16,32,64]` decode 图桶，
prefill 使用 eager 分块执行。启动日志中的 `world_size` 应为 `4`；已有 B1/B4 服务需重启才能使用 B64 活动序列上限。
MRV1 仍只支持 B1 decode 图，切换至 MRV1 时还需将 `--max-num-seqs` 改为 `1`。
精度服务与吞吐服务统一使用 `--memory-fraction 0.9`，透传上游 `--gpu-memory-utilization 0.9`，不固定 KV 为 16 GiB。
该比例指每卡总显存预算；扣除权重、激活及框架统计的其他非 KV 开销后规划 KV，并非当前空闲显存乘 0.9。
`service-runtime.json` 中 `kv_cache_memory_bytes=null` 表示自动规划；实际 KV 容量和可用上下文以启动日志为准。
普通 GS32 MRV2（本文命令）会先用临时小 KV 测量全部 decode 图桶，释放临时图及 FFN 缓冲区后，
从自动 KV 预算中预留测得的图池、allocator 和 metadata 开销，再进行正式分配与捕获。
因此会看到两轮图捕获；`GS32 decode graph/metadata reserve` 日志给出实际预留值，不是固定 16 GiB。
这一额外测量仅用于普通无编译 FULL decode 路径，不覆盖 DSpark/MTP、PD、LoRA、上下文并行或 DSA overlap。
`test.md` 中的捕获 OOM 重测命令见 [1.md](1.md#当前重跑-b64-自动-kv-精度服务)。
[baseline 精度服务](baseline_accuracy.md)使用 `0.8` 自动预算，为启动阶段图捕获和预热留出更多空间，不执行 GS32 专用的额外图测量；VQ2A8 保持 `0.9`。评测客户端不分配 KV，调整此参数需要重启服务。
B64 是活动序列上限，不保证 64 条请求都能同时占满 256K 上下文；实际并发受 KV 容量和调度限制。
`--tokenizer-mode deepseek_v4` 显式选择模型的消息编码方式；`--reasoning-parser deepseek_v4`
将思考与最终回答拆开，供评测记录和答案评分使用。parser 本身不强制开启思考，模式仍由每次请求决定。
修改上下文、KV、runner 或设备需要重启；改变数据集、temperature 或思考模式无需重启。
如果已有容量足够且已配置上述 parser 的四卡 B64、256K 服务，可以复用。
[无 perm 混精四卡吞吐服务](vq2a8_batch_throughput.md) 当前配置为 263168 上下文；
是否可复用仍需核对实际运行配置、parser 和 KV 容量，确保输入与 131072 输出预算之和不超过服务上限。
评测期间不要同时在相同卡上运行性能或 NPU CI 测试。

生产入口仅保留完整 FFN。需要检查 eager/graph 差异时，在上述启动命令添加 `--enforce-eager`，
重建服务记录并保持其余评测参数一致。独立数值 oracle 仅用于 [NPU 回归](vq2a8_npu_ci.md)，不作为服务后端。
[baseline](baseline_accuracy.md) 使用独立模型服务；同一组卡上的服务依次启动。

终端 B 等待服务就绪并检查名称：

```bash
curl -fsS http://127.0.0.1:8003/health
curl -fsS http://127.0.0.1:8003/v1/models
```

## 上下文、输出预算与采样参数

服务启动命令设置运行容量。**`temperature`、`top_p`、`max_tokens` 和思考模式在精度脚本中设置，
由每个 HTTP 请求传给服务**，不作为 `serve_vq2a8.py` 的服务启动参数。
启动器使用 `--generation-config vllm`，评测命令显式指定的采样参数优先于服务默认值。

| 参数 | 设置位置 | 本文完整回归示例 | 含义 |
| --- | --- | --- | --- |
| `--max-model-len` | 服务端 | `262144`（256K） | 聊天模板处理后的输入与全部生成 token 的总长度上限 |
| `--max-num-batched-tokens` | 服务端 | `8192` | 每个调度步的 token 预算，不是输出上限，也不会把短题目补到 8192 |
| `--max-num-seqs` | 服务端 | `64` | TP4/EP4、DP1 的 engine 最多 64 个活动序列；KV 容量还须满足实际并发请求 |
| `--max-tokens` | 评测客户端 | `131072`（128K） | thinking/no-thinking 均使用此生成上限；thinking 时包括思考和最终回答，遇到正常结束可提前停止 |
| `--temperature` | 评测客户端 | `1` | 使用随机采样；固定 seed 也不保证跨硬件、并行配置完全一致 |
| `--top-p` | 评测客户端 | `1` | 不通过 top-p 截断候选概率质量；与 temperature=1 配合使用 |
| `--seed` / `--repeats` | 评测客户端 | `0` / `10` | 固定随机种子、每题 10 次，baseline、普通 VQ2A8 和 DSpark 统一 |
| `--concurrency` | 评测客户端 | `64` | 全局最多 64 个在途请求，匹配 VQ2A8 服务的 B64 配置 |
| `--timeout` | 评测客户端 | `7200` | 每个请求的超时秒数，为长输出留出生成时间 |

必须满足：`输入 token 数（含聊天模板） + 请求的输出预算 <= max_model_len`。
thinking/no-thinking 示例均预留 131072 输出，输入可用空间为 131072（含聊天模板）。
这不是对任意自定义数据集长度的保证。
预检会拒绝输出预算已经占满上下文的配置，逐题是否超限由服务校验；脚本不会自动截短题目。
此前 128/256-token 上下文的短性能服务不能直接用于这里的完整评测。

**GPQA Diamond、AIME25 可以使用同一服务和同一套参数。**
一次命令选择多个数据集时，以上生成参数应用于全部数据集；提示词与答案评分由各自的 EvalScope 适配器处理。
先用统一条件建立回归基线。如果某个数据集出现较多输出截断，再单独运行该数据集并增大输出预算，
必要时增大服务上下文；比较 VQ2A8 与原始模型时，该数据集的两边必须使用相同预算和采样参数。
本文日常回归统一使用 temperature=1、131072 输出预算，分别建立 thinking/no-thinking 基线。
比较思考开关的影响时，保持相同输出预算与采样参数，只改变思考模式。
不同预算的结果不能直接归因于思考模式或量化差异；达到输出上限的题目仍计入评分分母，并统计截断数。
本文参数是项目回归条件，不是三个数据集或模型厂商的官方最优成绩配置。

## 终端 B：执行精度评测（离线数据）

以下命令统一读取容器内的 `/mnt/share/g00872988/vq2a8-eval-data` 离线包。
请先复制完整数据目录，保留其中的 `manifest.json` 和 `datasets/`；其他部署路径需同步修改 `--offline-data-dir`。
脚本会校验离线数据后再评测；数据缺失或校验失败时直接报错，不会回退到联网下载。
首次接入可先使用下方的 `--limit 4` 示例检查返回内容、评分和截断情况，再运行完整评测。
完整命令按每题 10 次运行：GPQA Diamond 共 1980 条，AIME25 共 300 条；τ-bench 使用后面的独立命令。

```bash
# Thinking：GPQA Diamond / AIME25 完整评测
SERVE_DIR=$(readlink -e "$PWD/benchmark-results/accuracy/current-native-8003") &&
test -s "$SERVE_DIR/service-runtime.json" &&
python tools/tests/run_vq2a8_accuracy_suite.py \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --base-url http://127.0.0.1:8003 \
  --model vq2a8 \
  --datasets gpqa aime25 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --thinking --reasoning-effort high \
  --temperature 1 --top-p 1 --seed 0 --repeats 10 \
  --concurrency 64 \
  --max-tokens 131072 --timeout 7200 \
  --label noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-thinking-high-t1-r10-o131072 \
  --result-dir benchmark-results/accuracy

# No thinking：复用同一个服务，每题输出上限同样为 131072
SERVE_DIR=$(readlink -e "$PWD/benchmark-results/accuracy/current-native-8003") &&
test -s "$SERVE_DIR/service-runtime.json" &&
python tools/tests/run_vq2a8_accuracy_suite.py \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --base-url http://127.0.0.1:8003 \
  --model vq2a8 \
  --datasets gpqa aime25 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --no-thinking \
  --temperature 1 --top-p 1 --seed 0 --repeats 10 \
  --concurrency 64 \
  --max-tokens 131072 --timeout 7200 \
  --label noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r10-o131072 \
  --result-dir benchmark-results/accuracy

# 只运行 AIME25；--limit 4 明确标记为 smoke，不能作为完整成绩
python tools/tests/run_vq2a8_accuracy_suite.py \
  --base-url http://127.0.0.1:8003 --model vq2a8 \
  --datasets aime25 --thinking --limit 4 --concurrency 4 --repeats 10 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --temperature 1 --top-p 1 --max-tokens 131072 --timeout 7200

# 只预览完整命令，不校验离线包、不联网、不创建结果目录
python tools/tests/run_vq2a8_accuracy_suite.py \
  --base-url http://127.0.0.1:8003 --model vq2a8 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --temperature 1 --top-p 1 --seed 0 --repeats 10 --max-tokens 131072 --timeout 7200 \
  --datasets gpqa aime25 --no-thinking --concurrency 64 --dry-run
```

也可以使用 `bash tools/tests/run_vq2a8_evalscope_accuracy.sh`，参数相同。
`current-native-8003` 指向最近一次启动目录，重启服务时自动更新；运行前仍需确认本轮服务已就绪。
终端 A 的变量不会自动传入终端 B；单独运行 thinking 或 no-thinking 时，须连同上面的 `SERVE_DIR` 和 `test` 两行一起复制。
`/service-runtime.json` 报错表示变量为空。目录定位或文件检查失败时，`&&` 会阻止启动评测。
若使用旧版 `1.md` 启动而没有创建链接，手动将 `SERVE_DIR` 设置为当轮服务日志中的 `auto-kv-b64-时间戳` 目录，
检查其中的 `service-runtime.json` 后执行评测；不要选取其他服务的记录。修改 `--repeats` 时，也同步修改标签中的 `r10`。
`--runtime-record` 校验服务的模型 root 与启动记录一致，并将服务版本、模型配置/index SHA256、
算子 schema、制品 hash 和启动配置保存在 `summary.json`，原始记录也复制到结果目录。
启动身份不能证明内核实时执行；无启动记录时仍允许旧命令，但对应身份字段会为空。
`--server-revision` 若与启动记录冲突会直接报错。
Python 和 Shell 入口都会自动把 EvalScope 子进程的完整 stdout/stderr 合并保存到本次结果目录的
`evalscope.log`，并实时镜像到终端，无需额外使用 `tee`。启动时会打印日志绝对路径，
`run.json` 的 `log` 字段也记录该路径。子进程使用 Python 无缓冲输出；连续 15 秒没有新输出时，
终端显示 `PROBE_WAIT=evalscope` 等待提示。该提示表示进程仍未退出，不代表题目已完成。
本文 VQ2A8 完整评测显式使用 `--concurrency 64`；4 题 smoke 使用并发 4、每题 10 次，共 40 条回答。
脚本默认并发仍为 4，完整评测需保留命令中的显式参数。
客户端并发只表示同时在途请求数，实际 decode batch 由调度器和 KV 容量决定，
不保证每步达到 B64；超过活动序列上限或 KV 容量的请求会等待调度。
并发增加可能提高总吞吐，但不保证单题更快。对比量化精度时应记录并保持两侧并发条件一致。
脚本请求默认超时 3600 秒，本文命令显式设为 `--timeout 7200`。
按每秒 30 个输出 token 估算，生成满 131072 token 约需 73 分钟，尚未计入输入处理与排队时间；
若实际速度更低或排队较久，应进一步增大超时。提前正常结束的请求无需生成满 128K。

## Thinking 与 no thinking 的含义

| 客户端选项 | 发送的配置 | 用途 |
| --- | --- | --- |
| `--thinking` | `thinking=true`、`reasoning_effort=high` | 显式开启思考；high 是本脚本的默认选择 |
| `--thinking --reasoning-effort low` 或 `max` | `thinking=true`、指定 effort | 显式调整思考强度 |
| `--no-thinking` | `thinking=false`、`reasoning_effort=none` | 显式关闭思考 |
| 仅 `--reasoning-effort none/low/high/max` | 保持原有 effort 到模式的映射 | 兼容旧命令 |
| 两类选项均不指定 | 不发送思考模式配置 | 沿用服务默认；不能据此认定为 no thinking |

这里的 `thinking` 通过 `extra_body.chat_template_kwargs` 发送，同时传递顶层和模板中的 `reasoning_effort`，
与当前 DeepSeek-V4 前端匹配。模式控制提示词构造，temperature 控制解码采样，两者独立。
`--thinking` 与 `--no-thinking` 不能同时使用；与模式冲突的 effort 也会在发请求前报错。
`run.json`、`summary.json` 记录请求的 `thinking_mode` 与完整 `generation_config`，终端也会显示选择。
这些记录表示客户端请求的配置；真实响应是否有思考内容和最终答案，还应检查 `predictions/`。

不指定采样参数时保持原有默认值：输出上限 8192、温度 0、seed 0、repeats 1；
top-p 与思考模式沿用服务设置。本文 GPQA/AIME25 完整评测命令使用 temperature=1、131072 输出预算；
τ-bench 单独设置每轮预算。
`--thinking` 本身不会自动提高输出上限；手动传入的 `--max-tokens` 决定本次预算。
输出预算是上限，不会强制每题生成这么多 token。关闭 thinking 后，正文仍可能包含长篇解题过程。
服务上下文足够时，修改输出预算无需重启服务，只影响新启动的评测；正在运行的评测继续使用启动时的配置。
若服务仍使用旧的 65536 上下文，需要先按本文的 256K 配置重启。

## 内网离线数据

已有离线包时，将完整目录复制到评测容器可见的 `/mnt/share/g00872988/vq2a8-eval-data`，无需再次下载。
需要重新制作离线包时，在有网络的机器上使用相同 EvalScope 版本准备并导出完整数据集：

```bash
python tools/tests/prepare_evalscope_datasets.py \
  --datasets gpqa aime25 \
  --output-dir /path/to/vq2a8-eval-data
```

把整个导出目录复制到内网。数据包保留 EvalScope 原生缓存，附带题数、数据源、
版本和文件校验信息。评测时显式指定离线包：

```bash
python tools/tests/run_vq2a8_accuracy_suite.py \
  --base-url http://127.0.0.1:8003 \
  --model vq2a8 \
  --datasets gpqa aime25 \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --thinking --reasoning-effort high \
  --temperature 1 --top-p 1 --seed 0 --repeats 10 \
  --max-tokens 131072 --timeout 7200 \
  --concurrency 64 \
  --label noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-thinking-high-t1-r10-o131072 \
  --result-dir benchmark-results/accuracy
```

离线包缺失、版本不符、题数错误或文件校验失败会在发送评测请求前退出。
包中可以包含多个数据集，运行时仅选择其中需要的部分。
校验说明文件完整性，不能证明手工替换的数据仍属于官方数据集。

τ-bench 的任务、数据库、规则和工具随单独安装的 Python 包提供，不放入 Arrow 离线包。
旧离线包中额外的 AIME24 缓存可以保留，客户端不会选用。`prepare_evalscope_datasets.py` 只准备 GPQA/AIME25。

有网络时也可用 `--dataset-dir /path/to/cache` 共享普通缓存，
缺失数据会交给 EvalScope 下载。`--dataset-dir` 与 `--offline-data-dir` 不能同时使用。
预下载入口为 `prepare_evalscope_datasets.py` 或同名 `.sh`，不需要模型服务。

## 结果与退出状态

每次运行创建独立子目录，保留原始回答和评分依据：

```text
benchmark-results/accuracy/<timestamp-random>/
  run.json                 # 命令、环境、客户端提交、服务信息、实际参数和运行状态
  evalscope.log            # 子进程完整 stdout/stderr，与终端实时输出对应
  configs/                 # EvalScope 展开的配置
  logs/                    # EvalScope 日志
  predictions/             # 原始回答、停止原因和 token 用量
  reviews/                 # 逐题评分
  reports/                 # 原生准确率报告
  accuracy_audit.json       # 预测记录与报告的一致性审计
  summary.json             # 各数据集分数及评测口径
  summary.csv              # 便于对比的分数表
```

`score` 为 0 到 1 的准确率。GPQA/AIME25 使用原生 `accuracy:mean`，重复多次计算所有回答的平均正确率。
τ-bench 保留原生 `accuracy:pass_hat_k`、k=1 主指标，并记录 mean、pass^k 和 airline/retail 子域分数；
pass^k 衡量 k 次都成功的可靠性，不是至少成功一次的 pass@k。任务数与重复后的轨迹数分别审计，三个数据集不混成一个总分。
`--limit` 运行的 `scope` 标记为 `smoke`，完整运行标记为 `full`。

脚本检查预测记录、重复索引、完成题数和原生评分报告是否一致。
子进程失败、缺失报告、题数不符、请求错误、上下文超限和过滤等返回非零退出码。
输出达到 `max_tokens` 和最终回答为空会明确统计，仍保留在评分分母中；
它们不会被静默丢弃，也不单独被当成基础设施故障。
Ctrl+C 返回 130，`run.json` 标记 `interrupted`，部分结果不能作为完整成绩；Linux 上的 SIGTERM 同样处理。
Linux 上会清理本次 EvalScope 子进程组及其工作进程，保留退出前已写入的日志；不会停止推理服务。
子进程失败时终端同时显示退出码和 `evalscope.log` 路径，可直接检查原始报错。

**退出码 0 表示评测完成且产物审计通过，不表示精度达到合入门槛。**
该入口没有默认精度阈值；成绩为 0 的完整有效运行也可能退出 0。
评测不验证服务器所加载权重或算子与客户端提交一致。
可用 `--label` 标注配置、`--server-revision` 记录操作者提供的服务构建版本；
客户端提交 SHA 单独记录，不冒充服务端版本。

## 与原始模型对比

原始模型的启动、GPQA/AIME25 和 τ-bench 测评命令已独立到 [baseline 精度评测](baseline_accuracy.md)。
两边完整 GPQA/AIME25 命令统一为 TP4/EP4、DP1、B64、并发 64、每题 10 次，
并对齐数据包、思考模式、采样参数、输出预算、超时和服务图桶。模型本身的量化格式及实际 KV 容量分别记录。

## τ-bench 交互评测

这里使用原版 τ-bench，不是 τ²-bench 或 τ³-bench。airline 有 50 个测试任务，retail 有 115 个；
一次任务包含多轮对话与工具调用，EvalScope 1.12.0 的适配器最多执行 30 个 agent 步骤。
`--max-tokens` 是被测模型每次生成的上限，不是整个任务的总预算；`--limit 2` 表示每个子域 2 个任务，合计 4 个。

运行前完成[τ-bench 任务环境安装](vq2a8_eval_environment.md#τ-bench-任务环境)，再准备下面的双服务和评测命令。

### 固定 baseline 模拟用户

两组评测都使用 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731` 的 `baseline` 服务模拟用户，
默认 `http://127.0.0.1:8004/v1`；通过 `--tau-user-api-url` 和 `--tau-user-model` 可指向另一台机器上的同一服务。
模拟用户固定 temperature=0、no-thinking、每次最多 4096 token；不继承被测模型的 thinking/temperature/max-tokens。
两边保持相同 `--seed`、`--timeout` 和 `--tau-user-max-tokens`。
更换模拟用户会改变对话及分数，这些本地配置的成绩用于项目对比，不能直接等同于论文成绩。

评测 VQ2A8 时，VQ2A8 和 baseline 服务必须同时在线。本页与 [baseline 文档](baseline_accuracy.md)的启动示例都用了卡 4–7，不能原样同时运行：
保留 VQ2A8 在 4–7，将 baseline 启动命令中的 `ASCEND_RT_VISIBLE_DEVICES` 改为另一组可用卡（例如 0–3），
或将 baseline 部署在另一台机器，并修改模拟用户 API 地址。评测 baseline 时可由同一 baseline 服务兼任两个角色。

被测服务必须启用自动工具调用：前面的 VQ2A8 启动命令新增 `--enable-auto-tool-choice`，
启动器自动传入 `--tool-call-parser deepseek_v4`；直接 `vllm serve` 的 baseline 命令显式传入这两个选项。
已经运行的旧服务需要按新参数重启。评测器只连接服务，不会自动重启。

### 先冒烟，再完整运行

以下命令只评测 VQ2A8，首次使用并发 1、每个子域 2 个任务、重复 10 次，共 40 条轨迹。
baseline 对照命令见 [baseline τ-bench 评测](baseline_accuracy.md#τ-bench-交互评测)，两边用户模拟端点始终不变。
若 baseline 部署在远端，将 `USER_API` 改为远端地址。

```bash
(
set -euo pipefail
USER_API=http://127.0.0.1:8004/v1
python tools/tests/run_evalscope_accuracy.py vq2a8 \
  --api-url http://127.0.0.1:8003/v1 --model vq2a8 \
  --datasets tau_bench \
  --tau-user-api-url "$USER_API" --tau-user-model baseline \
  --tau-user-max-tokens 4096 \
  --no-thinking --temperature 0 --seed 0 \
  --max-tokens 8192 --timeout 7200 --concurrency 1 \
  --limit 2 --repeats 10 \
  --label tau-bench-fixed-baseline-user-smoke-r10 \
  --result-dir benchmark-results/accuracy-tau/vq2a8
)
```

完整评测去掉 `--limit 2`，标签改为 `tau-bench-fixed-baseline-user-full-r10`。每次重复共 165 条轨迹，重复 10 次共 1650 条。
比较 pass^k 可靠性时，两边保持相同重复次数；修改 `--repeats` 时同步修改标签。
如需三项一次执行，可将 `--datasets` 改为 `gpqa aime25 tau_bench` 并补上静态数据的 `--offline-data-dir`；
被测模型的生成参数会同时用于三项，通常更建议按本页分别运行。

结果的 `run.json` / `summary.json` 保存模拟用户服务模型信息、参数和 τ-bench 任务环境文件 SHA256。
审计分别检查两个子域的任务覆盖、重复次数、执行状态和原生 pass^k 报告。
上游适配器可能把异常捕获成 reward=0；本入口额外检查 `metadata.task_result.error`，有此类异常返回失败，
不会作为有效的低分成绩。正常任务失败的 reward=0 仍是有效成绩，不会被过滤。
适配器输出的轨迹汇总没有完整 token 用量/每轮停止原因，不能用其 `max_tokens=0` 推断所有交互都未截断；需结合原始轨迹排查。

## 客户端回归测试

```bash
python -m pytest --noconftest -o addopts= -q \
  tests/ut/tools/test_evalscope_accuracy_runner.py \
  tests/ut/tools/test_evalscope_accuracy_summary.py \
  tests/ut/tools/test_evalscope_dataset_prepare.py
```

客户端测试不替代目标 NPU 上真实模型的完整精度验收。

## 接口依据

- [固定 EvalScope 版本](https://pypi.org/project/evalscope/1.12.0/)
- [AIME 适配器](https://github.com/modelscope/evalscope/blob/v1.12.0/evalscope/benchmarks/aime/aime_adapter.py)
- [τ-bench 适配器](https://github.com/modelscope/evalscope/blob/v1.12.0/evalscope/benchmarks/tau_bench/tau_bench/tau_bench_adapter.py)
- [固定 τ-bench 任务环境](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b)
- [GPQA 适配器](https://github.com/modelscope/evalscope/blob/v1.12.0/evalscope/benchmarks/gpqa/gpqa_adapter.py)
- [报告 schema](https://github.com/modelscope/evalscope/blob/v1.12.0/evalscope/report/report.py)
- [vLLM DeepSeek-V4 tokenizer 选择](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/config/model.py)
- [vLLM parser 选择与响应处理](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/parser/parser_manager.py)
