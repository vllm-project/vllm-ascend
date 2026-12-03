# 无 perm VQ2A8 混精模型：1/2/4/8 卡并发吞吐测试

适用分支：`feat/vq2a8_v0.4`；更新日期：2026-11-20。
模型为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`。
Linux 路径按内网实际存放位置调整，服务端和客户端使用同一份模型。已有完整副本时无需重复 [scale repack](../../tools/repack_vq2a8_scales.py)。
本分支只接受自然输入列顺序，旧 `.perm` 张量（包括恒等排列）会被拒绝。
在内网 Linux 仓库根目录执行，沿用当前环境及与本分支匹配的 GS32 构建产物。
第 1、2 节可选 TP1/2/4/8，EP 与卡数相同，DP1；第 5 节可选 TP1/DP2/4/8，EP 与 DP 相同。默认四卡。
原始权重的对照命令见 [baseline TP4 / DP4 吞吐测评](baseline_batch_throughput.md)。
生产入口固定使用 native 完整 FFN；默认 decode 图回放，prefill 以 eager 执行同一完整融合。

**只测 decode TPS，请执行[纯 decode 测量](#01-只测-decode-tps)。**
第 1～5 节的 HTTP 测试统计端到端 `E2E output TPS`，包含排队、prefill 和 decode；历史 `output_throughput` 字段也一直是这个口径。

HTTP 性能测试提供以下五种负载，`K=1024 tokens`，输出默认 1K。指标定义和比较方法见[结果与统计口径](#3-结果)。
输入使用可复现的合成 token IDs，长度包含公共前缀；90% 场景仍发送完整输入。

| 场景 | 输入 tokens | 输出 tokens | 目标公共前缀比例 |
| --- | --- | --- | --- |
| `1k-1k-p0` | 1024 | 1024 | 0% |
| `16k-1k-p0` | 16384 | 1024 | 0% |
| `64k-1k-p0` | 65536 | 1024 | 0% |
| `64k-1k-p90` | 65536 | 1024 | 90% |
| `256k-1k-p90` | 262144 | 1024 | 90% |

`NUM_DEVICES` 表示设备数量，`DEVICES` 表示逗号分隔的设备 ID 列表，两者数量必须一致。
终端 A 设置两者，终端 B 的 `NUM_DEVICES` 必须与终端 A 相同：

| 设备数量 `NUM_DEVICES` | 设备 ID 列表 `DEVICES` | 第 1 节 TP 模式 | 第 5 节 DP 模式 |
| --- | --- | --- | --- |
| 1 | `4` | TP1 / DP1 / EP1 | 单卡使用第 1 节 |
| 2 | `4,5` | TP2 / DP1 / EP2 | TP1 / DP2 / EP2 |
| 4 | `4,5,6,7` | TP4 / DP1 / EP4 | TP1 / DP4 / EP4 |
| 8 | `0,1,2,3,4,5,6,7` | TP8 / DP1 / EP8 | TP1 / DP8 / EP8 |

客户端命令中的 `WORKLOADS` 可保留全部五个，也可只填一个或多个；`OUTPUT_LEN` 默认 1024，可改为 128 加快测试：

```bash
# 只测 1K 输入、128 输出、0% 前缀复用
WORKLOADS=(1k-1k-p0)
OUTPUT_LEN=128
# 对应脚本参数：--workloads "${WORKLOADS[@]}" --output-len "$OUTPUT_LEN"
```

不传 `--workloads` 时测试全部五个场景，不传 `--output-len` 时输出 1024 tokens。
场景选择仍使用表中的预设名；改成 128 输出后，结果目录和汇总场景名会变为 `1k-128-p0` 等，`output_tokens` 记录实际长度。
`--output-len` 最小为 2，以计算 TPOT；比较结果时保持输入、输出长度一致，不能混用 128 和 1024 输出的吞吐。
在客户端命令中添加 `--dry-run` 可只查看场景、拓扑、并发和所需上下文，不连接服务。
服务的 `MAX_MODEL_LEN` 至少为所选最大输入加输出；只测上述短场景可设为 1152，默认 263168 覆盖五场景的 1K 输出。
单卡需要独自容纳全部模型权重及运行内存；此前 98GB 卡的权重加载 OOM 不会因缩短输出而消失。

服务统一开启 prefix cache。0% 场景为每条请求使用独立 `cache_salt`，阻止跨请求复用；
90% 场景每档、每轮使用新的共享 salt，并在每个 DP engine 上预热公共前缀。
90% 是构造输入时的目标公共前缀比例，实际命中率从响应 `usage.prompt_tokens_details.cached_tokens` 统计。
DeepSeek V4 的 C128 压缩缓存组在 block size 32 下按 `128 × 32 = 4096` 个输入 tokens 对齐，
64K 场景的理想命中上限约 87.5%，256K 约 89.06%；
实际还受缓存淘汰和调度影响，不能将目标 90% 写成实测 90%。
新的 salt 隔离跨轮缓存复用，但旧缓存仍可能占用可回收块，不等同于冷重启空缓存。测试期间暂停其他请求，避免干扰缓存和并发采样。

默认测的是符合[导出规范](vq2_mixed_gs32_export_spec_20261112.md)的 `20261113-scale13zero` 输出：非 routed 主矩阵采用 FP8 权重及动态 MXFP8 激活。
本次 scale repack 只清零 routed VQ2 `out_dim_scale` 的低 13 位，其他权重字节保持不变，不做非 routed BF16→FP8 转换。
首次使用新权重先执行 [EP4/B64 验收](vq2a8_npu_ci.md#新-repack-权重四卡验收)。
切换模型时同步修改服务端和客户端目录并重启服务；对照两轮保持代码、卡数、显存比例、token budget 和请求长度一致，并记录实际 KV 容量。

## 0. 构建标准 ACLNN 算子

在已准备好运行及构建依赖、匹配当前硬件的 CANN、Torch/TorchNPU、vLLM 环境中，从仓库根目录构建：

```bash
COMPILE_CUSTOM_KERNELS=1 python -m pip install -e . --no-build-isolation --no-deps -v
```

完整 FFN 通过 `_C_ascend` 扩展调用自定义 ACLNN 包，无需指定 GS32 `.o/.so` 路径。
`--no-deps` 保留既有 Python 依赖；算子实现小改可按[增量构建说明](vq2a8_gs32_runtime.md#小改后如何重建)只重建 ACLNN 包。
首次迁移到 PR 15071 必须执行完整构建，同时更新 ACLNN 与 Torch 扩展，不能只重建算子包；
详细步骤见[构建与重启](vq2a8_gs32_runtime.md#在目标主机上构建)，然后执行 [NPU 验收](vq2a8_npu_ci.md)。支持的权重和 scale 约束见
[运行时接口](vq2a8_gs32_runtime.md#来源与接口)；不会自动修改 checkpoint。

比较前后性能时固定服务器、设备、模型、CANN、图桶、显存比例与调度预算，预热后重复测量。
同时记录图捕获时间、峰值显存、吞吐及 TTFT/TPOT。

## 0.1 只测 decode TPS

先停止占用所选设备的推理服务，再从仓库根目录执行。此模式自行加载模型，不需要启动 HTTP 服务。
复用 decode profiling 工具的真实模型入口，但 `--mode throughput` **不开启 profiler**。

```bash
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
python -m tools.profile_vq2a8_decode \
  --mode throughput --variant vq2a8 --model "$MODEL" \
  --devices 4,5,6,7 \
  --batch-size 64 --input-tokens 1024 \
  --warmup-decode-steps 8 --decode-steps 128 --repeats 1 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --max-model-len 263168 --memory-fraction 0.9 \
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
- `--decode-steps` 设置正式测量步数，默认 128；`--repeats` 默认 1，可改为 3。每轮重新建请求、重新 prefill，模型只加载一次。
- 此模式使用同步调度、decode 图、无 DSpark、无 prefix cache、无文本反解码；DP/DSpark 仍用 HTTP 入口测端到端吞吐。
- KV 默认按总显存预算 `0.9` 自动规划，不固定为 16 GiB；不传 `--kv-cache-mib`。
- 如果实际 batch 缩小、发生 KV 抢占、混入 prefill 或 token 增量不符，直接报错，不产出有效 decode TPS。

终端打印 `DECODE_THROUGHPUT ... decode TPS=...`，结果目录中的 `summary.json` 保存每轮
`decode_output_throughput`、`decode_output_tokens`、`duration_s`、实际 batch、计时前后 token 位置，
以及汇总 `median_decode_output_throughput`。`status=complete` 才表示全部重复完成。
对照 baseline 时将 `--variant` 改为 `baseline`、模型改为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731`，并使用新的结果目录。
保持 batch、输入长度、测量步数和重复数一致；两模型的多流默认配置差异见 [decode 配置](decode_profiling.md#13-配置与调整)。

## 1. 终端 A：启动 TP 服务（1/2/4/8 卡）

如果已按本节命令启动服务且符合下表，保持运行并直接执行第 2 节。重启前先停止原服务。设备选择及显存占用由使用者确认，
下面默认 `NUM_DEVICES=4`、`DEVICES=4,5,6,7`，可按上表修改。启动日志中的 `world_size` 应与 `NUM_DEVICES` 相同。

| 参数 | 设置 |
| --- | --- |
| 模型执行 | 标准完整 FFN、MRV2、decode 图、eager chunked prefill |
| 拓扑 | TP=EP=`NUM_DEVICES`、DP1；默认四卡 |
| 服务容量 | max-num-seqs=64、max-num-batched-tokens=8192、max-model-len=263168 |
| KV cache | 按每卡总显存预算 0.9 自动规划，扣除模型执行的非 KV 开销 |
| 缓存与统计 | block size 32；prefix cache、prompt token details、日志统计开启 |
| 投机解码 | `--no-dspark`，当前权重没有 MTP 张量 |

DSA 多流重叠默认关闭。验证该优化时，在下面的 `tools/serve_vq2a8.py` 命令中添加 `--dsa-overlap`，
对照使用 `--no-dsa-overlap`，并保持其他参数一致；该选项仅用于 MRV2、TP 模式、DP1、无 DSpark。
先按 [decode profiling](decode_profiling.md#14-多流对照) 完成目标 NPU 上的正确性和单步对照，再比较无 profiler 的 TPOT 与吞吐。

```bash
set -o pipefail
NUM_DEVICES=4
DEVICES=4,5,6,7
MAX_MODEL_LEN=263168
export MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_ROOT="$PWD/benchmark-results/batch-throughput"
SERVE_DIR="$RESULT_ROOT/serve-noperm-mixed-nonrouted-fp8-native-tp${NUM_DEVICES}-$(date +%Y%m%d_%H%M%S)"
SERVE_LINK="$RESULT_ROOT/current-native-tp${NUM_DEVICES}-8003"
IFS=, read -r -a DEVICE_IDS <<< "$DEVICES"
[ "${#DEVICE_IDS[@]}" -eq "$NUM_DEVICES" ] &&
mkdir -p "$RESULT_ROOT" &&
mkdir "$SERVE_DIR" &&
git rev-parse HEAD > "$SERVE_DIR/commit.txt" &&
git status --short > "$SERVE_DIR/worktree.txt" &&
sha256sum "$MODEL/config.json" "$MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256" &&
echo "服务日志：$SERVE_DIR/serve.log" &&
ln -sfnT "$SERVE_DIR" "$SERVE_LINK" &&

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES="$DEVICES" \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" --no-dspark \
  --parallel-mode tp-ep --ep-size "$NUM_DEVICES" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --memory-fraction 0.9 \
  --block-size 32 --enable-prefix-caching \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

服务日志目录以本机时间 `YYYYMMDD_HHMMSS` 结尾，同类目录可按名称排序；测试结果的外层目录仍以时间开头。
准备命令通过 `&&` 衔接，失败时不再启动服务；若同一秒创建同名目录，等待一秒后重试即可，不会覆盖已有记录。
终端 A 每次启动时更新 `current-native-tp${NUM_DEVICES}-8003` 目录链接，服务退出后保留该链接和历史日志。
终端 B 在同一容器、同一仓库根目录执行，自动解析该链接，无需每次填写 `SERVE_DIR`。

`--memory-fraction 0.9` 透传为上游 `--gpu-memory-utilization 0.9`：以每卡总显存的 90% 为模型执行预算，
扣除权重、激活及框架统计的其他非 KV 开销后自动规划 KV。这不是当前空闲显存的 90%，也不是直接把 90% 总显存全分给 KV。
默认不传固定 KV 字节数；`service-runtime.json` 的 `kv_cache_memory_bytes=null` 表示自动规划，实际容量以服务启动日志为准。
需要固定容量对照时才添加 `--kv-cache-mib 16384 --reserve-gib 16`；固定值会覆盖比例规划，`--reserve-gib` 只校验参数上限。
`max-model-len=263168` 为 256K 输入加 1K 输出保留长度；预填充仍按 8192 token 预算分块。
自动规划的 KV 也不保证能同时容纳 64 条长请求，服务可能排队或抢占；应先完成所选场景 C1 冒烟，再提高并发。
若出现 `Free memory ... less than desired GPU memory utilization`，是在权重加载前的设备检查失败；
应先处理所选卡的占用。仅修改客户端 `--ep-size` 不会改变服务的实际卡数。

## 2. 终端 B：TP 扫描并发 1～64

使用与服务相同的 Python/vLLM 环境。暂停其他请求，保持服务配置不变。
依次测试 `WORKLOADS` 中选定的负载；每场景每档正式请求数为 `4×并发`，每个 DP engine 显式预热 1 次，正式测量 1 次。
首次执行先把下方 `--concurrency` 改为 `1`，所选场景均成功后，创建新结果目录恢复完整并发扫描。
90% 场景只预热公共前缀，生成 1 token；预热不计入正式吞吐。0% 预热使用独立 salt。
使用 `/v1/completions` 流式请求，temperature=0、seed=0、ignore-eos，不套聊天模板。
客户端并发不等于每步实际 decode batch。

```bash
(
set -euo pipefail
NUM_DEVICES=4
OUTPUT_LEN=1024
WORKLOADS=(1k-1k-p0 16k-1k-p0 64k-1k-p0 64k-1k-p90 256k-1k-p90)
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
BASE_URL=http://127.0.0.1:8003
RESULT_ROOT="$PWD/benchmark-results/batch-throughput"
if ! SERVE_DIR=$(readlink -e "$RESULT_ROOT/current-native-tp${NUM_DEVICES}-8003") || \
   [ ! -s "$SERVE_DIR/service-runtime.json" ]; then
  echo "未找到本轮 native 启动记录，请先按第 1 节启动服务并等待就绪。" >&2
  exit 1
fi
RUN_DIR="$RESULT_ROOT/$(date +%Y%m%d_%H%M%S)-bench-noperm-mixed-nonrouted-fp8-native-tp${NUM_DEVICES}-ep${NUM_DEVICES}-o${OUTPUT_LEN}"
mkdir "$RUN_DIR"
echo "服务记录：$SERVE_DIR/service-runtime.json"
echo "结果目录：$RUN_DIR"
git rev-parse HEAD > "$RUN_DIR/commit.txt"
git status --short > "$RUN_DIR/worktree.txt"

curl -fsS --max-time 30 "$BASE_URL/health"
curl -fsS --max-time 30 -D "$RUN_DIR/models.headers" \
  "$BASE_URL/v1/models" > "$RUN_DIR/models.json"

python -u tools/tests/run_vq2a8_long_context_throughput.py \
  --base-url "$BASE_URL" --model vq2a8 --tokenizer "$MODEL" \
  --tokenizer-mode deepseek_v4 \
  --parallel-mode tp-ep --ep-size "$NUM_DEVICES" --max-num-seqs 64 \
  --concurrency 1 2 4 8 16 32 64 \
  --workloads "${WORKLOADS[@]}" --output-len "$OUTPUT_LEN" \
  --num-warmups 1 --repeats 1 --seed 0 \
  --result-dir "$RUN_DIR" \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --note "nonrouted-fp8; quantization=vq2a8; TP${NUM_DEVICES}/EP${NUM_DEVICES}/DP1; MRV2; FULL_DECODE_ONLY; no DSpark; output=$OUTPUT_LEN; batched_tokens=8192; block=32; APC on; KV=auto; gpu_memory_utilization=0.9" \
  2>&1 | tee "$RUN_DIR/benchmark.log"

)
```

客户端 `NUM_DEVICES` 必须与服务相同；客户端拓扑参数仅记录声明，不会验证或重配服务。实际设备号以服务日志为准。
`SERVE_DIR` 只用于找到 `service-runtime.json`，让测试结果带上服务端的 backend、fusion、execution、代码版本和算子哈希，
不参与推理计算。客户端在开始时解析为固定目录，扫描期间不要重启服务。
当前脚本要求 schema2 启动记录中的算子名称、schema、执行配置、扩展/OPP 与模型元数据哈希完整；旧记录在请求前报错。
比较旧版本基线时，使用对应旧 commit 的服务及测试脚本，分别保留各自的版本、启动记录和产物哈希。
`current-native-tp${NUM_DEVICES}-8003` 只是本地启动记录的入口，不是 HTTP 服务实例证明；绕过本文命令启动的服务不会自动登记。
链接存在不表示服务仍在运行；重启时应重新执行第 1 节以更新记录，并等待服务就绪后再测试。
脚本自动检查每档成功请求数、失败数和每条输出长度；某档失败会停止并保留日志。
模型身份和上下文预检、请求构造以及显式预热不计入正式指标。
服务必须返回缓存 token 明细；90% 场景全部零命中或 0% 场景发生命中时会报错，避免缓存口径失真。

## 3. 结果

脚本打印的 `Results: ...` 固定为 `$RUN_DIR/long-context`。每轮外层 `RUN_DIR` 按时间命名，结果包含：

| 文件 | 内容 |
| --- | --- |
| `summary.csv` | 每场景每并发的输出 TPS、QPS、TTFT/TPOT/E2EL、客户端实际并发、服务端采样并发及实际缓存命中率 |
| `summary.json` | 总体 `complete`、`model_path`；`workloads[]` 下各场景的 `by_concurrency`、`runs` 和峰值 |
| `<场景>/c<C>-r<R>.json` | 每档原始指标、逐请求 token 用量、延迟及服务端采样汇总 |
| `<场景>/c<C>-r<R>.warmup.json` | 该档 salt、各 DP engine 的预热结果 |
| `<场景>/c<C>-r<R>.metrics.jsonl` | 正式阶段 `/metrics` 原始采样 |
| `manifest.json` | 客户端环境、声明的服务拓扑、负载参数和备注 |

提供 `--runtime-record` 后，脚本先读取本轮服务的启动记录，再请求 `/v1/models`，
要求 `vq2a8` 唯一匹配且 `root` 与记录的 `model_path` 相同；原始结果的 `model_id` 记录请求使用的服务名。
不匹配则停止。长上下文脚本还要求 tokenizer 路径与服务的模型 root 一致，并检查实际上下文长度。
`manifest.json` 中的 `server_runtime` 保存启动器选择的 backend/fusion/execution、代码版本、native 构建产物 SHA256，
以及 `serving_config` 中的上下文、B、token 预算、APC、统计与 TP/DP/EP 设置。本轮目录同时保留 `service-runtime.json`、`models.json`。
该文件证明启动器的配置和构建产物，通过 `/v1/models` 只核对模型身份，不能证明当前 HTTP 服务实际执行了指定内核；
`device_execution_verified=false` 仍保留，实际执行需结合服务日志及 NPU 验收。整个扫描期间不要更换服务或权重。

VQ2A8 与 baseline 使用同一测试脚本，以下统计口径通用：

| 指标 | 计算方式与范围 |
| --- | --- |
| E2E 输出 TPS | 正式成功输出 token 总数 / 整轮 HTTP 测量时间，包含排队、prefill、decode 和结果交付 |
| QPS | 正式成功请求数 / 正式测量时间，与 `request_throughput` 同义 |
| TTFT | HTTP 请求发出至首段非空文本到达，包含排队和 prefill |
| TPOT | 首末文本到达间隔 / `(实际输出 token 数 - 1)` |
| 设置并发 | `requested_concurrency`，客户端同时发送请求的上限 |
| 客户端实际并发 | 平均值为正式 HTTP 请求持续时间之和 / 正式测量时间；峰值为请求区间的最大重叠数 |
| 服务端运行/等待并发 | `/metrics` 中各 DP engine 的 running/waiting 分别求和，再统计有效快照的平均值和峰值 |
| 实际前缀缓存比例 | `actual_prefix_cache_ratio`，正式请求缓存 token 总数 / 输入 token 总数，需与目标比例一起报告 |

本节 JSON/CSV 的 `output_throughput` / `median_output_throughput` 及 `peak_measured` 仍是端到端口径，便于与历史结果比较。
不要用整轮耗时减去平均 TTFT 来推算纯 decode TPS：多请求的 prefill 与 decode 可能重叠。
TPOT 排除了本请求首段文本到达前的等待，但仍可能受其他请求的 prefill 干扰；严格纯 decode 使用第 0.1 节。

客户端请求区间包含排队以及最终 usage / DONE 的交付，也包含整轮填充和排空的影响，不等于 NPU 每步 decode batch。
服务端默认每 0.5 秒采样，可能漏掉瞬时峰值；平均值是有效快照的算术平均。
缺失指标、缺少 DP engine 或采样失败会记录为 `server_metrics_status=partial/unavailable`，不补成 0。
正式计时包含 HTTP 传输和响应解析，不包含预热、token 构造和 JSON 序列化。
256K 高并发还需关注压测端 CPU、内存和网络瓶颈；`--timeout` 是单请求 socket 超时，不是整轮扫描时限。

`workload_preset` 保留选定的预设名，`workload` 和目录名反映实际输出长度，JSON/CSV 的 `output_tokens` 记录实际值。
汇总中的 `median_*` 是多轮指标的中位数，本次只有一轮，因此就是该轮结果。
每个场景的 `peak_measured` 只在该场景所有并发档位和重复均成功时生成。
候选峰值建议至少重复 3 次并增加请求数；低并发默认 `4 × 并发` 个请求，P99 仅作短测参考。性能测量不代表答案精度通过。

对比 VQ2A8 与 baseline 时，先保留同并发曲线，再在相同卡数、输入/输出长度、实际缓存命中口径和 SLO 下比较各自最佳 QPS/TPS，
允许各自调优容量、在不同并发处达到峰值。实际缓存命中率差异需单独披露，避免误记为量化或 FFN 收益。
可用 `--max-p99-ttft-ms`、`--max-p99-tpot-ms` 设置延迟门槛；未设置时 `peak_measured_with_slo=null`，
此时 `meets_slo=true` 不表示满足业务延迟要求。
反馈 `summary.json`、`models.json`、`service-runtime.json` 及服务日志即可。

## 4. 完整融合 eager 对照与数值验证

需要隔离图捕获或回放问题时，在第 1 节启动命令中添加 `--enforce-eager`，
保持模型、卡组、容量和完整 FFN 算子一致，重新创建本轮服务记录及结果目录。
客户端备注改为 `eager`；服务记录中 `execution.enforce_eager` 会记录实际选择。
该开关只改变图执行方式，仍调用完整 FFN，不再提供分阶段或 reference 服务路径。

独立数值参考仅存在于测试中：`tests/support/vq2a8_oracle.py` 定义量化和裁剪语义，
NPU 测试以解码后的权重及官方 GMM 对照完整 FFN。按 [NPU 验收指南](vq2a8_npu_ci.md)
检查真实混精专家、动态路由、图桶和整模型 eager/graph 一致性；这些检查不由吞吐压测代替。

## 5. DP 模式：2/4/8 卡吞吐测试

服务端和客户端均使用 `--parallel-mode dp-ep --ep-size "$NUM_DEVICES"`，配置 TP1、DP=EP=`NUM_DEVICES`，
由单个 API 服务向各本地 engine 分配请求。Attention、共享专家等普通层按 DP 复制，routed experts 按 EP 分片，
并非每张卡加载一份完整模型。切换拓扑前先停止占用同一组卡的 TP 服务，等待显存释放。

以下命令默认四卡，采用现有 [DP 整模型验收](vq2a8_npu_ci.md#dp-ep-整模型验收)的每 engine B16 配置，
四卡的全局活动序列上限为 64；下面按 `64/NUM_DEVICES` 设置每 engine B，按 `8192/NUM_DEVICES` 设置 token 预算，保持全局起始预算相同。
两卡为 B32、4096 tokens，四卡为 B16、2048 tokens，八卡为 B8、1024 tokens。目标服务器上的数值、通信和图回放仍需实际验收。

| 参数 | DP 设置 |
| --- | --- |
| 模型执行 | 标准完整 FFN、MRV2、decode 图、eager chunked prefill |
| 拓扑 | TP1、DP=EP=`NUM_DEVICES`，可选 2/4/8，默认四卡 |
| 活动序列上限 | 每 engine `max-num-seqs=64/NUM_DEVICES`，全局最多 64 |
| token 预算 | 每 engine `max-num-batched-tokens=8192/NUM_DEVICES`，合计上限 8192 |
| 上下文与 KV | max-model-len=263168；按每卡总显存预算 0.9 自动规划 KV |
| 缓存与统计 | block size 32；prefix cache、prompt token details、日志统计开启 |
| decode 图桶 | 按每 engine B 自动设置；四卡为 `[1,2,4,8,16]` |
| HTTP 端口与记录入口 | `8005`、`current-native-dp${NUM_DEVICES}-8005` |

DP 模式的非 routed 权重、工作区和图内存占用与 TP 模式不同；相同显存比例不保证相同 KV 字节数或有效 token 容量。
这里的全局上限是配置容量，客户端并发不保证均匀分到各 engine，也不等于每步实际 batch。

### 5.1 终端 A：启动 DP 服务

在仓库根目录执行，使用第 0 节安装的标准 ACLNN 算子。服务目录仍以时间标签结尾，使用带 DP 卡数的记录链接。

```bash
set -o pipefail
NUM_DEVICES=4
DEVICES=4,5,6,7
MAX_MODEL_LEN=263168
MAX_NUM_SEQS=$((64 / NUM_DEVICES))
TOKEN_BUDGET=$((8192 / NUM_DEVICES))
export MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RESULT_ROOT="$PWD/benchmark-results/batch-throughput"
SERVE_DIR="$RESULT_ROOT/serve-noperm-mixed-nonrouted-fp8-native-dp${NUM_DEVICES}-ep${NUM_DEVICES}-b${MAX_NUM_SEQS}-$(date +%Y%m%d_%H%M%S)"
SERVE_LINK="$RESULT_ROOT/current-native-dp${NUM_DEVICES}-8005"
IFS=, read -r -a DEVICE_IDS <<< "$DEVICES"
[ "${#DEVICE_IDS[@]}" -eq "$NUM_DEVICES" ] &&
mkdir -p "$RESULT_ROOT" &&
mkdir "$SERVE_DIR" &&
git rev-parse HEAD > "$SERVE_DIR/commit.txt" &&
git status --short > "$SERVE_DIR/worktree.txt" &&
sha256sum "$MODEL/config.json" "$MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256" &&
echo "服务日志：$SERVE_DIR/serve.log" &&
ln -sfnT "$SERVE_DIR" "$SERVE_LINK" &&

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES="$DEVICES" \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" --no-dspark \
  --parallel-mode dp-ep --ep-size "$NUM_DEVICES" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$TOKEN_BUDGET" --max-num-seqs "$MAX_NUM_SEQS" \
  --memory-fraction 0.9 \
  --block-size 32 --enable-prefix-caching \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8005 \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

### 5.2 终端 B：DP 扫描全局并发 1～64

等待服务就绪后，在同一容器、同一仓库根目录执行。自动读取对应卡数的 DP 启动记录，无需手工填写服务目录。
输入输出长度、预热和重复次数沿用第 2 节；结果格式及启动记录的证据范围见第 3 节。

```bash
(
set -euo pipefail
NUM_DEVICES=4
MAX_NUM_SEQS=$((64 / NUM_DEVICES))
OUTPUT_LEN=1024
WORKLOADS=(1k-1k-p0 16k-1k-p0 64k-1k-p0 64k-1k-p90 256k-1k-p90)
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
BASE_URL=http://127.0.0.1:8005
RESULT_ROOT="$PWD/benchmark-results/batch-throughput"
if ! SERVE_DIR=$(readlink -e "$RESULT_ROOT/current-native-dp${NUM_DEVICES}-8005") || \
   [ ! -s "$SERVE_DIR/service-runtime.json" ]; then
  echo "未找到本轮 DP${NUM_DEVICES} 启动记录，请先按第 5.1 节启动服务并等待就绪。" >&2
  exit 1
fi
RUN_DIR="$RESULT_ROOT/$(date +%Y%m%d_%H%M%S)-bench-noperm-mixed-nonrouted-fp8-native-dp${NUM_DEVICES}-ep${NUM_DEVICES}-b${MAX_NUM_SEQS}-o${OUTPUT_LEN}"
mkdir "$RUN_DIR"
echo "服务记录：$SERVE_DIR/service-runtime.json"
echo "结果目录：$RUN_DIR"
git rev-parse HEAD > "$RUN_DIR/commit.txt"
git status --short > "$RUN_DIR/worktree.txt"

curl -fsS --max-time 30 "$BASE_URL/health"
curl -fsS --max-time 30 -D "$RUN_DIR/models.headers" \
  "$BASE_URL/v1/models" > "$RUN_DIR/models.json"

python -u tools/tests/run_vq2a8_long_context_throughput.py \
  --base-url "$BASE_URL" --model vq2a8 --tokenizer "$MODEL" \
  --tokenizer-mode deepseek_v4 \
  --parallel-mode dp-ep --ep-size "$NUM_DEVICES" --max-num-seqs "$MAX_NUM_SEQS" \
  --concurrency 1 2 4 8 16 32 64 \
  --workloads "${WORKLOADS[@]}" --output-len "$OUTPUT_LEN" \
  --num-warmups 1 --repeats 1 --seed 0 \
  --result-dir "$RUN_DIR" \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --note "nonrouted-fp8; quantization=vq2a8; TP1/DP${NUM_DEVICES}/EP${NUM_DEVICES}; local_B=$MAX_NUM_SEQS; MRV2; FULL_DECODE_ONLY; no DSpark; output=$OUTPUT_LEN; block=32; APC on; KV=auto; gpu_memory_utilization=0.9" \
  2>&1 | tee "$RUN_DIR/benchmark.log"

)
```

### 5.3 扩大 DP4 容量

上述 B16/C64 是起始对照配置，不代表 DP4 的最佳吞吐。若要利用显存探索更高容量，按下表同时修改服务端和客户端，
每次重启服务并生成新的启动记录；同步修改 `SERVE_DIR`、`RUN_DIR` 和 `--note` 中的 batch 标签。

| 每 engine B | 两端 `--max-num-seqs` | 全局活动序列上限 | 客户端 `--concurrency` |
| --- | --- | --- | --- |
| 16 | `16` | 64 | `1 2 4 8 16 32 64` |
| 32 | `32` | 128 | `1 2 4 8 16 32 64 96 128` |
| 64 | `64` | 256 | `1 2 4 8 16 32 64 96 128 192 256` |

每 engine B32/B64 可通过当前启动参数校验，但现有 DP 整模型验收用例的边界是每 engine B16；
更大容量的通信、路由、图回放及显存需要在目标机验证，不能视为已验收配置。
启动器按本地 B 自动扩大图桶，专家路由容量还会乘以 DP 数；这些配置不是 TP4 的 B128/B256。
仅提高客户端 `--concurrency`、不改变服务端 B16 时，全局活动序列上限仍是 64，额外请求会排队。

可先保持每 engine token 预算 2048、总显存预算比例 0.9，再按实测压力分别调优，并记录启动日志中的实际 KV 容量。
两端 `--max-num-seqs` 必须一致；客户端参数只记录服务配置，不会修改或验证正在运行的服务容量。
候选峰值建议增加请求数和 `--repeats` 复测，同时报告平均及 P99 TTFT/TPOT；如有延迟要求，
通过 `--max-p99-ttft-ms`、`--max-p99-tpot-ms` 筛选满足相同 SLO 的吞吐结果。
