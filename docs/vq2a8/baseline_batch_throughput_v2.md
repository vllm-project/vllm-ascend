# 原始 DeepSeek-V4-Flash-0731：吞吐测试 v2

从 `origin/feat/vq2a8_v0.4` 的 `docs/vq2a8/baseline_batch_throughput.md` 移植，来源提交 **`da4c70a47ba79d473b0dc33e45b8bb8d19993c61`**（2026-11-23 拉取）。在当前工作分支运行，不切换推理框架源码。
与 [当前 P0/P90 测试](baseline_batch_throughput_2.md) 并存。本页恢复旧版的执行配置、客户端和五种负载；显存预算按最新要求由源分支的 `0.9` 改为 **`0.8`**。

原版客户端 [run_vq2a8_long_context_throughput.py](../../tools/tests/run_vq2a8_long_context_throughput.py) 及其 `vq2a8_benchmark_common.py`、`vq2a8_benchmark_metrics.py` 依赖在两分支内容相同，v2 直接复用。文件名中的 VQ2A8 不限定模型类型，HTTP 服务名使用 `baseline`，权重为 `/mnt/share/g00872988/DeepSeek-V4-Flash-0731`。

## 1. 与当前版本的关键区别

| 项目 | 当前 baseline_batch_throughput_2.md | 源分支流程 / 本页 v2 |
| --- | --- | --- |
| 编译设置 | 只指定 `FULL_DECODE_ONLY`，未固定 compile mode | `mode=0`，关闭 torch.compile；保留 decode 图 |
| Ascend 图优化 | 未显式关闭 `npugraph_ex`，代码默认开启并按硬件处理 | 显式 `enable_npugraph_ex=false` |
| 调度 | 未显式指定同步/异步 | `--no-async-scheduling` |
| 图捕获桶 | 由框架配置推导 | TP4 固定 `[1,2,4,8,16,32,64]`，DP4 每 engine 固定到 16 |
| CPU 线程 | `OMP_NUM_THREADS=10`，MKL 未固定 | `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` |
| KV / indexer dtype | 显式 FP8 / FP8 | 未显式指定，按当前框架默认值；以服务日志为准 |
| TP4 token 预算 | 当前已改为 8192 | 8192 |
| DP4 token 预算 | 每 engine 8192 | 每 engine 2048，全局 8192 |
| 上下文上限 | 136192 | 263168，覆盖旧版 256K/1K 场景 |
| APC | P0 关闭、P90 开启并清缓存 | 始终开启；P0 独立 `cache_salt`，P90 每档共享 salt |
| 客户端 | `vllm bench serve` + `prefix_repetition` | 原版 HTTP 流式客户端，直接发送精确 token ID 列表 |
| 首个负载 | 4K 输入 / 2K 输出 | 1K 输入 / 1K 输出 |
| 监测 | 官方 CLI 指标；P90 两次缓存快照 | 逐请求用量、缓存命中、真实并发区间及持续 `/metrics` 采样 |

最值得对照的是编译/图优化路径、调度方式和 CPU 线程设置。当前配置只写 `FULL_DECODE_ONLY`，不等于旧版的 `mode=0 + enable_npugraph_ex=false`。这些是性能候选因素，尚无同环境 NPU 对照结果，不能直接断定哪一项造成 TPOT 长尾。
v2 同时恢复多项旧配置，用于先复现旧流程；若性能恢复，再逐项切换定位。1K/1K 与 4K/2K 的结果不能直接比较；两版共有的 **16K/1K、64K/1K** 更适合对照。

源分支未设置 `TASK_QUEUE_ENABLE`、`HCCL_OP_EXPANSION_MODE`、`VLLM_USE_FASTOKENS`。下面仅在服务子进程中清除这三个可能残留的环境变量，交由依赖默认值处理，避免继承上一套命令；这不表示将其强制设为关闭。
本页使用 `set +eu` 和固定命令，不使用 `case` 或显式 `exit`。压测客户端遇到校验失败会停止并返回非零值，由外层脚本记录，交互终端仍可继续使用。

## 2. 固定负载与运行前提

| 场景 | 输入 tokens | 输出 tokens | 公共前缀 tokens |
| --- | ---: | ---: | ---: |
| `1k-1k-p0` | 1024 | 1024 | 0 |
| `16k-1k-p0` | 16384 | 1024 | 0 |
| `64k-1k-p0` | 65536 | 1024 | 0 |
| `64k-1k-p90` | 65536 | 1024 | 58982 |
| `256k-1k-p90` | 262144 | 1024 | 235929 |

默认扫描并发 **1、2、4、8、16、32、64**，每档 **请求数 = 并发 × 4**，每 engine 预热一次、正式测量一次。P90 只预热公共前缀，输出 1 token；P0 预热使用独立 salt。预检、请求构造和预热均不计入正式测量。
使用物理卡 **4,5,6,7**；先停止占用这些卡的其他服务和指向本次端口的其他压测。TP4 与 DP4 分别启动、分别测试。开始测量前确认服务 `Running=0`、`Waiting=0`。

**必须支持 `/tokenize` 和 prompt token details。** 此前官方 CLI 打印的 `/tokenize unavailable, skipping alignment` 在 v2 会变为预检失败，客户端不会静默跳过。先检查当前服务的模型名、接口及服务端错误；不能删除预检来绕过输入长度和缓存统计校验。
原始 checkpoint 的量化方式由框架读取配置，不传 `--quantization vq2a8`。下列命令仅改变启动/压测设置，不恢复源分支的推理实现；容量、图回放和性能仍须 NPU 实测。

## 3. 终端 A：启动 TP4 / DP1 / EP4

以下保留源分支的 TP4 执行参数，显存预算改为 0.8。每次启动记录 commit、模型文件哈希和配置，并更新 v2 专用服务链接。

```bash
set +eu
set -o pipefail
cd /home/g00872988/vllm-ascend-vq2a8
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export BASELINE_MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
RESULT_ROOT="$PWD/benchmark-results/baseline-batch-throughput-v2"
SERVE_DIR="$RESULT_ROOT/serve-official-0731-tp4-ep4-b64-$(date +%Y%m%d_%H%M%S)"
SERVE_LINK="$RESULT_ROOT/current-baseline-tp4-8006"
mkdir -p "$RESULT_ROOT"
mkdir -p "$SERVE_DIR"
git rev-parse HEAD > "$SERVE_DIR/commit.txt"
git status --short > "$SERVE_DIR/worktree.txt"
printf '%s\n' "$BASELINE_MODEL" > "$SERVE_DIR/model-path.txt"
printf '%s\n' 'TP4/DP1/EP4; B64; batched_tokens=8192; context=263168; block=32; APC on; prompt token details on; stats on; KV=auto; gpu_memory_utilization=0.8; port=8006' > "$SERVE_DIR/settings.txt"
sha256sum "$BASELINE_MODEL/config.json" "$BASELINE_MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256"
echo "服务日志：$SERVE_DIR/serve.log"
ln -sfnT "$SERVE_DIR" "$SERVE_LINK"

env -u TASK_QUEUE_ENABLE -u HCCL_OP_EXPANSION_MODE -u VLLM_USE_FASTOKENS \
TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OMP_PROC_BIND=false HCCL_BUFFSIZE=1024 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
python -u -m vllm.entrypoints.cli.main serve "$BASELINE_MODEL" \
  --served-model-name baseline \
  --host 127.0.0.1 --port 8006 \
  --dtype auto --load-format safetensors \
  --tensor-parallel-size 4 --data-parallel-size 1 \
  --pipeline-parallel-size 1 --distributed-executor-backend mp \
  --enable-expert-parallel --expert-placement-strategy linear \
  --api-server-count 1 \
  --max-model-len 263168 \
  --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --gpu-memory-utilization 0.8 \
  --enable-chunked-prefill --enable-prefix-caching --no-async-scheduling \
  --block-size 32 --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --generation-config vllm --seed 0 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64],"max_cudagraph_capture_size":64,"cudagraph_num_of_warmups":1}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false},"enable_cpu_binding":true,"multistream_overlap_shared_expert":true}' \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

## 4. 终端 A：启动 TP1 / DP4 / EP4

先停止 TP4 服务并确认 worker 已退出。DP4 的 `max-num-seqs=16`、token 预算 2048 是每 engine 的限制；四个 engine 合计活动序列上限 64、token 预算 8192。

```bash
set +eu
set -o pipefail
cd /home/g00872988/vllm-ascend-vq2a8
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export BASELINE_MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
RESULT_ROOT="$PWD/benchmark-results/baseline-batch-throughput-v2"
SERVE_DIR="$RESULT_ROOT/serve-official-0731-dp4-ep4-b16-$(date +%Y%m%d_%H%M%S)"
SERVE_LINK="$RESULT_ROOT/current-baseline-dp4-8007"
mkdir -p "$RESULT_ROOT"
mkdir -p "$SERVE_DIR"
git rev-parse HEAD > "$SERVE_DIR/commit.txt"
git status --short > "$SERVE_DIR/worktree.txt"
printf '%s\n' "$BASELINE_MODEL" > "$SERVE_DIR/model-path.txt"
printf '%s\n' 'TP1/DP4/EP4; local_B=16; batched_tokens=2048/engine; context=263168; block=32; APC on; prompt token details on; stats on; KV=auto; gpu_memory_utilization=0.8; port=8007' > "$SERVE_DIR/settings.txt"
sha256sum "$BASELINE_MODEL/config.json" "$BASELINE_MODEL/model.safetensors.index.json" > "$SERVE_DIR/model-files.sha256"
echo "服务日志：$SERVE_DIR/serve.log"
ln -sfnT "$SERVE_DIR" "$SERVE_LINK"

env -u TASK_QUEUE_ENABLE -u HCCL_OP_EXPANSION_MODE -u VLLM_USE_FASTOKENS \
TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OMP_PROC_BIND=false HCCL_BUFFSIZE=1024 \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
python -u -m vllm.entrypoints.cli.main serve "$BASELINE_MODEL" \
  --served-model-name baseline \
  --host 127.0.0.1 --port 8007 \
  --dtype auto --load-format safetensors \
  --tensor-parallel-size 1 --data-parallel-size 4 \
  --data-parallel-size-local 4 --data-parallel-backend mp \
  --pipeline-parallel-size 1 --distributed-executor-backend mp \
  --enable-expert-parallel --expert-placement-strategy linear \
  --api-server-count 1 \
  --max-model-len 263168 \
  --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --gpu-memory-utilization 0.8 \
  --enable-chunked-prefill --enable-prefix-caching --no-async-scheduling \
  --block-size 32 --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --generation-config vllm --seed 0 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16],"max_cudagraph_capture_size":16,"cudagraph_num_of_warmups":1}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false},"enable_cpu_binding":true,"multistream_overlap_shared_expert":true}' \
  2>&1 | tee "$SERVE_DIR/serve.log"
```

## 5. 终端 B：执行 v2 压测

TP4 服务就绪后，先只复测旧版的 1K/1K、C1，便于观察低并发延迟：

```bash
set +eu
cd /home/g00872988/vllm-ascend-vq2a8
bash tools/tests/run_baseline_throughput_v2.sh --concurrency 1 --workloads 1k-1k-p0
```

然后对照两版共有的 16K/1K、C1，或者删除参数执行完整五场景 × 七档并发：

```bash
set +eu
cd /home/g00872988/vllm-ascend-vq2a8
bash tools/tests/run_baseline_throughput_v2.sh --concurrency 1 --workloads 16k-1k-p0
```

```bash
set +eu
cd /home/g00872988/vllm-ascend-vq2a8
bash tools/tests/run_baseline_throughput_v2.sh
```

上面三条压测命令按需要分别运行，不要在不同终端同时运行。完整扫描共 35 组，256K 场景耗时和容量要求更高。
测试 DP4 时，在 [v2 脚本](../../tools/tests/run_baseline_throughput_v2.sh) 顶部将 `MODE=tp4` 改为 `MODE=dp4`、`PORT=8006` 改为 `PORT=8007`、`PARALLEL_MODE=tp-ep` 改为 `PARALLEL_MODE=dp-ep`、`MAX_NUM_SEQS=64` 改为 `MAX_NUM_SEQS=16`；其余命令相同，不需要添加模式分支。

每组会打印 `warmed ... requests, sending ... measured requests` 和正式 QPS、输出 TPS、缓存命中及客户端并发。详细预热结果单独保存；外层 `[BENCHMARK END]` 和 `benchmark-exit.txt` 记录客户端退出码。
v2 客户端不启动本地 vLLM CLI、也不加载推理引擎；它直接请求服务端。此前客户端的插件初始化耗时本就位于官方正式计时之外，不能将减少这些启动日志当作模型 decode 加速。

## 6. 结果与归因

输出目录为 `benchmark-results/baseline-batch-throughput-v2/<时间>-bench-tp4/`（DP4 后缀为 `dp4`）。
外层保存 `benchmark.log`、`benchmark-exit.txt`、客户端 commit/环境和 `server-*` 启动记录；原版客户端结果位于 `long-context/`：

| 文件 | 内容 |
| --- | --- |
| `summary.json` / `summary.csv` | 各负载、各并发的吞吐、延迟、缓存命中及有效性 |
| `<场景>/c<C>-r1.json` | 逐请求用量和时延、客户端并发及服务端采样汇总 |
| `<场景>/c<C>-r1.warmup.json` | 本档 salt、各 DP engine 的预热结果 |
| `<场景>/c<C>-r1.metrics.jsonl` | 正式测量期间的服务端 `/metrics` 采样 |
| `manifest.json` / `models.json` | 客户端环境、声明的拓扑及模型身份 |

检查 `complete=true`、所有组 `valid=true`，并确认实际输入输出长度及缓存命中符合场景。退出码为 0 本身不替代这些检查。P90 的 90% 是目标公共前缀比例，实际命中受块对齐和淘汰影响，以响应中的 `cached_tokens` 为准。
TPOT 使用首个至最后一个文本输出的耗时除以输出 token 数减一；输出 TPS 使用整轮 HTTP 测量时间。客户端并发按精确请求区间统计，服务端 running/waiting 另行采样；二者不等于每步设备 decode batch。
若 C1 测试期间服务端出现大量 running/waiting 请求，先排除其他客户端干扰。若隔离后 v2 与当前流程仍不同，用相同负载逐项恢复 compile/npugraph_ex、调度、CPU 线程和缓存 dtype，并保留对应服务日志；不能仅凭一次 v2 结果认定是 VQ2A8 公共代码回归。
本地已核对源分支客户端一致性；脚本语法和 CPU 验证不代表 NPU 上已达到 20 ms TPOT。
