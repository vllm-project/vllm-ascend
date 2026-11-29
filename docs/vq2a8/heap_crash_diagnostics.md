# VQ2A8 16K 混合调度崩溃定位

`serve.md` 的首个错误是 `corrupted size vs. prev_size while consolidating`，随后 Worker 以 `-6` 退出。
本页用于定位原生内存损坏，尚未证明或修复根因。诊断数据不用于比较吞吐、TTFT 或 TPOT。

针对同步后仍在 gather 启动路径崩溃的情况，可执行 [gather 对照实验](gather_ab.md)，自动运行两组并保存对比报告。

保持 TP4+EP4、MRV2、8192 token 预算、64 条活动序列、关闭 DSpark。
先用日志中的 `memory-fraction=0.8` 复现。每次更换诊断档位或比较直接/连续用例时，都重新启动服务。
所有命令在 Bash 中执行，使用现有安装环境，不升级依赖。

## 1. 终端 A：启动同步诊断服务

先停止上一次诊断服务，再执行整段命令，为本轮创建新的结果目录。

```bash
set -euo pipefail
cd /home/g00872988/vllm-ascend-vq2a8
MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
RUN_DIR="$PWD/benchmark-results/heap-diagnostics/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_DIR" "$PWD/benchmark-results/heap-diagnostics/current"
ulimit -c unlimited
cat /proc/sys/kernel/core_pattern > "$RUN_DIR/core_pattern.txt"
git rev-parse HEAD > "$RUN_DIR/commit.txt"
git status --short > "$RUN_DIR/worktree.txt"
python -m pip freeze > "$RUN_DIR/packages.txt"

TMPDIR=/tmp VLLM_RPC_BASE_PATH=/tmp \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_SERVER_DEV_MODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u tools/serve_vq2a8.py \
  --model "$MODEL" --no-dspark --parallel-mode tp-ep --ep-size 4 \
  --max-model-len 136192 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --memory-fraction 0.8 --block-size 32 --no-enable-prefix-caching \
  --enable-log-stats --enable-prompt-tokens-details \
  --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 \
  --diagnostics-dir "$RUN_DIR/workers" \
  --diagnostics-sync \
  --runtime-record "$RUN_DIR/service-runtime.json" \
  --host 127.0.0.1 --port 8003 \
  2>&1 | tee "$RUN_DIR/serve.log"
```

命令已加入 `--diagnostics-sync`，在每个被记录阶段前后等待 NPU 完成，并核对设备块数、请求映射和 slot 索引边界。
上一轮 `20261129_122441` 未开启同步，只记录 CPU 调用进度；本轮用来区分前序异步操作、设备元数据和当前阶段的问题。
同步会改变执行时序，因此即使不再崩溃，也不能认定问题已解决。
启动预热和图捕获期间不做这些阶段检查；纯 decode 图回放记录为 `decode_graph`，采样记录为 `sample_tokens`。
当前诊断只支持 TP 模式，DP、PP、PCP、DCP 均为 1。

## 2. 终端 B：复现并保存 Markdown 摘要

等待终端 A 的服务启动完成后执行。客户端正常完成或报错退出后，都会生成本轮 Markdown 摘要，
保存在 `docs/vq2a8/vq2a8-heap-运行时间-提取时间.md`。手动中断客户端时，可执行第 3 节的单独提取命令。

```bash
(
  set -e
  cd /home/g00872988/vllm-ascend-vq2a8
  RUN_DIR=$(readlink -f benchmark-results/heap-diagnostics/current)
  BENCH_STATUS=0
  python -m tools.reproduce_vq2a8_heap \
    --runtime-record "$RUN_DIR/service-runtime.json" \
    --output "$RUN_DIR/direct16k" \
    --scenario direct16k --concurrencies 1 2 --decode-tokens 1024 --require-mixed \
    || BENCH_STATUS=$?
  python -m tools.summarize_vq2a8_heap "$RUN_DIR" \
    -o "$PWD/docs/vq2a8/vq2a8-heap-$(basename "$RUN_DIR")-$(date +%Y%m%d-%H%M%S).md"
  exit "$BENCH_STATUS"
)
```

使用官方 `vllm bench serve` 的 `prefix_repetition`，每档正式请求数为 `4×并发`，重复一次。
本轮固定输出 1024 tokens，保留上一轮触发崩溃时的请求轮换过程。
每档先清缓存、预热，再发送正式请求。`--require-mixed` 要求四个 rank 都实际记录到
“有历史 KV 的 8191-token prefill + 1-token decode”；仅请求成功、未出现该形状时会返回失败，避免误判覆盖。

要还原此前先测 4K 再测 16K 的顺序，重启服务后执行：

```bash
RUN_DIR=$(readlink -f benchmark-results/heap-diagnostics/current)
python -m tools.reproduce_vq2a8_heap \
  --runtime-record "$RUN_DIR/service-runtime.json" \
  --output "$RUN_DIR/4k-then16k" \
  --scenario 4k-then16k --concurrencies 1 64 --require-mixed
```

这里的 `1 64` 用于复现日志中已出现的较大请求队列；如果原客户端选了别的并发，改成原值。
4K 输出 2048 tokens，16K 输出 1024 tokens。服务端的 `Running: 2` 不等于客户端并发 2。

16K 定位完成后，再用新启动的服务验证长输入：

```bash
RUN_DIR=$(readlink -f benchmark-results/heap-diagnostics/current)
python -m tools.reproduce_vq2a8_heap \
  --runtime-record "$RUN_DIR/service-runtime.json" \
  --output "$RUN_DIR/64k" --scenario 64k --concurrencies 1 2
```

128K/P90 需要将服务端改为 `--enable-prefix-caching` 后重启，然后运行：

```bash
RUN_DIR=$(readlink -f benchmark-results/heap-diagnostics/current)
python -m tools.reproduce_vq2a8_heap \
  --runtime-record "$RUN_DIR/service-runtime.json" \
  --output "$RUN_DIR/128k-p90" --scenario 128k-p90 --concurrencies 1 2
```

P90 先预热 117964-token 共享前缀，再发送总长 131072-token 的输入。
实际命中受缓存对齐影响；脚本的请求完成状态不单独证明 90% 命中。下方 NPU 回归会检查确实发生前缀复用。
加 `--dry-run` 可以只查看客户端命令。

## 3. 如何读结果

每个客户端目录的 `summary.json` 在每轮开始、完成或失败时更新，保留之前已经完成的轮次。
其中 `rank_traces` 记录本轮各 rank 的最后阶段及 prefill、decode、`1+8191` 覆盖数。
`mixed_observed_on_all_ranks=true` 才说明四个 rank 都遇到过目标形状。
如果进程被强制杀死，汇总可能停在 `running`；Worker 的逐行日志仍可直接读取。

每个 Worker 保存：

- `rank*-pid*.jsonl`：调度形状、块表边界、指针、阶段进入/退出和同步位置。每条立即 flush，不记录完整 prompt。
- `rank*-pid*.faults.log`：Python 异常回溯，以及致命信号发生时尽可能保存的线程栈。
- `*.runtime.json`：包版本、实际模块路径、CANN 版本文件、运行配置；安装记录未提供的版本会保留为空。
- `*.maps`、`*.core_pattern`：动态库映射与系统 core dump 配置。

同步档中，最后停在 `sync_before`，表示进入当前阶段前的在途操作可能失败；停在 `sync_after`，重点查当前阶段提交的操作。
`begin` 没有 `end` 只能定位故障暴露区间，不能单凭它认定内存最早就在该阶段损坏。
若出现 `Block-table overflow`、`Stale block count` 或 `Slot reads beyond assigned blocks`，保留该 rank 的完整日志。

卡住时可从文件名取得 Worker PID，只向该进程发送 `kill -USR2 <PID>`，线程栈会写入对应 `faults.log`。
Python 3.11 的 faulthandler 不提供完整 C++ 回溯。原生堆损坏仍需系统 core dump；`ulimit` 放开后是否保存、保存在哪里取决于记录的 `core_pattern` 和系统限制。
若系统使用 systemd-coredump，可执行：

```bash
WORKER_PID=144586  # 改为本次崩溃的 Worker PID
coredumpctl info "$WORKER_PID"
coredumpctl debug "$WORKER_PID"
# 在 gdb 中：
# set pagination off
# thread apply all bt full
# info sharedlibrary
```

结果较大时，用标准库脚本生成一个 Markdown 摘要，无需重新测试：

```bash
cd /home/g00872988/vllm-ascend-vq2a8
RUN_DIR=$(readlink -f benchmark-results/heap-diagnostics/current)
python -m tools.summarize_vq2a8_heap "$RUN_DIR" \
  -o "$PWD/docs/vq2a8/vq2a8-heap-$(basename "$RUN_DIR")-$(date +%Y%m%d-%H%M%S).md"
```

发送生成的 `.md` 文件即可。默认最多 256 KiB，包含启动配置、每轮完成情况、首个错误附近的日志、
各 rank 的目标形状计数、最后调度与执行阶段、线程栈、版本及相关动态库映射。
日志带原文件行号；缺失文件、损坏行和截断内容会明确标注。线程栈优先提取 `Current thread`；
源文件没有该线程时会明确说明，无法从摘要恢复源文件未记录的栈。
摘要整理实际日志，不会自动给出根因结论。上一轮的人工分析见
[20261129_122441 分析结论](vq2a8-heap-20261129_122441-analysis.md)。

普通诊断与同步诊断可以合并；将下面两个目录改为各自的实际时间戳路径：

```bash
python -m tools.summarize_vq2a8_heap \
  benchmark-results/heap-diagnostics/20261129_120000 \
  benchmark-results/heap-diagnostics/20261129_130000 \
  -o /tmp/vq2a8-heap-comparison.md
```

`current` 只指向最近一次服务。摘要中的 Worker 计数覆盖整个服务生命周期，客户端计数只覆盖对应测试运行。
脚本逐行读取大日志，不修改原始结果，也不会覆盖已有输出文件。需要更长摘录时可加 `--max-kib 512`。
保留整个 `RUN_DIR` 和 Triton 缓存，以便后续按摘要中的行号补查原文、对应 core 中的 launcher。

## 4. NPU 回归

新增用例分别启动真实权重的 TP4 服务，检查 16K 混合分块、64K、128K/P90，以及长输入后的短请求恢复。
每条生成 10 tokens，检查输出长度、有限 logprob；16K 要求命中 `1+8191`，P90 要求实际 cached tokens 大于零。

```bash
cd /home/g00872988/vllm-ascend-vq2a8
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
pytest -sv tests/e2e/nightly/test_vq2a8_heap_diagnostics.py \
  --vq2a8-model /mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
```

运行前停止占用这四张卡的诊断服务。CPU 单测只验证诊断逻辑与客户端流程；真实权重的执行结果以该服务器上的回归为准。
