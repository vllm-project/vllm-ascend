# GLM-5.3-Flash 在 Ascend 上的 MTP 行裁剪与收益验证

## 先选能装下权重的纯 TP 拓扑

目标负载取自 [vLLM #67104](https://github.com/vllm-project/vllm/pull/67104)。固定 DP1、EP 关闭、MTP5、单并发、输入 2 和输出 1024 个 token。每轮预热 4 次，测 32 个请求，随机种子 256，温度 0，忽略 EOS。下例使用 A3 TP16，服务容量 32，测试并发单独指定。

上游用 NVIDIA TP4。按 [A3 部署教程](../docs/source/tutorials/models/GLM5.3-Flash.md) 的 64 GB 逻辑设备估算，TP4 只有 256 GB，按 0.88 比例可用约 225 GB。320B 参数即使平均每参数只占一字节，也约需 320 GB，另有量化参数、部分高精度权重、KV、图和通信工作区。**常见 A3 64 GB 设备不要直接跑 TP4 全量 W8A8。** 先核对实际权重和 HBM，优先试 TP8 纯 TP，放不下则改 TP16 纯 TP。每次调整 TP 都要重测 A/B 两组。不要通过打开 EP 来解决本次对照的显存问题，EP 会回退。TP8/16 属于相同负载的 Ascend 实验，不能与 NVIDIA TP4 横向计算加速比。

## 实现和边界

基线为 vllm-ascend `b917fb47ae6b7582ef557d737cece66f65f4ebb6`。两组使用相同的上游 vLLM、CANN、torch_npu、W8A8 权重、设备和量化参数。仓库记录的上游 main 验证点为 `99330f377dc502ffdfeec5a9912aa884f61cf871`。

1. vLLM 的 `MTPSpeculator.load_draft_model` 在捕图前调用 [set_prefill_rows](../vllm_ascend/models/glm5next/mtp.py)，引用已分配的设备索引。每轮由上游根据请求边界和拒绝数量原地更新。不能用固定步长生成索引。
2. [Ascend MTP Speculator](../vllm_ascend/worker/v2/spec_decode/mtp/speculator.py) 先沿用 Ascend 的注意力元数据过滤和 LM Head 上下文。仅在第一轮 draft prefill 调用中启用当前请求的索引视图，异常退出也会清除。这里的 prefill 是草稿模型的第一步，主模型处于 Decode 时也会执行。
3. [Glm5NextDecoderLayer](../vllm_ascend/models/glm5next/model.py) 对 T 行执行完整 Attention 和 KV 更新。随后对 Attention 输出与 residual 各执行一次 `index_select`。Post-Attention Norm、MoE、Shared Head Norm 仅处理 B 行。B 是本轮请求数或捕图描述符中的请求容量，可能包含 padding。
4. 采样和下一步反馈分别使用返回的两个紧凑张量。位置仍按原始索引取值，采样位置加一。此方案省去上游将结果写回 T 行再取 B 行的往返，避免填充请求重复写第 0 行。后续 draft decode 和 Attention TopK 索引复用保持原逻辑。
5. 仅普通 MRV2 MTP 的 GLM5Next 实现声明此能力。要求索引绑定有效、0 < B < T、纯 TP、无 LoRA。支持 Eager 和 FULL 捕获路径。未绑定、无需采样、PIECEWISE、EP、EPLB、SP、DP/PP/PCP/DCP 多 rank 和其他模型均沿用上游路径。没有增加环境变量或配置开关。更新上游时重点对照 `TargetDependentARSpeculator._prefill` 的采样参数和反馈状态。

以 MTP5 完整验证宽度计算，B=1 时为 6→1，B=4 时为 24→4。只有第一步的后处理减少约 83% 行数。图填充、两次 Gather 和小矩阵效率都会影响实测收益。

### 代码验证

在已安装匹配的 vLLM 和 Ascend 插件的开发环境，从仓库根目录运行以下测试。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/models/test_glm5next_mtp_sp.py \
  tests/ut/worker/v2/test_mtp_step0.py \
  tests/ut/worker/v2/test_speculator.py -k 'mtp or prefill'
```

模型测试覆盖 24 行 Attention、4 行 MoE、重复的填充索引以及原有 SP 行为。Speculator 测试覆盖 6→1、24→4、采样与反馈分离、异常清理和回退。模拟图模式只验证 Python 分支与张量语义。实际 ACL Graph 回放、W8A8 精度和时延必须在 A3 上验证。

## MTP Step 0 diagnostics

To measure the GLM5Next draft prefill graph, merge the following entry into
`--additional-config` on **both** servers before graph capture. Keep the rest
of the launch parameters identical. The baseline needs the same diagnostics
files without the row pruning changes.

```json
{"runtime_config":{"ascend_log":{"debug":["worker.v2.spec_decode.target_dependent_ar.mtp_step0"]}}}
```

Search the worker log for `MTP Step 0`. Only rank 0 collects these measurements.

- `capture` records the actual Attention output and MoE input shapes with temporary
  hooks. A captured graph alone does not prove that a request used it.
- `first replay` identifies a graph used outside dummy runs. Check the live request
  count and token count against the graph capacity. With TP16, MTP5 and a full
  verification batch of one, expect 6 Attention rows, 6 baseline MoE rows and
  1 pruned MoE row. Padding can change these values.
- `replay` reports the median and mean in microseconds for each window of 64
  completed NPU event pairs after 16 warmup replays per shape. Only FULL draft
  prefill replay on the current stream is timed. This excludes target verification,
  subsequent draft steps and work outside the replay call. The logger skips new
  samples when all event pairs are busy. Short runs can end before a full window.

Compare windows with matching live batches and graph capacities. The aggregate
mean or the median of window medians is a local timing metric. Measure end-to-end
throughput separately with diagnostics disabled on both servers.

## A/B 运行方法

A 为上述基线，B 为包含本次修改的版本。在两个独立源码环境分别安装，或在同一可编辑安装中按版本重启服务。确认进程实际导入的路径和 git 提交。两组不能共享同一个运行中的服务。实例使用本机端口 9256，客户端与服务端在同一节点。以 Bash 在 A3 容器中运行，提前分配与 TP 相同数量的空闲逻辑设备。

```bash
MODEL=/models/GLM-5.3-Flash-w8a8
TP=16
npu-smi info
du -ch "$MODEL"/*.safetensors | tail -1
python -c 'import vllm, vllm_ascend; print(vllm.__version__, vllm_ascend.__file__)'
git rev-parse HEAD
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
vllm serve "$MODEL" --host 127.0.0.1 --port 9256 \
  --trust-remote-code --tensor-parallel-size "$TP" --data-parallel-size 1 \
  --quantization ascend --kv-cache-dtype int8 --mamba-ssm-cache-dtype bfloat16 \
  --gpu-memory-utilization 0.92 --max-model-len 1048576 \
  --max-num-seqs 32 --max-num-batched-tokens 8192 --seed 1024 \
  --attention-config.indexer_kv_dtype int8 --safetensors-load-strategy prefetch \
  --additional-config '{"multistream_overlap_shared_expert":true}' \
  --speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":5,"enforce_eager":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

如上述上下文长度使缓存或捕图超出显存，两组统一指定 `--max-model-len 4096`，记录偏差。确认启动日志显示 MRV2、正确 TP、EP 和 SP 关闭。Eager 对照同时在服务端加 `--enforce-eager` 并将投机配置的 `enforce_eager` 改为 true。先验证健康检查和实际生成，再做压测。

```bash
set -euo pipefail
MODEL=/models/GLM-5.3-Flash-w8a8
TP=16
GROUP=A
CASE=main
C=1
N=32
DIR="results/tp${TP}/${CASE}/${GROUP}"
mkdir -p "$DIR"
curl -fsS http://127.0.0.1:9256/health
curl -fsS http://127.0.0.1:9256/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"temperature\":0,\"max_tokens\":32}" \
  > "$DIR/smoke.json"
for RUN in 1 2 3 4 5; do
  vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 9256 \
    --dataset-name random --random-input-len 2 --random-output-len 1024 \
    --max-concurrency "$C" --num-prompts "$N" --num-warmups 4 \
    --trust-remote-code --temperature 0 --ignore-eos --seed 256 \
    --save-result --result-dir "$DIR" --result-filename "run-$RUN.json" \
    | tee "$DIR/run-$RUN.log"
done
```

切换到 B 版本并重启服务，将客户端 `GROUP` 改成 B。不同用例使用不同的 `CASE`，重复实验用新目录。负载不变时比较两组吞吐中位数，同时保留每轮原始结果和波动范围。需要时交换运行顺序再复测，排除温度和后台负载影响。

## 验证矩阵

每行都在同一 TP 下比较 A/B。主测先做 P0，P1 为定位收益或回归的补充实验。

| 优先级 | 用例 | MTP | 执行模式 | 并发 | 输入 / 输出 | 请求数 | 检查重点 |
|---|---|---:|---|---:|---|---:|---|
| P0 | smoke | 5 | FULL Decode | 1 | 固定文本 / 32 | 1 | HTTP 成功、非空文本、确定性输出 |
| P0 | main | 5 | FULL Decode | 1 | 2 / 1024 | 32 × 5 轮 | 对齐上游负载的输出吞吐、TPOT、ITL |
| P0 | trace | 5 | FULL Decode | 1、4 | 2 / 1024 | 各 8 | 单独采集 msprof，核实裁剪生效及回放 |
| P0 | correctness | 5 | FULL Decode | 1、4 | 长短混合 / 128 | 固定 32 条 | 逐请求比对贪心 token、接受长度、padding |
| P0 | aime25 | 5 | FULL Decode | 相同 | AIME25 | 全集 | exact_match、差异题、相同解码上限 |
| P1 | eager | 5 | Eager | 1 | 2 / 1024 | 32 × 5 轮 | 对照图捕获前后的收益 |
| P1 | concurrency | 5 | FULL Decode | 4、8、16 | 2 / 1024 | 各 128 | 观察算子利用率和尾延迟 |
| P1 | depth | 1、3 | FULL Decode | 1、8 | 2 / 1024 | 各 32 | 评估投机深度影响 |
| P1 | fallback | 5 | EP 开启 | 1 | 2 / 128 | 8 | 可选，确认仍走原路径，不计收益 |

AIME25 使用相同版本的 lm-evaluation-harness、同一模板和并发。下例沿用上游客户端参数。若实际上下文或并发需要下调，A/B 同步变更并记录，不能把被截断的输出计为等效精度验证。

```bash
lm_eval run --model local-chat-completions \
  --model_args "base_url=http://127.0.0.1:9256/v1/chat/completions,model=$MODEL,num_concurrent=1024,seed=256" \
  --tasks aime25 --trust_remote_code --apply_chat_template
```

### 主测结果汇总

在客户端结果目录的父目录执行，下例使用 TP16。缺少投机统计、请求失败、输出数不符合预期时先排查。吞吐增幅采用 (B/A − 1) × 100%，时延降幅采用 (1 − B/A) × 100%。不要将不同 TP、不同 MTP 或不同权重结果混在一起。

```python
import json
from pathlib import Path
from statistics import median

root = Path("results/tp16/main")
groups = {}
for group in ("A", "B"):
    rows = [json.loads((root / group / f"run-{i}.json").read_text()) for i in range(1, 6)]
    for r in rows:
        assert r["completed"] == 32 and r["failed"] == 0
        assert r["total_output_tokens"] == 32768 and r["spec_decode_draft_tokens"] > 0
    groups[group] = rows

for key in ("output_throughput", "mean_tpot_ms", "mean_itl_ms", "mean_ttft_ms",
            "spec_decode_acceptance_rate", "spec_decode_acceptance_length"):
    a, b = ([r[key] for r in groups[g]] for g in ("A", "B"))
    print(key, "A", median(a), (min(a), max(a)), "B", median(b), (min(b), max(b)))
    if key == "output_throughput":
        print("throughput gain %", 100 * (median(b) / median(a) - 1))
    elif key.endswith("_ms"):
        print("latency reduction %", 100 * (1 - median(b) / median(a)))
```

用 msprof 查看 MTP 层的 Attention 行数、两次 IndexSelect、Post-Attention Norm、Router、GMM、Shared Head Norm 和 TP AllReduce。GMM 按专家路由后的形状受 TopK 和对齐影响，应优先用 Norm 输入确认 T→B。检查后续 draft decode 没有多余裁剪。若接受率或输出变化，先排查拒绝索引、W8A8 舍入和图回放，不把差异直接算作算子优化收益。单独采集的 profiling 数据不参与主测。上游报告的 4.2% 不作为 Ascend 验收阈值。
