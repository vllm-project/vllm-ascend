# Baseline / VQ2A8 单步 decode profiling

用于定位 TPOT 差异。下面两组命令分别加载真实模型，完成启动、图捕获、真实请求的 prefill 和
decode 预热，然后在每个 TP rank 上只保存 **一个 decode iteration**。
batch=64 表示这一步为 64 条请求各生成一个 token；TP4 会产生 4 份 rank trace，属于同一步。

只需 decode TPS 时，使用[无 profiler 的 throughput 模式](vq2a8_batch_throughput.md#01-只测-decode-tps)。
以下命令省略 `--mode`，仍默认执行单步 profile，不报告 decode TPS。

## 1. 运行

在已经能正常运行吞吐测试的 Ascend 环境执行。VQ2A8 需要已安装当前源码的完整 FFN ACLNN 算子；
采集工具会复用启动工具的制品检查。先停止占用所选设备的推理服务，在仓库根目录依次执行下面两组命令。
VQ2A8 统一使用 `20261113-scale13zero` 副本，转换工具见 [scale repack](../../tools/repack_vq2a8_scales.py)；
省略 `--model` 时工具也使用该路径。Baseline 仍使用原始 0731 权重。

### 1.1 Baseline

```bash
python -m tools.profile_vq2a8_decode \
  --variant baseline \
  --model /mnt/share/g00872988/DeepSeek-V4-Flash-0731 \
  --devices 4,5,6,7 \
  --batch-size 64 --input-tokens 1024 --warmup-decode-steps 8 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --max-model-len 263168 --kv-cache-mib 16384 \
  --output-dir "$PWD/benchmark-results/decode-profile/$(date +%Y%m%d_%H%M%S)-baseline-tp4-b64"
```

### 1.2 VQ2A8

```bash
python -m tools.profile_vq2a8_decode \
  --variant vq2a8 \
  --model /mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero \
  --devices 4,5,6,7 \
  --batch-size 64 --input-tokens 1024 --warmup-decode-steps 8 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --max-model-len 263168 --kv-cache-mib 16384 \
  --output-dir "$PWD/benchmark-results/decode-profile/$(date +%Y%m%d_%H%M%S)-vq2a8-tp4-b64"
```

### 1.3 配置与调整

Baseline 使用原始 checkpoint 的量化配置，VQ2A8 使用 `quantization=vq2a8` 的标准完整 FFN 算子和 decode 图。

均使用 MRV2、`FULL_DECODE_ONLY`、非异步调度、无 DSpark、无 prefix cache。
默认 `max-num-seqs=64`、prefill token budget=8192、KV cache=16 GiB/worker、block size=32。
默认保留当前吞吐配置的路径差异：baseline 开启 DSA 和 shared-expert multistream，VQ2A8 两者关闭；二者均开启 CPU binding。
因此比较的是这两种部署路径，不能把所有差异都归因于量化位宽。

建议先对比 B1，再对比 B64：前者便于观察固定开销，后者更接近当前高并发 TPOT 问题。

```bash
# 使用上面的默认权重及配置，仅将实际 batch 改为 1；结果目录自动生成
python -m tools.profile_vq2a8_decode --variant baseline --devices 4,5,6,7 --batch-size 1
python -m tools.profile_vq2a8_decode --variant vq2a8 --devices 4,5,6,7 --batch-size 1
```

可修改的常用参数（两种模型使用相同参数；修改 batch 或设备数时，也相应调整结果目录名称）：

- `--devices` 支持 1、2、4、8 个不同设备 ID，数量决定 TP/EP，DP 固定为 1。单卡仍需足够 HBM。
- `--batch-size` 是采集时实际运行的请求数，范围 1～64，不是 HTTP 排队并发。
- `--input-tokens` 是精确输入长度。相同词表配置下，两种模型使用相同随机种子生成相同 token ID 输入。
- `--warmup-decode-steps` 默认 8：每条请求至少已完成 8 个 decode step 后才允许采集。
  分块 prefill 时早到达 decode 的请求可能已多执行几步，实际位置记在结果中。
- `--max-num-seqs` 默认 64，决定图捕获桶上限；只测 B1 且想减少启动图捕获时，两边都加 `--max-num-seqs 1`。
- `--max-num-batched-tokens` 默认 8192，`--max-model-len` 默认 263168。
- `--output-dir` 必须是新目录，避免旧 trace 混入；不指定时自动生成带时间戳的目录。
- `--dry-run` 只输出计划，不加载权重或访问 NPU；`--help` 查看参数。
- `--dsa-overlap` / `--no-dsa-overlap`：显式选择 DSA attention 多流重叠，并写入启动配置。
  VQ2A8 的开启范围为 MRV2、DP=1、无 DSpark，仍使用完整 FFN；默认关闭，需在目标 NPU 上验证正确性和收益。
- `--shared-expert-overlap` / `--no-shared-expert-overlap`：baseline 可做消融；VQ2A8 仍不支持开启。

直接使用 `vllm serve` 启动 GS32 时，eager 和 full graph 都需在 `additional_config` 中显式设置
`"multistream_dsv4_dsa_overlap": false` 或 `true`，避免继承 Ascend 的通用默认值。
本页 profiling 工具和 `tools/serve_vq2a8.py` 会自动写入该字段。

### 1.4 多流对照

下面使用默认权重路径，固定 TP4、B1 和 token 位置，每条命令自动创建新目录。
先运行 baseline 的四个组合，再比较 VQ2A8 的 DSA 开关；每份结果仍只保存一个 decode。
建议每组重复 3 次，再将 `--batch-size 1` 改为 `--batch-size 64` 独立验证 B64。

```bash
python -m tools.profile_vq2a8_decode --variant baseline --devices 4,5,6,7 --batch-size 1 --dsa-overlap --shared-expert-overlap
python -m tools.profile_vq2a8_decode --variant baseline --devices 4,5,6,7 --batch-size 1 --no-dsa-overlap --shared-expert-overlap
python -m tools.profile_vq2a8_decode --variant baseline --devices 4,5,6,7 --batch-size 1 --dsa-overlap --no-shared-expert-overlap
python -m tools.profile_vq2a8_decode --variant baseline --devices 4,5,6,7 --batch-size 1 --no-dsa-overlap --no-shared-expert-overlap
python -m tools.profile_vq2a8_decode --variant vq2a8 --devices 4,5,6,7 --batch-size 1 --no-dsa-overlap
python -m tools.profile_vq2a8_decode --variant vq2a8 --devices 4,5,6,7 --batch-size 1 --dsa-overlap
```

以 `summary.json` 的 `actual_batch_size` 和 `before`/`after` 为准；目录名、`max-num-seqs` 都不能证明实际 batch。
默认 B1 预热后通常采集第 10 个输出 token；分块 prefill 下以每条请求的实际位置为准。
相同输入哈希不保证两模型此前生成的 token 或专家路由相同。

消融用于归因，正式性能对比仍采用各模型经过验证的最佳配置。
无 profiler 验证时，在原有 `python tools/serve_vq2a8.py ...` 命令中添加 `--dsa-overlap`，
其余启动和吞吐参数保持一致；对照使用 `--no-dsa-overlap`。服务记录会保存该选择。
首次启用前应在目标设备验证图回放、输出正确性和长上下文，再检查 TPOT 与吞吐是否改善。

四卡 DSA 正确性验收命令如下，模型使用本节路径，算子使用标准安装：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 python -m pytest -sv \
  tests/e2e/nightly/test_vq2a8_gs32_dsa_overlap.py \
  --vq2a8-model /mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
```

该测试依次加载 eager/graph × DSA 关/开四种配置，比较生成 token 和 logprobs，
覆盖 B1/B3/B64、短输入与 16K 输入、请求完成后的图桶切换及缓存复用。
迁移新算子后先重建标准扩展与 ACLNN 包，并通过正确性验收后再采集 profile。

## 2. 输出和分析

终端打印 `DECODE_PROFILE_DIR`，默认目录位于 `benchmark-results/decode-profile/`，已被 Git 忽略。
各 worker 只写原始采集数据；引擎退出后，主进程离线解析所有 rank，再检查 trace 是否导出完整。

- `summary.json`：状态、`captured_decode_steps=1`、实际 batch、每条请求采集前后的 token 数、
  输入 token ID 哈希、设备、代码版本、启动配置、软件版本；VQ2A8 还包含 native 制品标识。
- `traces/*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json`：用 MindStudio Insight 打开时间线。
- 同目录的 `kernel_details.csv`、`op_statistic.csv`：查看 kernel 明细与算子统计，具体文件依 profiler 版本而定。

旧版本若报 `The profiling data cannot be parsed during the daemon process`，可先尝试解析已有原始数据，
无需重新加载模型。将 `PROFILE_DIR` 换成本轮结果目录：

```bash
PROFILE_DIR="$PWD/benchmark-results/decode-profile/20261114_201454-vq2a8-tp4-b64"
python -c 'import sys; from torch_npu.profiler.profiler import analyse; analyse(sys.argv[1])' "$PROFILE_DIR/traces"
find "$PROFILE_DIR/traces" -name trace_view.json -size +0c -print
```

TP4 应有 4 份非空 trace。离线解析不会改写原来的 `summary.json`；还需确认该文件已记录
`captured_decode_steps=1`，每条请求的 `computed_tokens` 和 `output_tokens` 前后均增加 1。
如果原始数据缺失或某个 rank 仍解析失败，应使用修复后的工具重新采集。

对比时先确认两边 `prompt_token_ids_sha256` 相同、实际 batch 和 `before` 中的上下文位置可比，
再对齐各 rank 的实际 decode 区间。启动配置启用图回放，实际 replay 事件以 trace 为准。

优先查看：

| 观察对象 | 下一步优化方向 |
| --- | --- |
| routed FFN / VQ2A8 完整融合 kernel 的耗时 | 检查融合算子的访存、矩阵计算、专家负载分布 |
| dispatch/combine、HCCL 及 rank 间等待 | 检查通信占比、计算通信重叠、慢 rank |
| attention、indexer、非 routed 层 | 判断主要耗时是否已经转移到共同路径 |
| 图回放前后 worker CPU 下发、设备空隙、同步 | 检查 host 开销、同步点和图覆盖范围 |

多 stream 会重叠，不能直接把所有 kernel 时长相加当作 decode 延迟，也不能把 4 个 rank 相加。
重点看最慢 rank 和关键路径。

这是固定 batch 的离线算子剖析。trace 还会包含 profiler 控制、设备同步等边界开销，
且关闭文本反解码；**不要把整个 trace 时长当作线上 TPOT**。
它不包含 HTTP 排队、EngineCore 的 CPU 调度 trace 和持续到达请求的 prefill/decode 混跑。
优化后的收益仍使用 [吞吐测试](vq2a8_batch_throughput.md) 在关闭 profiler 时验证。

## 3. 内网结果转为文本

在内网仓库根目录执行，替换为两轮实际结果路径。工具仅使用 Python 标准库，不需要加载模型或 NPU。

```bash
BASE=/path/to/baseline-profile
VQ=/path/to/vq2a8-profile
python -m tools.summarize_vq2a8_decode_profile "$BASE" "$VQ" --top 20 > decode_profile_text.txt
cat decode_profile_text.txt
```

将文本复制出来即可。摘要包含实际 batch/token 位置、配置差异、各 rank 算子累计及 step 统计、
Fill/量化/FFN 等重点任务与可用的 CPU/API 字段；缺少文件或字段会明确提示。
`--top` 限制每组展示条数，累计值仍来自完整算子表；需要更多行时调大此值。

需要时间线摘要时加 `--trace`：

```bash
python -m tools.summarize_vq2a8_decode_profile "$BASE" "$VQ" --top 20 --trace --max-trace-mib 64 > decode_profile_text.txt
```

超过大小限制的 trace 会跳过。重叠和内部间隙只描述工具识别出的设备任务区间，
不直接等于关键路径、CPU 空闲或可消除的 TPOT；具体范围和缺失信息以输出说明为准。
`step_trace_time.csv` 的 `Overlapped` 是通信与计算重叠，不能用它否定两个计算流之间的重叠。
`Fill` 的名称和次数也不能单独证明来源，需要结合形状、stream 和调用关联确认。
