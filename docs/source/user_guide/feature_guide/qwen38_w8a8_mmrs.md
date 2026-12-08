# Qwen3.8-27B W8A8 MMRS

为 dense `qwen3_5_text` 的动态 INT8 输出投影接入 MatMul + ReduceScatter，
使用 `torch_npu.npu_mm_reduce_scatter_base`，显式选择 `comm_mode="aiv"`。
本 PR 的适配与性能验证目标为 Qwen3.8-27B W8A8，35B/397B MoE 不在范围内。

## 接线与门槛

实际测试权重的主模型包含 64 个 INT8 FFN `down_proj` 和 16 个 INT8
Full Attention `o_proj`，共 80 个量化 MMRS；48 个 GDN `out_proj` 为 BF16，
保持原 BF16 路径。动态激活使用 per-token scale，INT8 权重使用 per-channel
scale，支持已加载的 ND/NZ 权重，输出保持原 SP 分片及 dtype。

量化融合限定 TP2/TP4、PP1、FlashComm dense SP，无 bias、LoRA、PCP/DCP、
layer scaling 或其他投影 custom op。TP8 不安装量化 MMRS；原 BF16 路径的
TP 支持不变。运行时保留 A2/A3 硬件能力及原生量化接口检查，本次性能证据仅覆盖 A3。

27B dense 的 MMRS 和 QKV AGMM 使用同一个 **M≥2048** 门槛。
MMRS 在补齐 ReduceScatter 行之前读取实际输入行数；FFN 输入可能已由
之前的 SP AllGather 补齐。M 表示矩阵输入行数，不表示上下文长度。
prefill、混合批次和图捕获采用同一 shape 判断，小 M 保留普通量化投影和 RS。
已测 C8/C32 纯 decode 不满足门槛；本 PR 不声明纯 decode 性能收益。

融合时补齐 INT8 激活及对应 token scale，按 rank-local scale 反量化部分积后归约。
每次读取当前层权重和 scale，不缓存额外权重副本。投影在融合和回退时都接管 RS，
decoder/MLP 跳过对应外层 collective。collective 失败时直接传播异常。

## 启动

启用 FlashComm1 后，符合条件的量化投影自动选择 AGMM/MMRS。以下示例启用 dense SP，
与本次性能实验的主要模型参数一致；TP4 时改为四个逻辑设备及 `--tensor-parallel-size 4`：

```bash
ASCEND_RT_VISIBLE_DEVICES=8,9 vllm serve /models/Qwen3.8-27B-w8a8 \
  --served-model-name qwen38-w8a8 \
  --quantization ascend --dtype bfloat16 --trust-remote-code \
  --language-model-only --tensor-parallel-size 2 \
  --max-model-len 16384 --max-num-batched-tokens 8192 --max-num-seqs 32 \
  --gpu-memory-utilization 0.65 --no-enable-prefix-caching \
  --additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"enable_npugraph_ex":false}}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,8,32]}' \
  --host 127.0.0.1 --port 18038
```

Prefill/mixed 使用 eager，decode 使用 Full 图。`--enforce-eager` 会关闭图，
需要与本次测量一致时应采用上面的编译配置。仅测 eager prefill 时可另行使用该选项。
使用原生 torch_npu 融合接口，不依赖额外融合算子包。

没有额外的量化融合配置项。关闭 FlashComm1 则使用普通模型路径。
`Layer W8A8 MMRS fused path active for ...` 是首次命中融合分支的日志，
启动 profile 也可能触发，不能用它代替实际请求路径和性能验证。

## 验证结果

2026-12-08 的真实权重组合测量中，M=2048–8192、C1、输出 1 token 的
prefill TTFT 加速比为 TP2 **+1.97%–+3.53%**、TP4 **+2.37%–+4.46%**。
自然文本 C32 端到端 output tokens/s 分别提升 **2.33%**、**1.77%**。
这些数值为 AGMM+MMRS 组合结果，完整对照和指标定义见
[Prefill 与端到端报告](qwen38_w8a8_dense_m_threshold.md)。

自动接入版本的相关 Linux CPU UT 489 项通过；此前测量版本的双卡 NPU 数值测试 10 项通过。
覆盖 M 边界、
TP8 量化回退、BF16 TP8 保留、通信归属、ND/NZ、padding 和 rank-local scale。
算子容差为 `rtol=0.02, atol=0.125`，完整任务精度评测仍待完成。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/test_agmm.py tests/ut/ops/test_mmrs.py \
  tests/ut/patch/worker/test_patch_qwen3_5_sp.py \
  tests/ut/device/test_device_op.py tests/ut/device/test_hardware_profile.py \
  tests/ut/test_ascend_config.py

pytest -q -s tests/e2e/pull_request/two_card/ops/test_agmm.py \
  tests/e2e/pull_request/two_card/ops/test_mmrs.py
```
