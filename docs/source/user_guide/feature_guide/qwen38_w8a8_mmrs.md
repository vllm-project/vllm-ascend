# Qwen3.8 W8A8 MMRS 接入与验证

## 接入范围

目标 checkpoint 为 `Eco-Tech/Qwen3.8-27B-w8a8`，复用 `qwen3_5_text`
Decoder。公开的 `quant_model_description.json` 将输出投影标记为
`W8A8_DYNAMIC`。本实现覆盖 GDN `out_proj`、Full Attention `o_proj`
及 Dense FFN `down_proj`，将 INT8 矩阵乘、反量化和 ReduceScatter 交给
`npu_mm_reduce_scatter_base`，由底层执行计算通信流水。

公开配置为 hidden size 5120、64 层、最大位置 262144。TP=2 时输出投影的
局部 K 为 3072，FFN down projection 的局部 K 为 8704；算子真机测试包含这两组尺寸。

本次服务器上的 `/mnt/weight/Qwen3.8-27B-w8a8` 与公开版本存在量化差异：
实际 safetensors 中 48 层 GDN `out_proj` 为 BF16，16 层 Full Attention
`o_proj` 和 64 层 MLP `down_proj` 为 INT8/W8A8_DYNAMIC。因此该目录的
主模型可接入 80 个量化输出投影，GDN 保留原 BF16 路径。已停止另行下载，
未修改该权重目录。

运行条件为 A2/A3、TP=2/4/8、PP=1，以及启用 dense SP。
激活使用 per-token scale，权重使用 per-channel scale；融合接口显式传入
`comm_mode="aiv"`。已加载的 INT8 权重为 `[K, N]`，支持 ND/NZ，直接传入，
不重复转置。每次读取当前权重 scale，避免权重更新后使用过期的 FP32 副本。

输出始终为原 SP token 分片。融合路径补齐 INT8 激活的 token 行及对应 scale；
回退路径沿用量化方法，再执行 RS。Decoder 和 MLP 在投影接管 RS 后不再重复归约。
GDN core、状态缓存和输入投影的行为保持原实现。

以下情况保留回退或原投影：decode、混合批次、空输入、不支持的 shape/layout、
静态 W8A8、FP8、LoRA、PCP/DCP、layer scaling，以及已安装其他 custom op 的投影。
旧版 torch_npu 未提供量化 scale 参数时回退。融合 collective 发出后若失败，
直接传播异常，避免额外发起 collective 导致各 rank 顺序不一致。

## 环境与启动

2026-12-01 在目标服务器独立确认：A3 `Ascend910_9362`、aarch64、
CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7。
宿主机实际 `npu-smi` 为 25.5.1，与此前提供的 26.0.rc1 不同。
容器 `lsh_main_1123` 使用 A3 r148 镜像；原参考命令中的 A5 镜像未采用。

接入开关使用 Ascend 的类型化配置
`ascend_compilation_config.fuse_quantized_mm_reduce_scatter`，默认关闭。
r148 配套的 vLLM 已移除上游 `PassConfig.fuse_gemm_comms`，原接入方式
曾在参数解析阶段被拒绝；现已改用 Ascend 配置，并在服务器通过 321 项相关单测。
无需修改上游 vLLM 配置类。

在已安装本仓库代码的 Ascend 容器中，从 `/workspace` 启动：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 vllm serve /models/Qwen3.8-27B-w8a8 \
  --served-model-name qwen38-w8a8 \
  --quantization ascend --dtype bfloat16 --trust-remote-code \
  --language-model-only \
  --tensor-parallel-size 2 --max-model-len 8192 \
  --max-num-batched-tokens 4096 --max-num-seqs 32 \
  --gpu-memory-utilization 0.80 --no-enable-prefix-caching \
  --additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_quantized_mm_reduce_scatter":true,"fuse_quantized_all_gather_mm":false}}' \
  --enforce-eager --host 127.0.0.1 --port 18038
```

此命令使用只读挂载的已有权重，不下载模型。端口 8000 已有其他服务，
本次使用 18038；设备 4、5 是物理 NPU 2 的两个 die。

仅启用 FlashComm 不会启用本次的量化融合接入，还需
`ascend_compilation_config.fuse_quantized_mm_reduce_scatter=true`。默认不启用这条新增融合路径。
日志 `Layer W8A8 MMRS fused path active for ...` 表明对应投影选择了融合路径；
它本身不构成正确性或性能证明。接口缺失等静态限制会输出禁用原因。

先检查 `/v1/models`，再请求推理；服务启动不等于推理验证通过：

```bash
curl -f http://127.0.0.1:18038/v1/models
curl -f http://127.0.0.1:18038/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-w8a8","prompt":"Explain tensor parallelism briefly.","temperature":0,"max_tokens":1,"ignore_eos":true}'
```

## 正确性与性能验证

在仓库的标准测试环境执行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/test_mmrs.py \
  tests/ut/patch/worker/test_patch_qwen3_5_sp.py \
  tests/ut/device/test_hardware_profile.py \
  tests/ut/test_ascend_config.py

pytest -q tests/e2e/pull_request/two_card/ops/test_mmrs.py
VLLM_USE_MODELSCOPE=true pytest -q \
  tests/e2e/pull_request/two_card/test_qwen3_8_27b_dense_sp.py -k w8a8
```

算子真机测试比较两卡上的 INT8 MMRS 和 QuantMatmul+RS，覆盖 ND/NZ 权重、
不同 rank 的独立 scale 及奇数 token 补齐。模型测试比较融合配置与原 eager
路径的 prefill/decode logprobs，覆盖 eager 和 FULL_DECODE_ONLY 两种执行方式。

吞吐对比保持模型、SP、TP、调度及输入输出长度相同，只切换
`ascend_compilation_config.fuse_quantized_mm_reduce_scatter`。例如分别在输入长度 2048/4096、输出长度 1、
并发 1/8/32 下执行 `vllm bench serve`，记录 input tokens/s、TTFT 和显存，
并检查 profiler 中 QuantMatmul+RS 是否替换为量化 MMRS。勿将 dtype/布局支持
等同于目标 shape 已有性能收益。

## A3 算子 benchmark

先比较 `QuantMatmul + HCCL ReduceScatter` 和 INT8 MMRS，覆盖
M=128/256/512/1024/2048/4096、两种投影、ND/NZ。两条路径输出均为
BF16；另测包含动态量化的完整投影路径。每组先验证数值一致性，再交替
执行基线和融合路径，取两个 rank 中较慢的耗时，报告 5 轮中位数。
基线复用 RS 输出 buffer；融合路径计入每次读取、转换权重 scale 的开销。
这是重复使用同一权重的微基准，未模拟全模型的权重缓存行为。

物理拓扑按 `npu-smi` 的分组区分：4、5 是物理 NPU 2 的两个 die；
4、6 分别是物理 NPU 2、3 的 chip 0。因此 TP=2 表示两个逻辑设备，
不能将同卡双 die 的结果称为两张物理卡的结果。

复现命令（每次仅运行一种拓扑）：

```bash
cd /workspace
ASCEND_RT_VISIBLE_DEVICES=4,5 python \
  /vllm-workspace/vllm-ascend/benchmarks/benchmark_w8a8_mmrs.py \
  --label same_card --port 29538
ASCEND_RT_VISIBLE_DEVICES=4,6 python \
  /vllm-workspace/vllm-ascend/benchmarks/benchmark_w8a8_mmrs.py \
  --label cross_card --port 29539
```

完整扫描为每轮预热 10 次、计时 100 次。Prefill 重点尺寸另外用
`--formats 29 --tokens 2048 4096 --warmups 100 --iterations 1000`
复测，结果见 [benchmark 报告](qwen38_w8a8_mmrs_benchmark.md)。小 shape 存在退化：完整扫描中
NZ `o_proj` 的 M=512，在同卡及跨卡分别只有 0.947×、0.970×。
不能据此为所有 Prefill shape 无条件启用融合，也不能将算子加速比等同于
模型 input tokens/s 的提升；重叠比例还需 profiler 验证。

## 本次验证边界

| 项目 | 状态 |
| --- | --- |
| CPU 张量数学、scale 参数、token 分片、融合/回退与配置 | 321 项服务器标准 Linux UT 通过 |
| A3 INT8 MMRS 算子数值测试 | 6/6 通过，实际核验 ND/NZ 格式、不同 rank 的 scale、奇数 token 补齐 |
| 实际误差统计 | 168 个随机权重及 72 个抽样真实权重用例完成，见[误差报告](qwen38_w8a8_mmrs_accuracy.md) |
| A3 TP2 算子性能 | 96 条完整扫描记录及 16 条重点复测记录完成，原始样本已保留 |
| 真实权重 eager / ACLGraph logprobs | 已添加测试，未执行 |
| 真实服务首请求 | 基线与融合均 HTTP 200；4096 输入、1 token 输出，生成 token 与 top-5 logprobs 一致 |
| 纯 Prefill 模型吞吐 | 真实权重、输出长度 1，结果见[端到端报告](qwen38_w8a8_mmrs_prefill.md) |
| MTP、图像输入、长上下文 | 本次按使用者要求仅验证纯 Prefill，未执行这些项目 |
| EP | 不适用，目标为 Dense 模型 |

本次没有使用 dummy 结果替代真实权重验证，也没有新增未经测量的精度或性能基线。
8192 是上述服务的最大长度配置，实测输入长度为 2048/4096，不代表已验证
最大上下文。模型评测集精度、多 token logprobs 与 ACLGraph 仍需另外验证。

变更文件的 Ruff、codespell、typos、Markdown 和仓库 Python 检查已通过；
logger 脚本通过 Git Bash 单独执行。完整 `format.sh ci` 仍有环境/基线失败：
Windows 缺少 `/bin/bash` 和 shellcheck，以及未修改文件
`vllm_ascend/worker/v2/model_runner.py` 中一处既有英文术语的 codespell 报告。
Gitleaks 未执行成功，需在 Linux CI 补跑。
