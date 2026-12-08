# Qwen3.8 W8A8 INT8 MMRS 算子实测

历史实验记录：当前自动融合条件与启动方式见 [Prefill 与端到端报告](qwen38_w8a8_dense_m_threshold.md)，原实验选择器已删除。

## 结论

2026-12-01 在 A3 上实测，大 Prefill shape 使用 INT8 MMRS 有收益。
包含动态量化后，NZ `down_proj` 在 M=2048/4096 下，同卡双 die 为
1.15–1.18×，跨物理卡为 1.20–1.21×；`o_proj` 收益较小。
小 shape 存在退化，尚不能据此为所有 shape 默认开启融合。
本报告测量算子时间；模型 input tokens/s 另见[纯 Prefill 端到端报告](qwen38_w8a8_mmrs_prefill.md)，
尚未从 profiler 验证重叠比例。

## 环境与方法

- A3 `Ascend910_9362`、CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7。
- 容器 `lsh_main_1123`，A3 r148 镜像；宿主机 `npu-smi` 实际为 25.5.1。
- TP=2。同卡使用逻辑设备 4、5（物理 NPU 2 的 chip 0、1）；跨卡使用
  4、6（物理 NPU 2、3 各取 chip 0）。两个逻辑设备不等于两张物理卡。
- 尺寸取自 `/mnt/weight/Qwen3.8-27B-w8a8`：`o_proj` 为
  `[M, 3072] @ [3072, 5120]`，`down_proj` 为
  `[M, 8704] @ [8704, 5120]`。使用随机 INT8 权重和动态 per-token 激活量化。
- 基线为 `npu_quant_matmul + dist.reduce_scatter_tensor`；融合为
  `npu_mm_reduce_scatter_base(..., comm_mode="aiv")`，两者输出 BF16。
  基线复用 RS 输出 buffer；融合计入每次权重 scale 转 FP32 的开销。
- 每个 shape 先做数值校验，再交替执行基线/融合。每轮预热 100 次、计时
  1000 次，取两个 rank 中较慢的 wall time，再取 5 轮中位数。
  同时记录 NPU Event 时间，原始 JSON 保留全部样本。
- 重复使用同一权重，没有模拟全模型的权重缓存行为；服务器其他设备上
  还有任务。尤其小 M 的结果存在主机调度波动。

## 重点 Prefill 结果

以下时间均包含动态量化；加速比 = 基线时间 / 融合时间。M 是一次 GEMM
看到的 token 行数，可以包含多个请求，不等同于单个 prompt 长度。

| 拓扑 | 投影 | M | 基线 µs | 融合 µs | 加速比 |
| --- | --- | --- | --- | --- | --- |
| 同卡双 die | o_proj | 2048 | 294.58 | 279.79 | 1.053× |
| 同卡双 die | o_proj | 4096 | 543.72 | 504.41 | 1.078× |
| 同卡双 die | down_proj | 2048 | 575.23 | 499.12 | 1.152× |
| 同卡双 die | down_proj | 4096 | 1120.23 | 947.64 | 1.182× |
| 跨物理卡 | o_proj | 2048 | 315.23 | 291.51 | 1.081× |
| 跨物理卡 | o_proj | 4096 | 578.22 | 527.63 | 1.096× |
| 跨物理卡 | down_proj | 2048 | 597.05 | 499.19 | 1.196× |
| 跨物理卡 | down_proj | 4096 | 1143.31 | 946.63 | 1.208× |

若激活已量化，M=4096 的 `down_proj` 同卡/跨卡分别为 1.204×/1.246×。
实际收益会被模型中其他算子、AllGather、调度等开销摊薄。

完整扫描覆盖 ND/NZ、M=128/256/512/1024/2048/4096、两种投影、
已量化输入/包含动态量化两条路径，共 96 条性能记录；所覆盖的 48 组
拓扑/格式/shape 在计时前的数值检查均通过。
NZ `o_proj` 的 M=512 在同卡/跨卡分别为 0.947×/0.970×，说明融合并非
对所有 shape 都更快。独立的两 rank 算子测试另外覆盖不同 rank 的 scale、
奇数 token 补齐及真实 ND/NZ 格式，6/6 通过；标准 Linux UT 150/150 通过。

随后补测的 [实际误差统计](qwen38_w8a8_mmrs_accuracy.md) 覆盖 168 个随机权重
用例及 72 个抽样真实权重用例。随机权重的最差相对 L2 为 1.654192e-5；
抽样真实权重在本次覆盖范围内逐元素数值一致，模型端精度仍待验证。

## 复现与原始记录

```bash
cd /workspace
ASCEND_RT_VISIBLE_DEVICES=4,5 python \
  /vllm-workspace/vllm-ascend/benchmarks/benchmark_w8a8_mmrs.py \
  --label same_card_prefill --port 29540 \
  --formats 29 --tokens 2048 4096 --warmups 100 --iterations 1000
ASCEND_RT_VISIBLE_DEVICES=4,6 python \
  /vllm-workspace/vllm-ascend/benchmarks/benchmark_w8a8_mmrs.py \
  --label cross_card_prefill --port 29541 \
  --formats 29 --tokens 2048 4096 --warmups 100 --iterations 1000
```

服务器记录目录为
`/home/ubuntu/qwen38-mmrs-20261201/workspace/`，容器内为 `/workspace/`：

- `operator-benchmark-{same_card,cross_card}.json`：完整扫描，5 轮，每轮 100 次。
- `operator-benchmark-{same_card_prefill,cross_card_prefill}.json`：上述重点复测。
- 同名 `.log` 与 `.exit`：运行日志及退出码，四次运行退出码均为 0。
- `operator-format.log`：6 项格式/数值测试。
- `unit.log`：150 项标准 Linux UT。

模型服务的首次启动在参数解析阶段失败：r148 配套的 vLLM 已移除
`PassConfig.fuse_gemm_comms`。当时改用临时实验选择器，当前分支已删除该选择器并自动接入融合。
通过服务器 321 项相关单测，并完成真实权重服务首请求和输出长度 1 的
Prefill 压测。端到端结果见上述独立报告，不能将算子加速比直接作为模型收益。
