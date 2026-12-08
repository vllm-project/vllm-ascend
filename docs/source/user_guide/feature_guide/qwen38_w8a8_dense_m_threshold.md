# Qwen3.8-27B W8A8：Prefill 与端到端性能验证

2026-12-08，在 `199.203.1.3` 的 A3 设备上，使用真实 27B dense W8A8 权重，
对比两项融合全关与 AGMM+MMRS 同时开启。本文仅汇报 prefill 和正常端到端收益，
采用最终产品接线复验结果，筛选阶段的热切换策略不计入本表。

性能测量对应提交 `95166883e`。随后同步上游 `main` 的 `00e8ae870`，
合并后补跑的 484 项相关 Linux CPU UT 全部通过；未重跑 NPU 数值或整模型性能，
下表仍报告原测量版本的数据。

当前分支已删除两个独立融合选择器；启用 FlashComm1 后，符合硬件、量化和 M 门槛的
投影自动融合。以下实验的全关与组合对照由历史版本的临时选择器构造，
不再作为当前用户配置提供；原始命令保存在实验归档中。自动接入版本的 489 项相关 Linux CPU UT
全部通过，覆盖仅配置 FlashComm1 时的自动安装、FlashComm1 关闭及 TP8 回退、旧字段拒绝等行为。

## 当前接线

- 仅适配 dense `qwen3_5_text`，本次模型为 Qwen3.8-27B W8A8；35B/397B MoE 不在范围内。
- TP2/TP4 安装量化融合，TP8 不安装。QKV AGMM、FFN down MMRS、Full Attention o MMRS
  统一采用 **M≥2048**，不按 prefill/decode 阶段判断。
- AGMM 的 M 为本地 SP 行数乘 TP，包含 padding；MMRS 在补齐 RS 行前读取输入行数，
  FFN 输入可能已经由前面的 AllGather 补齐。M 与单条请求的上下文长度不同。
- 主模型安装 16 个 QKV AGMM 和 80 个 MMRS（64 个 FFN down、16 个 Full Attention o）。
  48 个 BF16 GDN out_proj 保持原路径，FFN gate/up 和 GDN 输入投影保留独立 AllGather。
- 已测 C8/C32 纯 decode 的 M 小于门槛，使用普通路径；不声明纯 decode 融合收益。
  E2E 统计包含请求完整的 prefill 与生成过程，大 M mixed 阶段可以命中融合。

## 固定环境与对照

- 模型：`/mnt/weight/Qwen3.8-27B-w8a8`，64 层，hidden size 5120，FFN intermediate size 17408，
  动态 per-token 激活量化、per-channel INT8 权重、BF16 输出。仅运行语言模型，无 MTP、PD 分离或 KV transfer。
- TP2 使用逻辑设备 8/9（同一物理卡两个 die），TP4 使用 12–15（两张物理卡、四个 die）。
  两组在不同设备并行；同一 TP 的全关和开启服务依次独立启动，模型、设备及其余参数一致。
- torch `2.13.0+cpu`、torch_npu `2.13.0.post1`、CANN `9.3.0.P253`、驱动 `25.5.1`。
  固定官方 A3 Nightly 基镜像 `sha256:5aeaf9ba3a04ac5f78781ba2b9ded776d731f46357774905260050e31c4536fa`，
  实验快照 `sha256:87e8bada2216ff8b5c6aa903600b7050bad51fdb671afa92fe87d2d53fbd19a4`。
- `max_model_len=16384`、`max_num_batched_tokens=8192`、`max_num_seqs=32`、
  `gpu_memory_utilization=0.65`、prefix cache 关闭，温度为 0、固定输出并忽略 EOS。
- 两组均启用 FlashComm1；历史实验通过临时选择器构造普通基线与融合候选，采用原生 M=2048 判断。
  未增加双缓冲或 weight scale 缓存，weight scale 仍逐次转换为 FP32。
- `mode=0`，prefill/mixed eager，`FULL_DECODE_ONLY` 捕获大小 `[2,8,32]`，
  `enable_npugraph_ex=false`，未使用 `--enforce-eager`。
- 客户端使用流式 `/v1/completions`，校验每个请求的 input/output token 数；
  同 seed 使用相同请求。探针只在正式计时结束后启用，不计入下表。

## 纯 Prefill

C1，输入为精确 M 个随机 token ID，输出 1 token；M=2048–8192 可在单个 8192-token
调度预算内完成。每个 shape 单独预热 1 次，seed 81/82/83 各测 4 个请求。
每轮取 4 个请求的平均 TTFT，表中原始 TTFT 为三轮中位数，单位 ms。

加速比按同 seed 计算 `TTFT_off / TTFT_on - 1` 后取三轮中位数，
与表内两项中位数直接相除可能略有不同。它是 TTFT 加速比，不是独立的高并发吞吐测量。

| M | TP2 全关 TTFT ms | TP2 组合 TTFT ms | TP2 配对加速比 | TP4 全关 TTFT ms | TP4 组合 TTFT ms | TP4 配对加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 240.876 | 236.365 | +1.97% | 163.637 | 159.855 | +2.37% |
| 3072 | 346.218 | 336.835 | +2.79% | 227.334 | 218.252 | +4.23% |
| 4096 | 453.877 | 443.096 | +2.44% | 290.113 | 277.793 | +4.46% |
| 6144 | 675.880 | 652.893 | +3.53% | 418.370 | 402.393 | +3.95% |
| 8192 | 896.900 | 868.415 | +3.30% | 547.080 | 523.810 | +4.44% |

上述每个点均为 3/3 轮正收益：TP2 **+1.97%–+3.53%**，TP4 **+2.37%–+4.46%**。
M<2048 时保持普通路径，该区域的独立服务差异不作为融合收益。

## 正常端到端

自然文本按 2K/4K/8K 长度桶采样，对应输出 64/128/256 token。
每轮 C32、32 个请求（各长度桶分别 11/11/10 个），总输出固定为 4672 token。
三个 seed 41/42/43 分别配对；两组均先完成相同 warmup。

Output tokens/s 为本轮总输出 token 数除以从提交到全部请求完成的总耗时，
包含 prefill、生成、排队和收尾。表中 throughput 为三轮中位数；增益为同 seed
的 `TPS_on / TPS_off - 1` 的三轮中位数，未与旧轮次的不同调度预算或绝对吞吐混算。

| TP | 全关 output tokens/s | 组合 output tokens/s | 配对吞吐增益 | 正收益轮数 |
| --- | ---: | ---: | ---: | ---: |
| TP2 | 189.84 | 194.23 | +2.33% | 3/3 |
| TP4 | 297.56 | 302.97 | +1.77% | 3/3 |

计时完成后的原生 API 探针在全部 TP rank 确认两种 INT8 融合实际执行，
覆盖 prefill 和 mixed 阶段，命中时 M 均不小于 2048。
这些结果属于两项融合组合，不能将整体增益拆分归因给单个算子。

## 使用与验证

启动命令见 [MMRS 使用说明](qwen38_w8a8_mmrs.md)，只需现有 FlashComm1 配置，
无独立融合开关、新环境变量或额外融合算子包。

```json
{"enable_flashcomm1":true,"ascend_compilation_config":{"enable_npugraph_ex":false}}
```

```json
{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,8,32]}
```

性能测量版本通过以下 Linux CPU UT **192 项**和双卡 NPU 数值测试 **10 项**：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/test_agmm.py tests/ut/ops/test_mmrs.py \
  tests/ut/patch/worker/test_patch_qwen3_5_sp.py

pytest -q -s tests/e2e/pull_request/two_card/ops/test_agmm.py \
  tests/e2e/pull_request/two_card/ops/test_mmrs.py
```

覆盖 M 边界、阶段独立性、TP8 不安装量化融合、BF16 TP8 保留、collective 归属、padding、
ND/NZ 和 rank-local scale。NPU 数值容差为 `rtol=0.02, atol=0.125`。
当前结果不替代完整任务精度评测；此前 smoke 出现过 logprobs 差异，精度验证仍待完成。
未测 A2、其他模型尺寸、其他编译模式、MTP、多模态、PD 分离、持续流量或峰值显存，
本次门槛与收益不外推到这些配置。

## 可追溯性

测试源码基于分支原 HEAD `dad1d94b0123cea41af8e36d1bb41ac7edef3144` 的 M 门槛增量。
以下为性能测量版本三个运行时文件的校验值；后续上游同步包含 Qwen GDN 的版本兼容改动。
归档记录的字节 SHA256 保留了实验源文件的 CRLF 换行：

```text
vllm_ascend/ops/agmm.py: 95e473770f69ccc95ebbb149de96f6bf7923a8adfc0413d290d09df9ad0359e6
vllm_ascend/ops/mmrs.py: c9c13b665fdb7dd83ddf74913974842f483a25eb5ddc11e7e62466aa36177872
vllm_ascend/patch/worker/patch_qwen3_5.py: 3ac20516ad921ea3f32bfbb74d46501681966b891eddea664d7a94a990d78a9a
```

转换为 Git 规范 LF 换行后的 SHA256 为：

```text
vllm_ascend/ops/agmm.py: 44c8f6a7a7f2af1fc6c3bbb16455e9ed56e704a32fe13bae1a21d444f6057fd9
vllm_ascend/ops/mmrs.py: b1827b83aabf2e7c49fd08b863b122ba15ca582c6689e3e8a8ffcf0f3f9ba1e2
vllm_ascend/patch/worker/patch_qwen3_5.py: bfb6e3f05090904e86bd8a8c295faf0090bb59173c7d70e0d2ad4be51d387e81
```

原始启动命令、逐请求结果、源码校验值、服务日志和分析脚本保存在实验归档
`qwen27-dense-e2e-threshold-20261208-1p3.tar.gz`，共 1571 个清单文件已逐一核对大小和 SHA256。
归档由实验工作区保留，不是 GitHub CI 附件。

```text
SHA256: 6c9f2d6dcbdd74e1065571e51872d486f9e51c78f1d4855cf043058bcf0b979e
```
