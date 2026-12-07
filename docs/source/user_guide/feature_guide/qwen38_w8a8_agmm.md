# Qwen3.8 W8A8 QKV AGMM 接入

在已有 MMRS 的基础上，仅为 Full Attention `qkv_proj` 接入量化
AllGather+Matmul。接线参考
[PR #21715](https://github.com/vllm-project/vllm-ascend/pull/21715)，保留原有
动态 W8A8 量化方法、列切分权重及 SP token 顺序。

两个配置项的默认值仍为 `false`，需按下面的配置显式选择。2026-12-07 已恢复
此前误回滚的 MMRS 接入，FFN AGMM 继续不安装。

随后在最新 A3 Nightly 的同一环境、同一负载下，完成仅 MMRS、仅 QKV AGMM、
两者组合和首尾全关基线对照。并发 32、输入 2048–16384 时，MMRS 提升约
2.4%–2.8%，AGMM 约 0.45%–0.56%，组合约 3.0%–3.3%；组合相对仅 MMRS
额外提升约 0.47%–0.56%。完整数据、代码基线与精度限制见
[最新四组 Prefill 报告](qwen38_w8a8_mmrs_prefill.md)。QKV AGMM 的整模增量较小，
是否开启需按目标负载评估；本轮 smoke 的 logprobs 有差异，尚未通过完整任务精度评测。

后续已在 `199.203.1.2` 优先补测 `FULL_DECODE_ONLY`：统一关闭编译、保留 Full 图并
核对真实融合 kernel 后，MMRS、AGMM、组合的 decode TPOT 与混合吞吐均退化。
默认编译图未实际命中融合；eager 的部分正收益不能外推到 Full 图，且仍有模型数值差异。
详见 [Decode 与混合批次实验](qwen38_w8a8_fusion_decode_mixed.md)。生产分支仍保留纯 prefill 限制。

随后按纯 prefill、纯 decode 稳定窗口和自然文本 E2E 完成同机七组、3,171 个请求对照，
见 [三类性能报告](qwen38_w8a8_fusion_three_scenarios.md)。当前 PR 组合的 E2E 基本持平；
实验只放开 mixed、decode 仍回退时，C32 吞吐相对当前组合提升约 1.14%，
Full Decode 融合则明显退化。该 mixed 小幅收益未改变生产接线，完整任务精度仍未验证。

2026-12-04 将生产接线收窄为 QKV：FFN `gate_up_proj` 使用独立 AG 后
QuantMatmul，`down_proj` 仍由原 MMRS 开关独立控制。GDN 输入投影保持原路径。
原有开关名称和默认值不变，开启 AGMM 时只安装 QKV 输入投影。

此前 NZ、包含动态量化的独立进程复测中，QKV 的全局 M=4096/16384 分别为
1.198×/1.186×；FFN gate/up 同点为 0.993×/0.948×，因此取消 FFN AGMM。
QKV 的 ND 或较小 token shape 仍不保证加速；该开关默认关闭。

## 开关与适用范围

新增类型化配置 `ascend_compilation_config.fuse_quantized_all_gather_mm`，
默认 `false`，只作用于 Full Attention QKV。已有 `fuse_quantized_mm_reduce_scatter` 只控制输出投影的 RS，
不能表达输入 AG 的选择；独立开关用于比较基线、仅 AGMM、仅 MMRS 及两者组合。
不新增环境变量，不依赖上游 `PassConfig`。

运行条件为 A2/A3、TP=2/4/8、PP=1、dense `qwen3_5_text`、
`enable_flashcomm1=true`、动态 INT8 W8A8、无 bias/LoRA/PCP/DCP，且投影未被
其他 custom op 接管。仅纯 prefill 选择融合；decode、混合批次、dummy、
缺失元数据和不支持的 shape/layout 沿用 AG 后执行原量化投影。

目标环境 CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7 已确认导出
带 `x1_scale`、`x2_scale` 和 `output_dtype` 的 `npu_all_gather_base_mm`。
使用 AIV，显式传入 `gather_output=true`，保留算子要求的第二输出。
旧版本缺少接口或量化参数时保留回退。

## 数据与通信归属

每个 SP 分片持有完整 hidden 行，因此激活 per-token 量化可在本地完成。
AGMM 聚合 INT8 行及本地 token scale，与本 rank 的 `[K, N_local]` INT8
权重和 per-channel scale 相乘。ND/NZ 权重直接传入，不重复转置；每次读取
当前权重 scale，不依赖过期副本。各 rank 可以有不同的 token 和权重 scale。

QKV 输入投影在融合和回退时都接管 AG，外层不再重复通信。QKV 输出按 `positions`
裁剪尾部 padding 后才进入 RoPE/Attention；FFN 保留独立 AG 和补齐行直至 RS。
AG 与 RS 分别判断归属，不要求成对安装。collective 报错后直接传播，避免重试
额外通信。GDN 的多个输入投影继续共用原 AllGather。

## 启动与验证

沿用 [MMRS 运行手册](qwen38_w8a8_mmrs.md) 的模型、设备和启动参数，推荐配置为：

```bash
--additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_quantized_mm_reduce_scatter":true,"fuse_quantized_all_gather_mm":false}}'
```

需要组合路径时将 AGMM 设为 `true`。分别测试两个开关时保持其他参数一致。
日志 `Layer W8A8 AGMM fused path active for ...` 表示已选择融合分支。
prefill 吞吐以真实权重、输出长度 1 的 input tokens/s、TTFT 和显存为准；
日志和单算子结果不能代替端到端测量。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/test_agmm.py tests/ut/ops/test_mmrs.py \
  tests/ut/patch/worker/test_patch_qwen3_5_sp.py \
  tests/ut/device/test_hardware_profile.py tests/ut/test_ascend_config.py

pytest -q tests/e2e/pull_request/two_card/ops/test_agmm.py
VLLM_USE_MODELSCOPE=true pytest -q \
  tests/e2e/pull_request/two_card/test_qwen3_8_27b_dense_sp.py -k w8a8
```

当前算子测试覆盖 ND/NZ、不同 rank 的输入/权重/scale、padding 和 Qwen TP2
QKV 形状；模型测试覆盖仅 QKV AGMM、仅 MMRS、组合开关及 eager/decode graph。
本路径沿用已有纯 prefill 判定，不使用未量化 PR 的 128-token 性能阈值，
不宣称支持 FULL ACLGraph。NPU 正确性、真实权重 logprobs 与吞吐需分别验证。

## 2026-12-07 旧 r148 补测与恢复范围

在 `199.203.1.3` 的 A3 同卡双 die、TP2、eager 环境中，使用真实
Qwen3.8-27B-w8a8，关闭 MMRS 和 prefix cache，输出长度为 1，
`max_num_batched_tokens=16384`，按基线、AGMM、缓存 scale 的 AGMM、基线顺序测试。
输入长度 2048/8192/16384、并发 8 时，仅 QKV AGMM 的吞吐提升约 0.3%–0.6%；
缓存 scale 未带来稳定额外收益。720 个正式请求全部成功。5 个 smoke 的生成
token 相同，但 AGMM 相对基线存在 logprobs 差异，不能作为完整模型精度通过的结论。

MMRS 约 2%–3% 的收益来自此前的独立实验，见
[MMRS Prefill 报告](qwen38_w8a8_mmrs_prefill.md)。本次代码恢复没有重跑测试、
格式检查或模型评测，也没有修改服务器运行配置。
此段记录恢复代码当时的状态；其后完成的新镜像四组测试见上述最新报告，
与这里的旧 r148、`max_num_batched_tokens=16384` 实验分别报告。

## 原算子版本的验证记录

以下为 2026-12-01 的已有验证，包含收窄策略之前的 FFN 算子用例。
2026-12-04 的 QKV-only 接线已同步修改回归测试，按要求未重跑测试、格式检查
或整模型评测；以下通过数不代表这次收窄策略已重新验证。

2026-12-01 在原 A3 r148 容器中最小移植增量，未替换配套 vLLM。
新 AGMM 生产文件与交付文件一致；SP 接线、配置和设备适配按同一增量移植。
镜像已有硬件能力测试保留其配套版本，再加入 AGMM 能力断言。

| 验证 | 结果 |
| --- | --- |
| Linux 标准 UT：AGMM、MMRS、Qwen SP、硬件能力及配置 | 377 项通过 |
| 设备适配层新增 UT，使用相同测试函数单独运行 | 1 项通过 |
| Windows 隔离框架导入后的 CPU 张量/接线回归 | 205 项通过；不替代 Linux/NPU 验证 |
| A3 TP2 BF16 输出，随机 INT8 权重，ND/NZ | 6/6 通过，包含原生接口和生产投影封装 |
| 全模型真实权重 eager/decode graph logprobs | 已扩展测试，尚未执行 |
| 纯 prefill 整模型吞吐 | 尚未执行；所有设备均被现有大模型任务占用 |

NPU 用例使用逻辑设备 4、5（同一物理卡的两个 die），本地形状为
`[M_local,K,N_local]`：`[9,256,256]`、`[129,5120,7168]` 和
`[129,5120,17408]`。各 rank 的输入、权重和 scale 不同，尾行模拟 SP padding。
gathered INT8 与参考完全一致；投影输出按 `rtol=0.02, atol=0.125` 比较
AGMM 与 AG 后 QuantMatmul。该结果不构成真实权重的整模型精度或性能结论。

初次 NPU 运行在参考 AllGather 建立通信域时遇到现有任务占用的 16666 端口，
随后仅为测试进程设置 HCCL 官方端口分配选项再运行，未停止现有服务：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 \
HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_HOST_SOCKET_PORT_RANGE=auto \
pytest -q -s tests/e2e/pull_request/two_card/ops/test_agmm.py
```

服务器日志保留在 `/workspace/agmm-unit.log`、`/workspace/agmm-device-unit.log`
和 `/workspace/agmm-operator.log`。变更文件的 Ruff、codespell、typos、Markdown、
Python 仓库检查及 logger 检查通过。完整 `format.sh ci` 被 actionlint 的
Go 依赖下载失败阻断；变更文件检查跳过 actionlint（未改 workflow）以及本机
无法直接运行的 Gitleaks/logger hook，logger 已用 Git Bash 单独通过，
Gitleaks 需由 Linux CI 补跑。
