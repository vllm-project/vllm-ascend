# Qwen3.8 W8A8 QKV AGMM 接入

仅为 Full Attention `qkv_proj` 接入量化 AllGather+Matmul。接线参考
[PR #21715](https://github.com/vllm-project/vllm-ascend/pull/21715)，保留原有
动态 W8A8 量化方法、列切分权重及 SP token 顺序。

2026-12-04 将生产接线收窄为 QKV：FFN `gate_up_proj` 使用独立 AG 后
QuantMatmul。GDN 输入投影保持原路径。
原有开关名称和默认值不变，开启 AGMM 时只安装 QKV 输入投影。

2026-12-05 按要求回滚量化 MMRS，输出投影恢复为 QuantMatmul 后独立
ReduceScatter，同时移除 `fuse_quantized_mm_reduce_scatter` 配置项；启动配置
需删除该字段。QKV AGMM 保留，默认关闭。用户实际 Prefill 部署未观察到
QKV AGMM 收益，不能将下面的单算子结果作为整模型收益依据。
本次回滚未重跑测试、格式检查或模型评测。

此前 NZ、包含动态量化的独立进程复测中，QKV 的全局 M=4096/16384 分别为
1.198×/1.186×；FFN gate/up 同点为 0.993×/0.948×，因此取消 FFN AGMM。
QKV 的 ND 或较小 token shape 仍不保证加速；该开关默认关闭。

## 开关与适用范围

新增类型化配置 `ascend_compilation_config.fuse_quantized_all_gather_mm`，
默认 `false`，只作用于 Full Attention QKV，用于比较原始 AG 与融合 AGMM。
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
输出投影继续由 decoder 和 MLP helper 执行独立 RS。collective 报错后直接传播，
避免重试额外通信。GDN 的多个输入投影继续共用原 AllGather。

## 启动与验证

沿用 [Qwen3.8-27B 部署指南](../../tutorials/models/Qwen3.8-27B.md) 的模型、设备
和启动参数。仅在需要对照测试 AGMM 时启用：

```bash
--additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"fuse_quantized_all_gather_mm":true}}'
```

将 AGMM 开关分别设为 `false/true`，保持其他参数一致进行两组对照。
日志 `Layer W8A8 AGMM fused path active for ...` 表示已选择融合分支。
prefill 吞吐以真实权重、输出长度 1 的 input tokens/s、TTFT 和显存为准；
日志和单算子结果不能代替端到端测量。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/test_agmm.py \
  tests/ut/patch/worker/test_patch_qwen3_5_sp.py \
  tests/ut/device/test_hardware_profile.py tests/ut/test_ascend_config.py

pytest -q tests/e2e/pull_request/two_card/ops/test_agmm.py
VLLM_USE_MODELSCOPE=true pytest -q \
  tests/e2e/pull_request/two_card/test_qwen3_8_27b_dense_sp.py -k w8a8
```

当前算子测试覆盖 ND/NZ、不同 rank 的输入/权重/scale、padding 和 Qwen TP2
QKV 形状；模型测试覆盖 QKV AGMM 的 eager/decode graph 配置。
本路径沿用已有纯 prefill 判定，不使用未量化 PR 的 128-token 性能阈值，
不宣称支持 FULL ACLGraph。NPU 正确性、真实权重 logprobs 与吞吐需分别验证。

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
| 纯 prefill 整模型吞吐 | 本项目未执行；用户实际部署反馈未观察到 QKV AGMM 收益 |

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
