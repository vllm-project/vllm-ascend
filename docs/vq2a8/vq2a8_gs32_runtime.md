# GS32 底层运行时

导航：[集成说明](vq2a8_gs32.md) · [NPU CI](vq2a8_npu_ci.md) · [精度](vq2a8_accuracy.md) · [吞吐](vq2a8_batch_throughput.md)

生产入口为 `torch.ops._C_ascend.mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz`，
一次调用完成 GateUp、SwiGLU、中间 MXFP8 量化和 Down。默认 decode 图回放、prefill eager，二者使用同一算子。

## 来源与接口

- 源码：`csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/`；通过 Torch 扩展和 ACLNN 包接入。
- 当前完整使用 PR 15071 的 `a984d12b` 算子，返回单个 BF16 `[M,D]`，中间 scale 属于算子内部 workspace。
  框架在设备侧生成总和为 M 的启动 counts，并将尾部占位行初始化为零；真实路由信息独立保留。
  有效性检查覆盖输入、路由及最终输出，不再提供旧的中间 scale 异常诊断。
  新旧同名 ACLNN 库的参数数量不同，必须成套重建 extension 和算子包；
  来源校验、graph 行为变化及真实 28/32 核验收见[迁移说明](operator_pr15071_migration.md)。
- 模型使用 `quantization=vq2a8`、source-v3 自然列顺序权重；加载时转换为 NZ 布局，不接受旧 `.perm`。
- 支持 VQ2/VQ2、VQ2/MXFP4、MXFP4/MXFP4；不支持 MXFP4/VQ2。`swiglu_limit` 仅支持 0 和 10。
- VQ2 `out_dim_scale`：uint64 高 32 位为零，低 32 位为正有限 FP32，且 FP32 低 13 位为零。
  加载器不会自动截断或改写权重；不满足时用[离线 repack 工具](../../tools/repack_vq2a8_scales.py)生成副本。

完整格式见[导出规范](vq2_mixed_gs32_export_spec_20261112.md)。服务采用上游图配置，关闭图使用 `--enforce-eager`。

## 调度配置

### 可选量化诊断

服务脚本默认关闭每次前向的额外数值诊断。使用
`python tools/serve_vq2a8.py --model "$MODEL" --enable-quantization-checks`
开启输出 NaN/Inf、输入及路由状态汇总检查，并在 runner 中检查每层 validity。
该参数编码为 `--additional-config '{"vq2a8":{"enable_quantization_checks":true}}'`，
直接使用 `vllm serve` 时也可传入此配置。选项必须是布尔值，并在建模前固定；切换需重启服务。

关闭时不扫描有效输出，也不归约或同步读取每层 validity；
同一个 `_finish_full_ffn_kernel` 根据编译期常量仅清理 padding 后提前返回，不分配诊断
scratch，也不启动后续 validity 归约。v0.5 的单输出 FFN 消费完整 launch counts，
因此 MC2 已量化输入仍执行 `_prepare_routed_quantized_kernel`，将无效行清零并设置中性 scale。
`_prefill_metadata_kernel` 仍生成安全
counts 和有效行摘要；在容量可证明不会溢出时用普通求和，开启诊断时保留分段溢出检查。
正常 BF16 激活量化、路由边界与启动/加载校验仍保留。此模式不承诺发现额外诊断所覆盖的
非有限值，异常可能沿后续模型计算传播。
该选择记录在启动记录的 `serving_config.enable_quantization_checks` 中。

直接使用 `vllm serve` 或 `tools/serve_vq2a8.py` 时，可通过 `--async-scheduling` 配置异步调度，
或通过 `--no-async-scheduling` 配置同步调度。VQ2A8 配置校验不再拒绝异步调度。
启动器默认同步，显式传入 `--async-scheduling` 后会将该参数传给 vLLM，
并在运行记录的 `serving_config.async_scheduling` 中保存实际选择。

开启量化诊断后，MRV2 在 DP1 的生成路径中，将每轮 validity 在设备侧汇总到独立快照，
通过 TP 组归约覆盖非输出 rank，再异步拷回 CPU。同步与异步调度都接入原生异步输出，
复用其 copy event，在原生 `get_output()` 完成后检查状态，再交付结果。
状态复制先于原生输出复制排入同一条 copy stream，不再为快照单独创建同步事件。
worker 不再为读取该状态等待当前图执行结束，可以继续提交采样和准备下一轮。
每层检查、forward 前清零和漏写检测保留；失败会拒绝本轮及后续在途输出。
异常检测从采样前延后到输出交付前，已有在途计算不作回滚，失败后应沿引擎异常流程终止处理。
MRV1、DP 多实例、dummy/profile 和图捕获预热继续同步检查；PP1 仍由 GS32 配置统一约束。
CPU 回归不代表异步拷贝、HCCL 和吞吐已完成 NPU 验收，仍需同版本、同负载的真机 A/B。

## PD 分离

配置校验已允许 `kv_transfer_config`，可直接通过 `vllm serve` 配置基线的 KV connector；
可显式选择同步或异步调度，LoRA 限制保持不变。当前排查范围为 P、D 均使用
TP2/DP1、EP2、同一份 VQ2A8 checkpoint，并对齐 main/indexer KV dtype 与 block size。
配置测试覆盖两种调度方式、producer/consumer、eager/decode graph，以及原有 DSpark 校验路径；
这些 CPU 测试不代表已完成 TP2 PD 的 NPU 验收。

MRV2 的 dummy run 沿用上游禁用 connector 的流程，fresh-prefill warmup 不需要真实传输。
GS32 自动 KV 前的额外图内存测量仍排除 PD，首次验证可先使用 eager 或显式 KV 预算，
再单独验收 D 端 decode 图的显存峰值。DSpark 的 draft KV 和辅助状态传输需要另行验证。

## 在目标主机上构建

以下命令在 **Linux Ascend950、仓库根目录**执行，先加载实际 CANN 环境。
已有匹配的 vLLM、Torch/TorchNPU、Triton 和构建依赖时，完整安装使用：

```bash
python tools/check_vq2a8_upstream.py
COMPILE_CUSTOM_KERNELS=1 python -m pip install -e . --no-build-isolation --no-deps -v
source "$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
```

**首次从旧算子迁移到 PR 15071 必须执行这组完整构建命令。** 本次 ACLNN 和 Torch 的输出接口同时改变，
仅运行下面的 ACLNN 增量构建不能更新 Torch 扩展。显式设置 `COMPILE_CUSTOM_KERNELS=1` 可避免继承
CPU 测试环境中的跳过编译配置。`SOC_VERSION` 默认通过 `npu-smi` 识别；若需显式指定，使用实际设备对应的
`ascend950...` 值。28/32 核不需要不同的构建参数，也不需要启用 experimental：本仓仍从 `csrc/gmm/` 构建。

**可以加 `--no-deps`**：它让 pip 不安装项目依赖，适合复用已验证的推理环境；不跳过本项目的原生编译。
`--no-build-isolation` 则使用当前环境的构建依赖，缺包需先补齐，不能把这条命令当作新环境的一键安装。
参数含义见 [pip 文档](https://pip.pypa.io/en/stable/cli/pip_install/#cmdoption-no-deps)。
完整流程先构建并安装 ACLNN 包，再编译 `vllm_ascend_C` Torch 扩展。

### 小改后如何重建

| 改动范围 | 处理方式 |
| --- | --- |
| Python / Triton 源码，已有 editable 安装 | 重启服务/测试进程；Triton 按需 JIT，无需重编 ACLNN/Torch 扩展 |
| 算子的 `op_kernel/`、`op_host/`、`op_api/` 实现，外部接口不变 | 使用下方 ACLNN 单独构建命令 |
| Torch schema、`torch_binding.cpp`、`csrc/aclnn_torch_adapter/mixed_w2_w4_grouped_ffn.h` 或算子对外接口 | 重新执行上方完整安装，更新两侧产物 |
| 更换 CANN、Torch/TorchNPU、Python ABI 或硬件架构 | 在匹配环境重新完整构建，不能继续使用旧二进制 |

**完成本次首次迁移后，后续只修算子实现且 ABI 不变时，无需重跑 pip 安装。** 先停止使用当前 checkout 的服务，复用首次构建的环境：

```bash
bash csrc/build_aclnn.sh "$PWD" ascend950 &&
source "$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
```

该脚本只构建并安装 Ascend950 的 ACLNN 算子包，不重编 Torch 扩展，也不重新安装 Python 依赖。
它保留 `csrc/build/` 与默认的 `csrc/build_cache/`，可复用命中的编译动作，但仍会链接、打包并安装完整算子集。
一个算子的源码变化可能使该算子的多个编译动作失效；公共头文件或工具链变化可能扩大重编范围。
重复完整 pip 安装也会走上述算子缓存，但不保证 Torch 扩展使用持久的增量目录。

不要把 `build.sh --ops=某个算子` 生成的单算子包直接覆盖默认完整包：安装器会替换共享的
`op_api/op_impl/op_proto` 内容，可能丢失其他算子。日常更新使用上方脚本，保留完整算子集。
`COMPILE_CUSTOM_KERNELS=0` 会同时跳过 ACLNN 和 Torch 扩展，不能用于更新 C++ 注册或接口。

### 产物与重启

| 产物 | 当前 checkout 下的位置 |
| --- | --- |
| Torch 扩展 | `vllm_ascend/vllm_ascend_C*.so` |
| ACLNN 安装包 | `csrc/build/cann-ops-transformer-custom_linux-*.run` |
| 已安装算子 | `vllm_ascend/_cann_ops_custom/vendors/custom_transformer/` |

`build_aclnn.sh` 已自动安装 `.run`，无需再次手动安装。更新完成后重新启动服务和 worker；
运行中的进程持有旧的库句柄与函数地址，不能靠覆盖文件热更新。

## 完整 FFN 框架开销优化

框架复用 MoE 分发/合并与通信，按逻辑专家顺序存储权重，减少额外 gather/inverse 和归位复制。
设备侧保留路由边界与 padding 处理；额外非有限值及 validity 诊断由上述开关控制。
各 layer、stream、图桶不共享可变工作区。

## 共享专家 SwiGLU 量化融合

共享专家的 Down 投影实际使用 K32 MXFP8、默认 scale 算法且不需要 TP 输入补齐时，
兼容的 BF16 GateUp 输出通过 `npu_swiglu_group_quant` 一次完成裁剪、SwiGLU 和量化。
Down 直接消费 FP8 和 scale。其他输入和投影继续使用原有激活与量化流程。
VQ2A8 共享专家初始化时，完整 MLP 的激活入口接入与拆分计算相同的激活量化路径；
不兼容输入仍走原流程。启动一致性校验保留完整 MLP 与拆分计算的对比，无需临时替换激活。
比较使用默认 `torch.allclose` 容差，超差仍会拒绝启动。

## 共享专家多流

关闭 DSpark 后，单卡和 EP2/EP4/EP8 都可以在 `vllm serve` 的 `--additional-config` JSON 中
加入顶层键 `"multistream_overlap_shared_expert": true`。开启该选项前需关闭 DSA overlap。
单卡使用 AllGather，多卡可以使用 AllGather 或 MC2。该选项默认关闭。
共享 GateUp 在路由 TopK 前提交，SwiGLU 等待 Dispatch 后的事件，
Down 等待 Combine 开始前的事件。实际重叠程度以 NPU trace 为准。

## EP 通信与容量

Ascend 950 上，TP-EP 和 DP-EP 的 EP2/EP4/EP8 在关闭 DSpark 时自动选择 MC2。
双卡 TP2 使用 `tools/serve_vq2a8.py --parallel-mode tp-ep --ep-size 2 --no-dspark`。
MC2 Dispatch 使用模式 4 量化输入，将 E4M3 激活和 E8M0 scale 交给 GS32 完整 FFN。
Combine 使用 BF16。

TP-EP 在 Dispatch 前沿 token 维补齐并分给 TP ranks，在 Combine 后用 TP AllGather
拼回完整输出并去掉补齐行。DP-EP 各 rank 发送自己的 token，由协调后的最大 token 数选择路径。
非空批次在每引擎 `max_num_seqs` 和 MC2 容量以内走 MC2。
超容量、单卡、DSpark 和不满足 MC2 条件的场景走 AllGather。
AllGather 的 Dispatch 保持 BF16，由 GS32 在 FFN 前量化。

`--parallel-mode tp-ep --ep-size 4` 为 TP4/EP4、DP1；`dp-ep` 为 TP1/DP4/EP4。
DP2/4/8 仅支持 MRV2、单节点内部 MP；普通层按 engine 复制，路由专家按 EP 分片，空闲 rank 仍需参与通信。
`max-num-seqs` 和 `max-num-batched-tokens` 均按 engine 计算。全局活动序列上限 64 的四卡示例：

| 模式 | 每 engine `max-num-seqs` | 每 engine `max-num-batched-tokens` |
| --- | --- | --- |
| TP4/EP4 | 64 | 8192 |
| TP1/DP4/EP4 | 16 | 2048 |

decode 路由容量按 `DP数 × 最大本地图桶 × top-k` 预留，不除以 EP 数。关闭 DSpark 时，先将图桶向上对齐到 TP 数。DP4、B16、top-k=6 对应 384 行。
实际并发受 KV 容量限制。多卡配置见[吞吐指南](vq2a8_batch_throughput.md)，DP 改动先做[整模型验收](vq2a8_npu_ci.md#dp-ep-整模型验收)。

## 验证

`MODEL` 设置为实际 source-v3 checkpoint 绝对路径。在新进程中先检查注册，再用空闲卡运行组件回归：

```bash
: "${MODEL:?请设置 source-v3 checkpoint 的绝对路径}"
python tools/serve_vq2a8.py --model "$MODEL" --no-dspark --check-native-only
python tools/tests/run_vq2a8_npu_ci.py \
  --model "$MODEL" --devices 4 --suite kernels \
  --result-dir benchmark-results/npu-ci-kernels
```

注册预检只确认 schema 和可见产物身份，不证明内核数值或图回放通过。
验收实际 28 核设备时，在上面的 NPU CI 命令增加 `--expect-aic-cores 28`；32 核回归改为 `32`。
该选项检查设备资源，不控制算子 launch 核数。服务启动沿用现有 TP/EP/DP 参数，无需额外核数参数。
组件回归含真实专家独立 oracle 和 `full-ep-ffn-profile.json`；该 profile 是单卡 EP 本地库存测量，不包含四卡通信。
整模型改动继续按 [NPU CI](vq2a8_npu_ci.md)选择 `tp4-b64` 或对应 DP/DSpark 套件，再按范围执行精度与吞吐测试。
