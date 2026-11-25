# VQ2A8 v0.4：上游差异与代码审计

审计及变基日期：2026-11-20。目标分支：`feat/vq2a8_v0.4`。
这里的 v0.4 是本项目分支版本，不是 vLLM 版本。当前已基于官方最新 `releases/v0.30.0`，没有切换到 v0.32.0rc。

## v0.30.0 变基记录

| 项目 | 记录 |
| --- | --- |
| 新上游基线 | `0c002b4b44cd2e7e12a094e6f778b62ed793afba`，2026-11-18；变基时再次查询官方 remote 确认为该 release 分支最新提交 |
| 变基前分支 | `c08434fe4fecbccf0594b8915e198ffe5e4f8111`，旧基线 `b411aca2577f5e1858cd431fba183eaad4a37086` |
| 本地备份 | `backup/vq2a8-v0.4-before-v030-rebase-20261120-110522`，保留变基前完整历史 |
| 重放结果 | 51 个分支提交全部保留，无文本冲突；补齐提交 sign-off，保留用户的文档删除结果 |
| 重放后源码快照 | `87f8e4fb8abbff11c20039a60dbc8032285af674`；本记录随后以独立文档提交更新 |
| 相对新基线规模 | 上述快照为 274 个文件、+59,482/-154 文本行；不包含本次文档更新 |

`git range-diff` 已确认 51 个提交一一对应。除 sign-off 外，仅一个图内存提交的补丁上下文随上游
MRV2 profiling 修改而变化；其新增逻辑保留。交叉修改处核对了 baseline/DSpark/MTP sink loader、
DSA buffer 与 MXFP8 复用、TP 校验、MRV2 profiling、Gemma4 KV 共享池及算子构建列表，未发现明确变基回归。
下文三项既有审计发现仍未修复，不能把变基视作全部风险已消除。

运行依赖也随 release 更新：`torch==2.10.0`、`torch-npu==2.10.0.post7`、
`triton-ascend==3.6.0.post2`，运行时 `memfabric-hybrid` / `memcache-hybrid` 为 `1.3.1`。
请按当前 `requirements.txt` 核对目标环境；`pip install -e . --no-build-isolation --no-deps` 不会自动更新依赖。
更新 CANN/PyTorch 或本次上游原生代码后应重新构建匹配产物，不能直接沿用旧 checkout 的二进制作为验证结果。

变基后的独立 CPU 套件 `python tools/run_vq2a8_cpu_tests.py --suite all` 退出码为 0：

| 检查 | 本轮结果 |
| --- | --- |
| contracts | 2107 passed，1 skipped |
| tools | 1080 passed，48 skipped，另 14 subtests passed |
| kernel-host | 4 skipped，缺少主机 C++17 编译器 |
| 合计 | 3187 passed、53 skipped，另 14 subtests passed |
| 新上游 sink reload / full-sliding KV 测试 | 2 个 collection errors：当前 CPU 环境未安装 `vllm`，未执行测试逻辑 |
| Linux/CANN 构建及 NPU 验收 | 未执行，当前环境为 Windows CPU |
| 文档检查 | `docs/vq2a8/` 的 143 个本地链接、52 个 Bash 块语法通过；未执行安装或服务命令 |

CPU 测试进程设置了本地 HTTP 的 `NO_PROXY` 并提供真实 Python3 shell 别名，没有改变产品代码。
CPU 通过不能替代目标环境中的 baseline、GS32、自动 KV、TP/DP/DSpark 启动及数值回归。
本轮再次执行 `bash format.sh ci`：Ruff check/format、Markdown、typos 通过；完整检查未通过。
阻断项仍为 Windows 应用策略、缺失的 `/bin/bash` / shellcheck、Python3 别名，
以及既有 `tools/repack_vq2a8_scales.py:30` 的 stdlib `re` forbidden-import 问题。
未为完成变基而修改这些与本次合并无关的实现或检查规则。

## 变基前审计：比较基线与规模

以下保留变基前的审计快照，历史提交号和统计不代表当前基线。
最初从 `feat/test_vq2a8_v0.3_op2` 的 `c5dccbea7` 创建分支，提交用户删除的三份文档并记录审计结果。

已从官方 remote 刷新两个分支，不能把与最新 main 的全部差异直接称作 VQ2A8 自研改动。

| 对象 | 固定提交 | 用途 |
| --- | --- | --- |
| 实际共同基线 | `b411aca2577f5e1858cd431fba183eaad4a37086`，2026-10-18 | 官方 `releases/v0.30.0`；用于计算本分支新增改动 |
| 审计源码 | `c5dccbea7470ff369fe863bbb8e0321f7f27118a` | 原分支源码；后续删除和本报告不改变推理代码 |
| 删除后的统计点 | `c8dc4e316` | 已删除 `test.md`、DSpark 吞吐指南、单卡吞吐指南 |
| 最新 release 快照 | `0c002b4b44cd2e7e12a094e6f778b62ed793afba`，2026-11-18 | 检查后续兼容性和修复缺口 |
| 最新 main 快照 | `c3afc3faab78a012cd519aba0e8f3b618eea3ca3`，2026-11-20 | 观察主线演进，不作为本分支功能归属统计基线 |

原分支相对共同基线有 49 个提交；最新 release 另有 199 个仅在其历史中的提交。
这是 Git 历史计数，不等于 199 个未修复问题，也不排除本分支实现了等效修复。
与 main 的 merge-base 更早，为 `ac1b7bceb`；其中混入 release 的回移提交，直接比较会放大“自研改动”的规模。

以下统计固定为 `b411aca25..c8dc4e316`，不含本报告及随后文档导航整理：

| 范围 | 变动文件 | 新增文本行 | 删除文本行 | 内容 |
| --- | ---: | ---: | ---: | --- |
| `csrc/` | 65 | 13,295 | 6 | 完整 FFN、接口与测试、公共 workspace/metadata 修复 |
| `vllm_ascend/` | 51 | 3,870 | 131 | 量化、加载、路由、runner、DSA/KV |
| `tools/` | 45 | 10,684 | 0 | checkpoint、服务、评测、CI、profiling 工具 |
| `tests/` | 97 | 28,630 | 17 | CPU 合同、独立 oracle、NPU 回归 |
| `docs/` | 13 | 2,818 | 0 | 保留的使用与格式文档 |
| 根目录 | 1 | 7 | 0 | `.gitignore` |
| `wheelhouse/` | 1 | — | — | PyArrow aarch64 wheel，46,834,633 bytes |
| 合计 | 273 | 59,304 | 154 | 二进制不计入文本行 |

复核命令：

```bash
git merge-base c5dccbea7 0c002b4b4
git rev-list --left-right --count 0c002b4b4...c5dccbea7
git diff --stat b411aca25 c8dc4e316
git diff b411aca25 c8dc4e316 -- vllm_ascend csrc
```

## 核心实现发生了什么变化

| 环节 | 分支新增或修改 | 代码入口 |
| --- | --- | --- |
| 模型与量化注册 | 增加 `vq2a8`；绑定 source-v3 safetensors inventory，校验完整专家覆盖、shape、dtype 和执行范围 | [vq2a8_config.py](../../vllm_ascend/quantization/configs/vq2a8_config.py) |
| 权重加载 | routed 专家分别加载 VQ2/MXFP4 字段；转换为 resident 完整 FFN bank 后释放源参数，权重内部采用 zN 打包布局、公开描述符为 ND；非 routed Linear 复用现有 FP8/非量化实现 | [vq2a8_gs32.py](../../vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py)、[format](../../vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py) |
| FFN 算子 | 一次完成 GateUp、SwiGLU、中间 MXFP8 量化、Down；标准 `_C_ascend` / ACLNN 接口 | [算子目录](../../csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/) |
| 路由与激活 | 沿用 MoE dispatch/combine；新增设备 counts/有效行校验、K32 MXFP8 量化及 padding 处理 | [MoE 执行](../../vllm_ascend/ops/fused_moe/vq2a8_gs32.py)、[Triton 激活](../../vllm_ascend/ops/triton/activation/vq2a8_gs32.py) |
| 图与内存 | MRV1/MRV2 接入、图 owner 持有、validity 聚合、fresh prefill warmup；满足条件的 GS32 MRV2 在自动 KV 前额外测量 decode 图内存 | [MRV2](../../vllm_ascend/worker/v2/model_runner.py)、[graph_memory.py](../../vllm_ascend/worker/v2/graph_memory.py) |
| EP / DP / DSpark | 对 GS32 添加容量、专家分布、draft 来源和基变换约束；复用既有通信和推测解码框架 | [EP](../../vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_ep.py)、[DSpark](../../vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_dspark.py) |
| 验收与评测 | source-v3 检查/repack、服务启动身份记录、精度与吞吐统计、分阶段 NPU CI、单步 decode profiling | [tools](../../tools/)、[测试说明](vq2a8_npu_ci.md) |

上游已经包含 DeepSeek-V4 主体、MRV2、DSpark、MoE 通信以及持久构建缓存。
相对实际基线，`setup.py`、`csrc/build.sh`、`csrc/scripts/build_cache.py`、`vllm_ascend/patch/`、
`vllm_ascend/envs.py` 没有新增差异；`csrc/build_aclnn.sh` 只增加完整 FFN 算子到 Ascend950 构建列表。
因此不能把整个 DSpark、构建缓存或现存 platform patch 归为此次 VQ2A8 新实现。

当前完整 FFN 面向 Ascend950；source-v3 使用自然输入列顺序，拒绝旧 `.perm`，只支持 W2/W2、W2/W4、W4/W4。
加载器严格检查 scale 位模式，不会静默截断或切换到 BF16 fallback。
GS32 的 PP/PCP/DCP 为 1，不开放 EPLB、LoRA、offload/sleep；
KV transfer 和异步调度的配置禁令已在后续改动中解除，仍待 TP2/DP1 的 NPU PD 及异步调度验收，见[运行时说明](vq2a8_gs32_runtime.md#调度配置)。
DP 为单节点 TP1+DP/EP 的 MRV2 路径，decode 图为 `FULL_DECODE_ONLY`。
其他维度和组合限制以配置校验及[运行时契约](vq2a8_gs32_runtime.md)为准，不能从上游支持矩阵推断 VQ2A8 全部支持。

## baseline 是否保持官方原样

**没有。** 原始 0731 checkpoint 使用已有量化方案，但运行它的本分支还包含以下公共路径改动。

| 公共改动 | 作用与影响边界 | 代码 |
| --- | --- | --- |
| ACLNN workspace 持有 | queued lambda 持有 workspace Tensor，避免异步调用时提前释放；影响所有使用此宏的算子 | [op_api_common.h](../../csrc/aclnn_torch_adapter/op_api_common.h#L739) |
| SAS/QLI metadata 初始化 | 初始化完整输出及 idle-core/reserved 区域，增加容量检查；原始 DSA 模型也会经过这些算子 | [SAS metadata](../../csrc/attention/kv_quant_sparse_attn_sharedkv_metadata/op_kernel_aicpu/kv_quant_sparse_attn_sharedkv_metadata_aicpu.cpp#L1011)、[QLI metadata](../../csrc/attention/quant_lightning_indexer_v2_metadata/op_kernel_aicpu/quant_lightning_indexer_v2_metadata_aicpu.cpp#L915) |
| DSA 输入量化复用 | 相容的 Q/KV、query/indexer 共享 MXFP8 输入；原始 FP8 模型满足条件时也启用 | [dsa_v1.py](../../vllm_ascend/attention/dsa_v1.py#L1951)、[cv_linear.py](../../vllm_ascend/ops/cv_linear.py#L123) |
| KV dtype/布局 | A5 DSV4 的 auto KV 与 FP8 attention plan 对齐；MRV1 保留 scheduler 规划后的 uniform group spec | [KV plan](../../vllm_ascend/attention/dsa_attn_kv_plan.py#L61)、[MRV1](../../vllm_ascend/worker/model_runner_v1.py#L5031) |
| 自动 KV 预算 | 使用上游 memory profiling 汇总的非 KV 消耗，不再覆盖掉其中部分持久分配；对 baseline 也生效 | [worker.py](../../vllm_ascend/worker/worker.py#L603) |
| native / 加载 / router | 原始 A5 DSV4 也检查 native bindings；权重名归一化、router 精度及 fallback、CaMem 延迟导入作用于公共路径 | [native_ops.py](../../vllm_ascend/models/deepseek_v4/native_ops.py)、[model.py](../../vllm_ascend/models/deepseek_v4/model.py#L1083)、[camem.py](../../vllm_ascend/device_allocator/camem.py#L57) |
| AllGather padding | 清理非 GS32 dispatch padding，FP8 通过 byte view 清零；可能增加 baseline 执行开销 | [token_dispatcher.py](../../vllm_ascend/ops/fused_moe/token_dispatcher.py#L417) |

相反，临时 KV 的额外图显存测量有严格 GS32 条件，普通 baseline 不执行；DP、DSpark、显式固定 KV 等路径也不执行。
“自动规划 KV”不表示所有组合都采用了同一种图内存预留方法。

目前两套精度命令得到的是“同一分支上，原始权重路径与 VQ2A8 路径”的对比。
若要声称相对未修改官方实现的收益，需要在匹配依赖的独立官方 checkout 上再测一组，分别保存版本、产物 hash、KV/图配置。
当前 baseline 的内存比例 0.8、VQ2A8 的 0.9 也不同；比较容量和吞吐时应明确记录，不能只对齐客户端并发。

## 深入审计发现

### P2：公开算子的设备 precision bitmap 缺少一致性校验

`CheckHostBitmaps` 在 bitmap 位于 Device 时直接返回成功（[ACLNN 参数检查](../../csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/op_api/aclnn_mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.cpp#L279)），
而 [Torch adapter](../../csrc/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/mixed_w2_w4_grouped_matmul_torch_adpt.h#L48) 要求输入同 NPU。
tiling 根据权重总长度判断 W2/W4 stage，kernel 根据设备 bitmap 累加每个专家的偏移，两者未做一致性验证。

静态构造：E=2，Gate 权重长 `3 × base`（一份 W2、一份 W4，`base = K × N / 4`），
设备 Gate bitmap 改为 `0b11`，Down 保持合法全 W4 配置，counts 为 `[0,1]`。
第二专家按 W4 从 `2 × base` 读取 `2 × base`，超出实际权重长度。
算子文档却宣称 bitmap 非法或字节数不匹配会在第一阶段报 `161002`，与设备输入路径不一致。

这是直接调用底层接口、传入无效 bitmap 时的越界风险；本轮未做 NPU 负向复现。
正常 `build_full_ffn_bank` 同时生成权重与 bitmap，保证它们一致，不能据此认定已有合法服务请求会触发故障。
后续应增加设备端一致性防护和负向 NPU 用例，或明确收紧接口前置条件并消除文档承诺差异；单纯修改文档不能消除越界风险。

### P2：长上下文吞吐测试失败或中断后可能长时间无法退出

[run_vq2a8_long_context_throughput.py](../../tools/tests/run_vq2a8_long_context_throughput.py#L330)
在 `ThreadPoolExecutor` 上下文中提交 HTTP 请求。异常时 `future.cancel()` 只能取消尚未运行的任务，
退出上下文又会等待运行中的请求，因此一个请求失败或 Ctrl-C 后，其他长请求仍可能阻塞退出。
默认 7200 秒是 socket 超时，也不是严格的请求总时限。

微型 CPU 复现：两个并发任务，一个立即报错，另一个延迟 0.8 秒；外层异常延迟 0.800 秒才抛出，慢任务已经执行完成。
现有快失败测试不覆盖“一个失败、另一个持续阻塞”的场景。
建议参照 [可终止并发请求实现](../../tools/vq2a8_concurrent_latency.py)，增加真正可终止的请求执行与该场景回归。
影响是评测取消与失败反馈延迟，不是模型输出数值错误。

### P3：GS32 MRV2 采样覆盖未接入 batch-sharded sampling

[MRV2 sample](../../vllm_ascend/worker/v2/model_runner.py#L1234)
在 GS32 validity pending 时走自身采样流程，调用全量 `compute_logits`，没有使用 `self.batch_sharder`。
官方 [vLLM v0.30.0 sample](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/worker/gpu/model_runner.py#L1405)
已包含 TP batch 分片、局部 logits 和结果聚合。

触发条件为 GS32 + MRV2 + TP>1、`max_num_seqs >= TP`，并显式开启 `enable_batch_sharded_sampling`。
本分支模型提供 `compute_logits_local`，上游初始化可显示 enabled，但 GS32 override 未使用它。
CPU 最小调用验证得到 `full_logits_calls=1`、`local_logits_calls=0`、`batch_sharder_calls=0`。
影响是该优化配置未兑现，未证明采样答案错误；默认文档没有主动开启此选项。
后续应复用上游采样流程插入 validity 检查，或在配置验证阶段明确拒绝未支持选项。

### 验证缺口与维护成本

- `bool(validity.all())` 仍会每次 forward 同步设备状态。它将检查集中到 runner，减少逐层同步，但不是零同步；后续已放开异步调度配置，该同步开销及状态复用仍需真机验证。
- `graph_memory.py` 的 CPU 测试使用简化 runner，能检查状态恢复/内存计算，不能证明真实 attention 初始化、图池和共享缓存无副作用。
- 现有 [full_graph](../../tests/e2e/nightly/test_vq2a8_gs32_full_graph.py#L84)、[EP](../../tests/e2e/nightly/test_vq2a8_gs32_ep.py#L116)、[DP](../../tests/e2e/nightly/test_vq2a8_gs32_dp.py#L76)、[DSpark](../../tests/e2e/nightly/test_vq2a8_gs32_dspark.py#L164) 整模型用例显式固定 KV，因此并未端到端验证精度文档使用的自动 KV 图内存测量路径。组件通过不代表该启动路径通过。
- 自动 KV 前的额外图测量只支持普通 GS32 MRV2 FULL decode。固定 KV、DSpark、DP 和 overlap 要各自做峰值显存验收。
- fresh-prefill warmup 在正式 KV 分配后备份借用的缓存页，产生额外临时峰值；较大 prefill token budget 与较高 memory utilization 的组合需要独立启动回归。
- NPU FFN 测试依赖真实模型库存；缺某种精度组合会 skip。本分支 NPU CI 脚本默认拒绝 skipped/xfail；显式 `--allow-missing-checkpoint-pairs` 只对白名单放行，结果为 `passed_with_coverage_gaps`、`coverage_complete=false`。手工只看 pytest 绿灯会高估覆盖。
- 本分支没有新增大面积 platform monkey patch，但 runner 中的直接 override 仍绑定上游私有接口；升级 vLLM 需复核 `sample`、图捕获、KV spec 和 DSpark 入口。
- `wheelhouse/` 中的 aarch64 wheel 与 `tools/download_hy4.sh` 是交付/辅助内容，不属于 VQ2A8 核心。后续上游 PR 应拆出制品和无关工具，避免随核心改动提交。

本次未发现能由当前证据直接证明的合法 GS32 服务路径 P0/P1 故障；这不等于完成设备级正确性或稳定性认证。
以上问题记录为后续工作，变基前审计未另行修改 kernel、采样或公共模型行为。
本轮变基纳入了上游变更，尚待 NPU 回归，不代表这些既有问题已经解决。

## 已随变基纳入的上游修复

变基前审计指出的下列三项 release 修复现已纳入，并检查了与分支改动的交叉位置：

| 官方提交 | 变化 | 对当前分支的意义 |
| --- | --- | --- |
| `db9ad1318` | DSV4 attention sink 通过参数 weight loader 加载 | baseline、DSpark、MTP 均保留官方 loader 路径及 TP/DSA-CP 处理 |
| `ce3353d91` | 按 decode capacity 分配 o_proj 静态交换 buffer | 保留官方容量规则；分支 MXFP8 输入复用没有覆盖该规则 |
| `dafb00fea` | MRV2 Gemma4 full/sliding KV 容量修复 | 保留官方共享池分支；该分支限定 Gemma4，不改变 DSV4 的分配路径 |

VQ2A8 专用 sink 仍直接 `copy_`，但 GS32 打包后会删除源专家参数并拒绝重复加载，当前不支持 live/layerwise reload。
因此不能把 baseline 的上游 reload 修复解读为 GS32 新增了动态重载支持。上述合并核对不代替 NPU 回归。

## 变基前审计验证与交付边界

验证环境为 Windows CPU，使用项目独立 CPU 测试解释器；未连接目标 Linux/NPU 主机。

| 检查 | 结果 | 解释 |
| --- | --- | --- |
| CPU contracts | 2107 passed，1 skipped | `tools/run_vq2a8_cpu_tests.py --suite all` 的合同阶段 |
| CPU tools | 1080 个不同用例通过，48 skipped，另 14 subtests passed | 首轮 1070 通过；7 个回环 HTTP 用例配置 NO_PROXY 后通过，3 个 shell 用例提供真实 Python3 别名后通过 |
| C++ kernel-host | 4 skipped | Windows 环境没有可用主机 C++17 编译器，没有执行 C++ 二进制验证 |
| 继承上游的构建缓存测试 | collection 阶段被阻断 | 缺少 Unix `fcntl`，未进入测试逻辑 |
| CANN 构建 / NPU kernel / TP/DP/DSpark | 未执行 | 本轮不具备目标硬件；不将历史结果当成本轮验收 |
| 文档检查 | 136 个本地链接、47 个 Bash 块通过 | 检查目标存在性及 Bash 语法；没有执行安装或服务命令 |

去重合计为 3187 passed、53 skipped，另 14 subtests passed；不是一次无环境调整的全绿运行。
Windows 的代理和 Python3 别名只在测试进程中调整，没有修改产品代码。
推送前已执行 `bash format.sh ci`：Ruff、Markdown、typos 等通过；完整检查未通过。
阻断项包括 Windows 应用策略、缺少 shellcheck、`/bin/bash` 与 Python3 路径，
以及既有 `tools/repack_vq2a8_scales.py:30` 的 stdlib `re` forbidden-import 问题；这些需要单独处理。

Linux/NPU 上继续按 [NPU CI](vq2a8_npu_ci.md) 先运行组件，再运行实际使用的 `tp4-b64`、DP 或 DSpark 套件。
公共 DSA/workspace 修改还应补同分支 baseline 回归；精度和吞吐记录须保留实际 server revision 与 native 产物 hash。
