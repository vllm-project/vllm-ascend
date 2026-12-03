# GS32 VQ2/MXFP4 混合量化推理

本集成通过 vLLM 标准 safetensors 加载器和 Ascend 量化方案注册机制，
加载 `vq2_mixed_gs32_source` 版本 3 的 checkpoint。
每个路由专家的各个投影独立选择 VQ2 或 MXFP4。VQ2 只接受三字段，MXFP4 只接受两字段；
两者输入列均为自然顺序，带 `.perm` 的旧交付（包括恒等排列）会被明确拒绝。
Attention、共享专家和其他模型组件保留 checkpoint 中的数据类型，使用常规模型实现。

本集成面向 Ascend950 上的 DeepSeek-V4，默认使用 Model Runner V2，并保留 V1 的既有边界。
生产运行时使用标准 `_C_ascend.mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz` 完整 FFN。
支持同一专家的 GateUp/Down 组合为 VQ2/VQ2、VQ2/MXFP4、MXFP4/MXFP4；MXFP4/VQ2 明确拒绝。
新算子和 Torch 扩展通过标准构建统一安装；权重 scale 和裁剪值约束见[运行时接口](vq2a8_gs32_runtime.md#来源与接口)。
本地 CPU 合同测试不能替代目标软件栈上的数值、图回放和服务验收。

相关文档：[底层运行时](vq2a8_gs32_runtime.md) ·
[混合专家权重导出规范](vq2_mixed_gs32_export_spec_20261112.md) ·
[权重信息采集与 repack 判断](vq2a8_checkpoint_inspect.md)。

## 支持的执行模式

| 启动方式 | 行为 |
| --- | --- |
| 默认配置 | `quantization=vq2a8`；decode 捕获和回放，prefill eager 执行同一完整融合 |
| `--enforce-eager` | 关闭模型图捕获，仍调用相同的完整 FFN；运行记录中 `execution.enforce_eager=true` |

启动时不需要指定独立构建目录；旧 backend/fusion/execution/library/binary/runtime_dir 参数均明确报错。
独立量化和官方 GMM oracle 只存在于测试目录，不参与服务加载、图捕获或回放。

默认 `--parallel-mode tp-ep`：普通层使用 TP，路由专家使用整专家 EP，规模为 1、2、4、8。
新增 `--parallel-mode dp-ep --ep-size 4`：使用 TP1+DP4+EP4，普通层按 DP 复制，路由专家按 EP 分片。
DP 路径允许 MRV2、单节点内部 MP、DP2/DP4/DP8；不开放 TP 与 DP 同时大于 1 的混合拓扑。
每个 EP rank 保存完整的本地专家参数，专家按线性方式放置，公共 MoE 流程负责合并结果。
通信、容量及验收边界见[运行时并行说明](vq2a8_gs32_runtime.md#ep-通信与容量)。
AllGather 保持 BF16 分发，随后按 K32 准备 MXFP8 激活。MC2 在分发时完成 MXFP8 量化。权重输入列必须为自然顺序；
运行时不再支持 `.perm`，公共 MoE 流程中的 token 分发与结果合并仍保留。
完整 FFN 的本地专家按逻辑编号递增存储，设备端校验缺席专家的计数必须为零，
因此有效 token 行可按原顺序送入 FFN，无需构造 gather/inverse 或执行归位拷贝。
专用 metadata 只输出计数、有效性和 live-row summary，量化阶段不读取尾部 padding。
原生输出直接作为返回张量，默认仅处理 padding；额外数值及 validity 诊断通过
`tools/serve_vq2a8.py --enable-quantization-checks` 开启，见[运行时说明](vq2a8_gs32_runtime.md#可选量化诊断)。
这也适用于含空缺专家的 EP 本地分片；乱序、重复或越界的专家编号会被拒绝。
详细执行与存储边界见[完整 FFN 框架开销优化](vq2a8_gs32_runtime.md#完整-ffn-框架开销优化)。

完整 FFN 路径使用实际路由计数；容量仍受标准算子接口、整数尺寸及设备显存约束。
调度器仍通过 `max_num_batched_tokens` 限制每个 prefill 步骤的规模，
内存分配也必须满足设备可用显存的约束。
MRV2 的每 engine decode batch 上限通过 `--max-num-seqs` 设置，支持 1～64 的整数，默认 1。
启动器自动生成不超过上限的 2 的幂图桶，并加入上限本身；例如 B7 为 `[1,2,4,7]`，
B64 为 `[1,2,4,8,16,32,64]`。实际 decode batch 可以是区间内的任意整数，
调度器将其补齐到可容纳的图桶，结束的请求不要求其他请求同时结束。
DP1 时每个 rank 的路由容量为 `图桶 batch × top-k`，不除以 EP 数；当前模型 B64、top-k=6 时最多 384 行。
DP 模式还需乘以 DP 数，因为本地专家会处理各 DP engine 收集后的 token；DP4、本地 B16 的全局上限为 B64。
所有行数复用设备端元数据路由，保留单专家热点超过 128 行的处理。
增大 prefill chunk 不会扩大 decode 图；eager prefill 也不受上述 decode 图容量限制。

配置检查会在专家内存分配之前拒绝不支持的组合，包括：专家参数按张量切分、
PP/CP 大于 1、不在上述范围内的 DP 拓扑、EPLB、LoRA、未开放的推测解码配置、offload 和 sleep mode。
KV 传输和异步调度已在配置层放行，真机验证边界见[运行时说明](vq2a8_gs32_runtime.md#调度配置)。
MRV2 可显式选择同源原始 checkpoint 启用 DSpark5，目标与原始草稿分别使用 decode 图；
配置入口见[启动器](../../tools/serve_vq2a8.py)，独立硬件验收见 [DSpark 测试](../../tests/e2e/nightly/test_vq2a8_gs32_dspark.py)。
当前无 perm 主线权重没有 MTP 张量，
尚未验收与独立草稿的兼容性，使用 `--no-dspark`。
可在 `vllm serve` 的 `--additional-config` 中设置 `multistream_overlap_shared_expert=true`。
支持范围及各阶段的重叠窗口见[运行时说明](vq2a8_gs32_runtime.md#共享专家多流)。
完整 decode 图要求 `FULL_DECODE_ONLY`，以及启动器提供的 Ascend 图配置。
多序列图仅支持 MRV2；MRV1 保留单序列和捕获尺寸 `[1]`。
新增 DP 路径尚需目标 NPU 真权重验收；CPU 测试通过不代表四卡推理和性能已经验证。
普通解码的每步 token 预算必须不小于最大活动序列数，图桶最大值必须覆盖该上限。
DSpark5 按验证 query token 计量，预算和图桶容量需覆盖最大活动序列数的 6 倍。
新增图桶会占用更多图内存，KV cache 也需要支持实际并发的上下文总量；
配置支持 B64 不代表 64 个长上下文能同时放入设备内存。
prefill 保持 eager，图配置使用 `FULL_DECODE_ONLY`。

## 构建与 checkpoint 准备

按照[运行时构建说明](vq2a8_gs32_runtime.md#在目标主机上构建)执行标准安装。
完整 FFN、DeepSeek-V4 原生扩展及配套 ACLNN 算子必须来自匹配的代码与软件栈。
启动器检查注册 schema 并记录可见制品哈希；缺失或不兼容时直接报错。

本集成还包含 SAS 和 QLI v2 的 AICPU 元数据修正，用于验证固定输出布局并清空未使用的元数据槽位。
v0.30 的 FP8 attention 使用 `cann_ops_transformer` 和 608B KV 布局，
旧版本的 640B 内存缓存及旧 QLI 绑定不能直接复用；这不改变 source-v3 checkpoint 格式。
迁移框架时需要重新构建这些自定义算子。
每个 worker 在选择设备后，都会注册并检查所需的原生接口绑定。

在 Ascend950 上，DeepSeek-V4 的 `kv-cache-dtype=auto` 选择 FP8 attention KV：
SWA 和压缩 KV 都使用 608 字节的物理行；模型的 BF16 计算 dtype 不代表 KV 也使用 BF16。
显式选择 BF16 KV 时，使用 512 个 BF16 元素和对应的 BF16 attention 算子。
这套缓存规格由 MRV1/MRV2 共用，indexer K cache 的量化独立选择。

如果旧迁移版本在启动预热时报 `ori_kv head dimension ... 512. It should be 608`，
原因是默认 `auto` 被通用 dtype 解析器解析为 BF16，而 attention 仍选择 FP8 算子。
需要同步修复后的 attention KV dtype 解析代码，让 SWA 和压缩 KV 的分配与算子一致；
缩小 prefill chunk 或增大 KV 内存预算不能修正这个布局错误。
更新 Python 代码后重新启动服务即可应用此项修复，无须因此重新转换 checkpoint。
应先确认 `/v1/models` 返回成功，再验证首个生成请求；仅通过启动预热不代表完整推理验收。

当前分支使用 `DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero`；
由原始 `20261113` 目录按 [scale repack](../../tools/repack_vq2a8_scales.py) 生成，已有完整副本无需重复转换。
非 routed 张量的导出与转换边界见[导出规范](vq2_mixed_gs32_export_spec_20261112.md#7-非-routed-权重导出格式与-mtp-边界)。
历史 source-v1 的布局转换工具仅接收已满足自然输入列顺序的源权重，拒绝带 `.perm` 的输入：

```bash
python tools/convert_vq2_mixed_gs32_v3.py \
  --source "$SOURCE_MODEL" --output "$MODEL" --dry-run
python tools/convert_vq2_mixed_gs32_v3.py \
  --source "$SOURCE_MODEL" --output "$MODEL"
```

转换工具要求显式指定源目录和一个新的输出目录。
它会验证原始源文件清单，保留非路由专家的张量，并写出按专家独立命名的张量。
运行时仅接受 source-v3；旧版产物布局和开发诊断加载器不属于生产运行依赖。
加载时会检查索引与文件头的一致性、模型主体张量（非路由专家张量）的数据类型、张量重复或缺失，
以及本地专家归属。索引中的分片必须处于一致的目录深度，以匹配标准加载器的文件路径模式。

## 测试指南

各类测试分别使用独立指南。所有命令均在仓库根目录执行，
各指南说明所需输入、覆盖范围及结果格式。

| 测试类型 | 指南 | 服务启动方式 |
| --- | --- | --- |
| NPU CI 回归 | [VQ2A8 NPU CI](vq2a8_npu_ci.md) | 在指定的空闲卡上自行加载模型 |
| 专项延迟 | [性能套件脚本](../../tools/tests/run_vq2a8_performance_suite.py) | 对已有 HTTP 服务执行短输入及长上下文延迟测试 |
| 并发吞吐 | [吞吐测试](vq2a8_batch_throughput.md) | 提供 1/2/4/8 卡配置和五种可选负载，汇总 TPS、QPS、TTFT、TPOT 和实际并发 |
| 回答精度 | [VQ2A8 精度评测](vq2a8_accuracy.md) | 对已有 HTTP 服务执行 GPQA Diamond / AIME24 / AIME25 评测 |

### 启动并测试服务

[吞吐测试](vq2a8_batch_throughput.md)统一提供 TP1/2/4/8、DP2/4/8 的服务端和客户端命令，以及负载、前缀缓存和统计口径。
可选择单个、多个或全部五个场景，输出默认 1024 tokens，可在测试命令中修改。

### 专项延迟测试

[专项延迟套件](../../tools/tests/run_vq2a8_performance_suite.py)涵盖短输入、64K/256K/1M、上下文容量、
预检及 TTFT/TPOT 报告，并区分完整 1M 输入用例与输入较短的 `1m-window` 用例。

### 正确性与回归验证

NPU 数值回归、服务延迟和模型回答精度是独立的检查项。
数据集选择、离线数据包、原生评分和 baseline 分数对比见[精度评测指南](vq2a8_accuracy.md)。

### 一键 NPU 回归

[NPU CI 指南](vq2a8_npu_ci.md)介绍 `kernels`、`pr`、`nightly` 套件，
默认 Model Runner V2、可选 V1、产物要求、日志和通过条件。
默认组件为初始激活、设备路由、完整 FFN、EP 路由和 attention。真实专家数值对照只覆盖生产支持的三种组合，
缺少其中任一组合默认阻断；显式接受覆盖缺口的报告不能作为完整验收。
MXFP4/VQ2 不属于支持范围，不再自动接受这一历史组合的缺失。
具体规则见 [checkpoint 缺少真实专家组合时](vq2a8_npu_ci.md#checkpoint-缺少真实专家组合时)。

### 单项测试入口

CPU 和单项 NPU 测试命令见 [NPU CI 指南](vq2a8_npu_ci.md)，
可用于套件失败后的针对性诊断。

## Model Runner V2

VQ2A8 启动器默认通过上游已有的环境变量 `VLLM_USE_V2_MODEL_RUNNER=1` 使用 V2；
显式设置为 `0` 时保留 V1 选择。一键 NPU CI 的 runner 选择见 [NPU CI 指南](vq2a8_npu_ci.md)。
直接调用 vLLM 或单独运行整模型测试时，应显式设置所需 runner。
两种 runner 使用相同的 checkpoint、原生产物和 GS32 执行选项。
启用 decode 图时，prefill 仍以 eager 方式运行，MRV2 可配置 B1～B64 decode 图。
warmup、捕获和 eager 执行使用相同的完整 FFN 与元数据路径；
每次捕获独立分配的量化、中间激活、路由状态及输出缓冲区随图保留，多次回放不会继续增加保留对象。

两种 runner 使用相同的有效性检查职责划分：每个专家层写入固定的设备状态视图，
由一次汇总检查拒绝无效输出。
V2 在每次 forward 前重置这些视图；DP1 生成路径在同步与异步调度下都保存每轮独立快照，
接入原生异步输出，在其 copy event 完成后、交付前检查，不再为状态快照单独创建事件。
其他生成路径在提交 LM Head 计算后、采样前检查，并在 dummy/profile forward 返回前完成检查。
GS32 forward 若被中断，会清除待处理状态，避免后续采样调用使用不完整结果。
图捕获预热在捕获区域外验证输出；捕获期间的执行仅记录设备写入，不在主机端读取设备状态。

V2 复用 worker 已有的启动 prefill 入口。
它在 runner 空闲时临时借用非空 KV 页，强制使用 eager 执行，
并在成功或失败后恢复借用的页面、输入缓冲区、块表和 attention 元数据，
避免启动预热数据残留在第一个真实请求的缓冲区中。
服务执行路径不会因此增加逐层的设备到主机检查。

使用 `VLLM_USE_V2_MODEL_RUNNER=1` 运行 [NPU CI 指南](vq2a8_npu_ci.md)中的
同拓扑 eager/decode 图对比测试。
然后通过短请求、16K 请求和恢复请求，验证每个 rank 实际使用的 runner 及 decode 回放：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 VLLM_USE_V2_MODEL_RUNNER=1 \
python -m pytest -vv -s -x \
  tests/e2e/nightly/test_vq2a8_gs32_ep_long_context.py -k ep2 \
  --vq2a8-model "$MODEL"
```

报告包含各 worker 的 runner 类、有效性状态管理对象数量和实际 decode 回放次数。
V2 回放计数器仅由测试 RPC 安装，不属于生产钩子。
如果配置声明使用 V2，但实际运行 V1，该探测会失败。

进行专项延迟对比时，通过[启动器](../../tools/serve_vq2a8.py)配置 V2 服务和所需的上下文容量，
保持其他设置一致，使用[专项延迟套件](../../tools/tests/run_vq2a8_performance_suite.py)
重复执行短输入 128→128 和长输入 256K→1024 用例。
启动耗时、首个请求的 TTFT、稳态 TTFT/TPOT 应分别比较。
本地 CPU 测试覆盖生命周期和失败处理约定；NPU 编译、图执行、数值一致性和服务性能
必须在目标软件栈上验证。本次适配没有给出实测加速结论，也未解决已记录的长 prefill 性能回退。
