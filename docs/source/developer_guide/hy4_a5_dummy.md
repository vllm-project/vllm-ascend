# Hy4 FP8 A5 纯文本适配草稿

本适配面向正式 `tencent/Hy4-FP8`，支持从 safetensors 加载纯文本模型。
DFly + HiSparse 组合已通过 CPU 回归，仍需在 A5 验证启动、请求和显存峰值。
`--load-format dummy` 生成随机参数，不能用于验证回答质量或真实权重映射。

## 参考版本与实现

- 参考镜像：`quay.io/ascend/vllm-ascend:hy4-1120-a5-openeuler`。
- 镜像源码层 SHA256：`aa1ff184071eccc2617508bba08b07ee09cfc02829cb002977c28366954d0263`。
- 迁移基线：vllm-ascend `b7a9c425da96ec5c80d7715ff5bda691ba5005dd`，vLLM `0.35.0`。
- vLLM 使用正式 `v0.35.0` 标签 `4cc0dd4cb95e7cbe783e2532778520cfda95b914`，与主线 A5 Dockerfile 一致。
- 模型配置版本：`78037597c0ed338334957bd94f881f6853cf5dc5`。

正式模型架构为 `HYV4VLForConditionalGeneration`，语言配置位于 `text_config`。
FP8 配方保留在根配置：compressed-tensors `float-quantized`，
权重采用静态对称 128×128 block FP8，输入采用动态对称 group-128 FP8。
仅按检查点配方选择量化层，不将 BF16 投影强行转成 FP8。

沿用镜像的 Ascend MLA 接入、indexer 尾部交错 RoPE、门控和 learned attention sink。
与镜像的全局替换不同，本实现通过独立架构注册及继承复用上游 decoder、iHC 和 MoE。
sink 通过现有 SFA 的 max/sum 统计修正输出，再做 V 投影；不新增底层算子。
compressed-tensors 的 `weight_scale` 名称接入主线 native block FP8 路径，
保留 FP8 权重和缩放值，不做 MXFP8 重量化。

## 当前范围

| 项目 | 状态 |
| --- | --- |
| 正式架构与嵌套配置注册 | CPU 检查通过 |
| MRV2 纯文本 M-RoPE 接口 | CPU 检查通过；三轴位置相同，delta 为 0 |
| FP8 配方选择、scale 名称及布局 | 已检查真实分片头和 CPU 加载样例，整模上卡待验证 |
| sink 数学语义与分组布局 | CPU 检查通过 |
| 纯文本 dummy、eager、BF16/FP16 KV | 组合验证使用 BF16 KV |
| TP8×DP1+EP8 | 组合验证目标，显存及通信仍待实测 |
| PP、PCP、DCP | 当前要求均为 1 |
| ACLGraph | TP8 DP1 HiSparse 支持选择主模型 FULL_DECODE_ONLY，DFly 保持 eager，设备验证待完成 |
| 动态 EPLB | 当前入口拒绝 |
| MTP / DFly | 镜像 DFly 已迁移到 MRV2；TP8、BF16 KV、eager；CPU 检查，上卡待验证 |
| flashcomm1 | 首轮关闭；未验证 |
| HiSparse | 已接入物理 decode 与 paged prefill 的 learned sink；组合 DFly 的 KV sharing，上卡待验证 |
| 视觉模块 | 本适配不构造，用户无需此功能 |
| 真实权重、精度、性能 | 已接入 safetensors，整模加载、精度和性能待上卡验证 |

DP 会复制非专家参数，dummy 仍会分配模型和运行时内存。
以当前 FP8 配方、不卸载权重、EP8 估算每卡部分权重：
TP1×DP8 约 119.60 GiB、TP2×DP4 约 104.28 GiB、
TP4×DP2 约 96.63 GiB、TP8×DP1 约 92.80 GiB。
这些静态小计尚未包含 router/iHC/indexer 等参数、scale、KV、工作区及加载峰值，
因此前三种不能作为单机 8×96 GiB 卡的全显存驻留方案；TP8 也十分紧张。
配置层未禁止 DP8，不等于当前机器具备相应容量。
配置理论上下文为 1,048,576；实际上下文容量尚未验证。
128k、并发 16 的容量基线未运行。

## 算子核查

以下为源码和目标环境动态库符号检查结果。DFly 组合未在 NPU 上执行。

| 功能 | 现有实现 |
| --- | --- |
| block FP8 输入量化 | `npu_dynamic_block_quant` / `aclnnDynamicBlockQuant` |
| FP8 投影与专家矩阵乘 | `npu_quant_matmul`、`npu_grouped_matmul` |
| DSA indexer | `npu_lightning_indexer` / `aclnnLightningIndexer` |
| 稀疏注意力及 max/sum | `_C_ascend.npu_sparse_flash_attention`，支持 `return_softmax_lse` |
| clipped SwiGLU | 主线 A5 的 Torch 组合实现；环境另有 `aclnnClippedSwiglu` |
| iHC、learned sink | 上游/适配器 Torch eager 组合实现 |

目前未发现必须新写底层算子的缺口。符号存在不代表 Hy4 的 shape、dtype、
版本组合已通过：仍须检查 indexer、吸收后 MLA、FP8 GMM 的实际执行。

## 组合验证命令

请在独立的 A5 测试环境使用本分支和上述 vLLM 版本，检查 CANN、TorchNPU 和自定义算子版本。
以下示例使用本地模型目录，请按实际路径修改。该版本完整仓库包含 245 个权重分片，
需要保留 `model.safetensors.index.json`、分片、配置和分词器。
`--safetensors-load-strategy lazy` 使用内存映射，避免启动时主动预读整个共享目录中的权重。
该选项与运行时的专家层预取相互独立。
若只验证随机参数流程，可将加载参数换为 `--load-format dummy` 并省略分片。

主模型过滤 `vit.*` 和 `model.dfly_layers.*`。DFly 仅加载内嵌的五层草稿、
末层归一化、融合层和隐藏状态校正层。固定步长推测不使用 confidence head。
草稿的词嵌入和输出头复用主模型。加载器按 rank 检查每个参数，包含合并投影的
两部分、每个本地专家的投影与 FP8 缩放值。缺失部分会中止加载。

使用相同参数做两次独立启动。先去掉 `--speculative-config` 一行验证 HiSparse 基线，
再加回这一行验证 DFly。运行前按下文核对主机内存和设备容量。

```bash
vllm serve /models/Hy4-FP8 \
  --host 127.0.0.1 \
  --served-model-name hy4-fp8 \
  --quantization compressed-tensors \
  --load-format safetensors --safetensors-load-strategy lazy \
  --dtype bfloat16 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1]}' \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --enable-expert-parallel \
  --max-model-len 4096 \
  --max-num-batched-tokens 512 \
  --max-num-seqs 1 \
  --distributed-executor-backend mp \
  --kv-cache-dtype auto \
  --block-size 128 \
  --gpu-memory-utilization 0.90 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --seed 1024 \
  --offload-backend prefetch \
  --offload-group-size 5 --offload-num-in-group 1 --offload-prefetch-step 1 \
  --offload-params mlp.experts \
  --attention-config '{"indexer_kv_dtype":"bf16","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":16384}}' \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":1,"transfer_backend":"native"}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --additional-config '{"fp8_mode":"native","enable_fused_mc2":0,"enable_flashcomm1":false,"weight_nz_mode":0}' \
  --port 8000
```

不要只将 TP 改为 1、DP 改为 8：这会复制非专家权重并超出当前显存预算。
服务就绪后还必须执行请求，不能只根据启动日志判定通过：

```bash
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4-fp8","prompt":"你好","max_tokens":8,"temperature":0,"ignore_eos":true}'
```

确认组合启动时日志显示 `hy4_dfly`，请求完成且生成 8 个 token。
再用超过 512 个 token 的输入检查分块 prefill 到 decode 的切换，输入与输出之和需在 4096 以内。
记录投机步数、草稿 token 数和接受数。随机权重的接受率不能用来判断模型效果。

主模型仅捕获固定形状的 decode，示例设置一个请求，三个投机 token 加一个 anchor。
prefill 和 DFly 均走 eager。保留 `weight_nz_mode=0` 避免预取时在图内进行 ND 到 NZ 的转换。
如需对照全 eager 路径，将 `--compilation-config` 一行换为 `--enforce-eager`。

## 无卡检查

在没有映射任何 `/dev/davinci*` 的 CPU 容器中运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS= python3 -m pytest -q \
  tests/ut/models/test_hy4_a5_dummy.py \
  tests/ut/hisparse/test_miss_stats.py \
  tests/ut/models/test_hy4_dfly.py \
  tests/ut/attention/test_hy4_hisparse_sink.py \
  tests/ut/attention/test_kimi_hisparse_sfa.py \
  tests/ut/quantization/methods/w8a8/test_compressed_fp8_block.py \
  tests/ut/quantization/configs/test_compressed_tensors_config.py \
  tests/ut/attention/test_sfa_v1.py \
  tests/ut/model_executor/test_offloader.py
```

扩展 CPU 回归包含 HiSparse worker 和原生 swap-count 采集回归。
DFly 回归覆盖真实 `ModelConfig` / `SpeculativeConfig` 的配置构造和 MRV2 factory，
目标 top-k 的逐层快照、accepted anchor、causal block、逐步 hidden correction 和修正后的 logits。
HiSparse 回归覆盖分块 sink、空行清零和已有混合 prefill/decode 路径。
组合回归覆盖 FP8 尾块、拒绝后的锚点、跨行分块、无效行、目标写入隔离及原生计数。
这些检查无法代替真实设备上的请求和算子测试。

## 专家权重预取

示例中的 `--offload-group-size 5` 每组卸载一层 `mlp.experts`。按 78 层计算，
15 层原始 FP8 专家权重约占全机 135 GiB 主机内存。还需预留 scale、锁页、初始化峰值、
HiSparse host pool 和各 worker 开销。每个 rank 的单层预取缓冲约为 1.125 GiB。
预取会在每次前向时搬运专家权重，须与 HiSparse 的历史 KV 调入分开测量。

## HiSparse 与 DFly 的组合约束

正式检查点在根配置携带五层 DFly，不能用 preview 的普通自回归 MTP 替代。
`method=mtp` 由兼容配置分支转换到注册的 `hy4_dfly` speculator，内部复用 MRV2 DFlash 的
block input preparation、metadata、lookahead 和采样缓存；没有改动 model runner。
该 draft 不请求 EAGLE auxiliary hidden states，使用目标最终 hidden states。
目标模型 TP8+EP8，五层 dense draft TP8、关闭 EP，均为 DP1/PP1/PCP1/DCP1。

每层 draft 的 KV reader 指向根配置指定的 target layer；Core HiSparse 负责绑定相同的
Resident/Hot/Host 页面与 owner residency map。每个 draft layer 保留独立的 top-k workspace。
快照在指定 target attention 执行后保存，避免后续层覆盖目标共享 scratch。
DFly 的历史 TopK 通过 HiSparse resolver 读取。anchor 和 mask 对应的 KV 放在当前层的私有工作区，
在历史行压紧后按因果顺序拼入 SFA 输入。它们不进入目标层的 Resident 页面或 Host 镜像。
DFly 保留独立的 slot mapping，目标层的地址不会被拒绝的草稿覆盖。
每个 owner 和 reader 都要求独立的 index group，且设备缓存步幅、KV 行宽和数据类型一致。

DFly 量化配置单独暴露 128×128 权重块尺寸。复制的 Q-A 与 KV-A 投影拼接后为
`[2048, 576]`，最后 64 行使用一个部分块，总计 21 行 scale。内部边界和分片尾块仍须对齐。

三个 speculative tokens 加一个 anchor：`2048 + 4` 对齐到 128 后为 2176。
HiSparse buffer 需要至少 `4 * 2176 = 8704`；示例使用 16384，保证 target/reader 几何一致。
组合路径要求显式 `device_buffer_size`，不能沿用旧脚本的 8192。
不启用 adaptive verification、LoRA 或草稿图捕获；BF16 主 KV/indexer 是当前目标。
INT8 主 KV/indexer、ACLGraph 回放和跨卡实际通信仍待验证。

## 单条 63k 输入 + 3072 输出的容量预算

按 63k=63000，长度为 66072；若按 63*1024，则长度为 67584。
BF16 MLA 每 token 每 rank 为 `78 * (512 + 64) * 2` 字节，66072 时约 5.53 GiB。
21 层 full indexer 的 BF16 K128 另约 0.331 GiB/rank（不含 padding）。
HiSparse 的 16384 行 Hot payload 约 1.371 GiB/rank，另有 Resident、resolver 和 staging。
这些均是静态计数，不能替代实际 allocator 峰值。

当前 native host pool 是各 rank 私有，TP8 的完整历史 MLA 约需 44.2 GiB 主机内存。
每 rank 分配 6 GiB 共预留 48 GiB，加上示例的专家权重约为 219 GiB，尚未包含其他开销。
4k 示例的 1 GiB host pool 不适用于这个长度。请重新核算 DFly、KV、工作区和初始化峰值。
长上下文容量尚未实测。

## 可选的原生 swap-count 采集

采集依赖 eager 下的 Python 回调。先将上文的 `--compilation-config` 一行换为 `--enforce-eager`，
保留 MRV2、TP8/DP1 和无 microbatching 配置，再增加以下参数。

```bash
export VLLM_SERVER_DEV_MODE=1
# 在原有 vllm serve 命令中增加：
--worker-extension-cls vllm_ascend.hisparse.miss_stats.MissStatsExtension
```

这里复用已有 worker extension 和 `/collective_rpc`，没有增加环境变量或配置键。
注册 extension 本身不开始采集。服务就绪且没有未完成请求时手动开始：

```bash
curl --fail http://127.0.0.1:8000/collective_rpc \
  -H 'Content-Type: application/json' \
  -d '{"method":"hisparse_miss_begin","kwargs":{"collection_id":"hy4-run01","output_dir":"/workspace/hisparse-miss","max_calls":4096}}'
```

检查所有 rank 的回执后，使用原来的请求脚本。请求全部结束后手动导出：

```bash
curl --fail http://127.0.0.1:8000/collective_rpc \
  -H 'Content-Type: application/json' \
  -d '{"method":"hisparse_miss_end","kwargs":{"collection_id":"hy4-run01"}}'
```

运行中仅将原生 resolver 的 `swap_counts`、请求槽位、有效行数、错误码和很小的
TopK 边界视图复制到预分配设备缓冲，并记录已有 CPU batch 元数据。
不求和、不统计命中、不计算比率、不逐步回传 CPU；结束时才同步并导出。
每个实际 resolver leader 独立记录，包含 DFly reader，不重复统计共享 follower。
`max_calls` 是每组上限（1..65536），begin 回执给出每 rank 的缓冲字节数；
溢出、缺组或执行中途结束会使离线统计失败，不能把缺数据当作零。
同名导出不会覆盖，下一轮应使用新的 `collection_id`。

离线筛选和汇总可在 CPU 上进行；单请求 Decode 示例：

```bash
python -m vllm_ascend.hisparse.miss_stats_analysis \
  /workspace/hisparse-miss/hy4-run01.rank*.json --decode-requests 1
```

必须提供全部 8 个 TP rank 的完整导出，默认统计 TP rank 0，避免重复逻辑访问。
`--all-tp-ranks` 显式统计全部 rank 的物理总量；两者都会保留各 rank 结果。
不传 `--decode-requests` 则选择所有实际 Decode 步；指定 N 时只保留实际 Decode
请求数等于 N 的步，允许同一步混有 prefill，但 prefill/padding 不计入。

分子为原生去重 union 的 Host 搬入行数，分母为 query KV 引用数，先汇总再相除。
DFly 的 2176 列含 padding，不能直接当作分母，也不乘共享层数或 draft token 数。
新采集的 DFly reader 标记为 `history_only`，分母仅统计送入 resolver 的历史引用。
本地 anchor 和 mask KV 不参与换入或分母计算。离线分析保留对旧版含 causal 后缀数据的兼容。
历史不足完整 TopK 时保留 swap-count，比例标为不可用。该比率不等同于独立 Hot miss 概率。
`load_format` 随数据导出，dummy 结果不能代表真实权重下的 miss 率。
本次没有加入 Resident 分类、压测控制器、自动停止或图模式采集。
