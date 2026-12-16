# Hy4 FP8 A5 dummy 适配草稿

本适配面向正式 `tencent/Hy4-FP8` 的纯文本 dummy bring-up。
目前只完成代码迁移和 CPU 检查，尚未验证 NPU 启动、请求、显存或数值精度。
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
| FP8 配方选择、scale 名称及布局 | CPU 检查通过；真实加载未验证 |
| sink 数学语义与分组布局 | CPU 检查通过 |
| 纯文本 dummy、eager、BF16/FP16 KV | 首轮上卡目标，尚未执行 |
| TP8×DP1+EP8 | 当前基础目标；显存、通信及请求均未实测 |
| PP、PCP、DCP | 当前要求均为 1 |
| ACLGraph、动态 EPLB | 当前入口拒绝，待后续扩展 |
| MTP / DFly | 镜像 DFly 已迁移到 MRV2；TP8、BF16 KV、eager；CPU 检查，上卡待验证 |
| flashcomm1 | 首轮关闭；未验证 |
| HiSparse | 已接入物理 decode 与 paged prefill 的 learned sink；组合 DFly 的 KV sharing，上卡待验证 |
| 视觉模块 | 本适配不构造，用户无需此功能 |
| 真实权重、精度、性能 | 未验证；当前入口拒绝真实加载 |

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

已通过源码和目标环境动态库符号检查以下基础路径；未在 NPU 上执行算子。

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

## 后续上卡命令草案

以下命令尚未执行；本轮按用户要求不使用卡。
先在具备匹配 CANN、TorchNPU、自定义算子的 A5 环境安装本分支，保持已有 transformers 版本。
不要直接把源码 editable 安装到参考镜像而保留不匹配的旧 vLLM。

模型目录只需非权重文件；182 的目录为 `/mnt/data/models/Hy4-FP8`，
挂载到容器 `/models/Hy4-FP8`。
已核验 49 个仓库文件约 25.2 MiB，无 245 个 safetensors 权重分片。
`model.safetensors.index.json` 是索引，不是权重数据。

```bash
cd /workspace
vllm serve /models/Hy4-FP8 \
  --served-model-name hy4-dummy \
  --load-format dummy \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --enable-expert-parallel \
  --max-model-len 4096 \
  --max-num-batched-tokens 512 \
  --max-num-seqs 1 \
  --distributed-executor-backend mp \
  --kv-cache-dtype auto \
  --block-size 128 \
  --kv-cache-memory-bytes 2147483648 \
  --attention-config '{"indexer_kv_dtype":"bf16","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":16384}}' \
  --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":1,"transfer_backend":"native"}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --additional-config '{"fp8_mode":"native","enable_fused_mc2":0,"enable_flashcomm1":false}' \
  --port 8000
```

不要只将 TP 改为 1、DP 改为 8：这会复制非专家权重并超出当前显存预算。
服务就绪后还必须执行请求，不能只根据启动日志判定通过：

```bash
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4-dummy","prompt":"你好","max_tokens":8,"temperature":0}'
```

## 无卡检查

在没有映射任何 `/dev/davinci*` 的 CPU 容器中运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS= python3 -m pytest -q \
  tests/ut/models/test_hy4_a5_dummy.py \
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
另已用实际模型目录校验所有 49 个文件 SHA256，
并成功读取配置、tokenizer。未进行完整模型构造、HTTP、NPU 或真实权重测试。
目前不能宣布完整模型适配通过，也不填写准确率或性能数据。

## 恢复原脚本功能的剩余工作

主线 MRV2 已有 `AscendPrefetchOffloader`，模型的 `make_layers` 也经过 offloader。
可先研究只卸载 `mlp.experts`，保留注意力权重常驻；先验证 FP8 权重转置、scale 别名、
CPU 存储同步和静态缓冲绑定，再测试 H2D、首请求和显存峰值。
候选参数如下，尚未上卡验证：

```bash
--offload-backend prefetch \
--offload-group-size 16 \
--offload-num-in-group 1 \
--offload-prefetch-step 1 \
--offload-params mlp.experts
```

按 78 层选择每组最后一层，会卸载 4 层专家（15、31、47、63）。
仅原始 FP8 专家权重需约 36 GiB 主机内存；单预取缓冲需每 rank 约 1.125 GiB。
若将 group size 改为 4，则卸载 19 层，原始主机专家权重约 171 GiB。
当前 NPU 容器的主机内存限额为 64 GiB，不满足后一方案的预算；
较轻的 36 GiB 方案仍须核实随机初始化的临时 FP16 张量、锁页及 8 个 worker 的 CPU 内存峰值。
不能把 HiSparse 的 KV host pool 当作这部分权重内存。

## HiSparse 与 DFly 的组合约束

正式检查点在根配置携带五层 DFly，不能用 preview 的普通自回归 MTP 替代。
`method=mtp` 由兼容配置分支转换到注册的 `hy4_dfly` speculator，内部复用 MRV2 DFlash 的
block input preparation、metadata、lookahead 和采样缓存；没有改动 model runner。
该 draft 不请求 EAGLE auxiliary hidden states，使用目标最终 hidden states。
目标模型 TP8+EP8，五层 dense draft TP8、关闭 EP，均为 DP1/PP1/PCP1/DCP1。

每层 draft 的 KV reader 指向根配置指定的 target layer；Core HiSparse 负责绑定相同的
Resident/Hot/Host 页面与 owner residency map。每个 draft layer 保留独立的 top-k workspace。
快照在指定 target attention 执行后保存，避免后续层覆盖目标共享 scratch。
DFly 不重新计算 context KV，仅写 lookahead 中的 anchor/mask block。

三个 speculative tokens 加一个 anchor：`2048 + 4` 对齐到 128 后为 2176。
HiSparse buffer 需要至少 `4 * 2176 = 8704`；示例使用 16384，保证 target/reader 几何一致。
组合路径要求显式 `device_buffer_size`，不能沿用旧脚本的 8192。
不启用 adaptive verification、LoRA 或图捕获；BF16 主 KV/indexer 是当前目标。
INT8 主 KV/indexer、图模式和跨卡实际通信仍待验证。

## 单条 63k 输入 + 3072 输出的容量预算

按 63k=63000，长度为 66072；若按 63*1024，则长度为 67584。
BF16 MLA 每 token 每 rank 为 `78 * (512 + 64) * 2` 字节，66072 时约 5.53 GiB。
21 层 full indexer 的 BF16 K128 另约 0.331 GiB/rank（不含 padding）。
HiSparse 的 16384 行 Hot payload 约 1.371 GiB/rank，另有 Resident、resolver 和 staging。
这些均是静态计数，不能替代实际 allocator 峰值。

当前 native host pool 是各 rank 私有，TP8 的完整历史 MLA 约需 44.2 GiB 主机内存。
给每 rank 6 GiB pool 将预留全机 48 GiB；加 group16 的原始专家卸载约 36 GiB，
已超过当前容器 64 GiB 限额。不能直接把示例的 host_pool_gib 改成 64：TP8 私有 pool 会预留约 512 GiB。

4k 示例的 1 GiB host pool 和 2 GiB device KV pool 也不是 66k 配置。
要尝试 66k，先增加容器主机内存并重算权重卸载、DFly 参数、KV/工作区与初始化峰值；
如采用 group8，原始专家卸载约 81 GiB，外加 48 GiB host pool，仍不含其他 CPU 开销。
可以按 256 GiB 容器内存做候选预算，但这不是已验证的最低配额。
本轮没有修改用户容器资源，没有运行长请求，无法承诺 TP8 下的 66k 容量。

## 可选的原生 swap-count 采集

仅适用于上文的 eager、MRV2、TP8/DP1、无 microbatching 配置。启动时增加：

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
离线脚本按当前 Hy4 完整有效历史前缀及 DFly 紧凑 causal 后缀约定校验边界；
历史不足完整 TopK 时保留 swap-count，比例标为不可用。该比率不等同于独立 Hot miss 概率。
`load_format` 随数据导出，dummy 结果不能代表真实权重下的 miss 率。
本次没有加入 Resident 分类、压测控制器、自动停止或图模式采集。
