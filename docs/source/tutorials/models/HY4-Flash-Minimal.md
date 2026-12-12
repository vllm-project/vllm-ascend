# HY4 Flash 执行适配

HY4 Flash 使用 Ascend 950、Model Runner V2 和公共 vLLM 模型/权重加载接口执行纯文本请求。支持 BF16、128×128 block-FP8、ModelSlim W4A8/W4A4 权重，BF16 或 FP8 KV Cache，以及 MooncakeConnectorV2 pull 模式 PD 分离。Decode target 图使用 `FULL_DECODE_ONLY` 和 FP8 KV。

## 功能和边界

- 模型骨架、iHC、MoE 和 checkpoint 完整性检查复用上游。W4 继续使用既有 HY4 量化子类保留 SiLU 前的 gate/up 截断，不修改公共量化算法。
- 注意力与 IndexPool 复用 #25730 的 CANN/Triton 分页实现；稀疏层和滑窗层共享物理页几何，FP8 页保留 IndexPool、位置、旋转字段和量化 scale。
- 公共 allocator 分配底层存储，HY4 backend 提供分组、视图和图元数据。Mooncake 仍使用公共完整请求 pull 流程；消费者重算最后一个 prompt token。
- ModelState 在标准输入准备阶段维护稳定的 hash、查表输出和设备元数据。图捕获、batch 选择与回放直接使用公共 `ModelAclGraphManager`。短、长上下文使用同一套完整路径图，由设备长度与掩码控制有效候选；不满足图条件的请求按公共调度规则执行 eager。
- Engram 支持 BF16、FP8、INT8 group scale、TP 分片和同机 DP 共享。BF16 和 INT8 表使用只读 UVA；INT8 的 FP32 group scale 也映射，在 NPU 反量化。映射不齐时保留 CPU tensor 查表。BF16 四层查表和 INT8 每层查表保持不同入口。
- 本 PR 不包含 CATLASS、共享专家前置重叠、FlashComm、PP 或视觉输入增强。DFly 运行时由独立 PR #25715 提供。

模型目录保留模型、注意力、Engram 三个实现模块，新增 backend/metadata 与轻量 cache 配置模块。底层 kernel 留在 `ops/triton/hy_v4_flash`，公共 KV/worker 仅增加必要的缓存扩展接线，V2 model_runner 无模型专属修改。

## 环境

配套上游 vLLM 为 `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`。使用 CANN 9.3 与当前 Ascend 950 运行环境，保留配套 torch_npu、Triton 和 CANN 算子版本。不需要修改 setup.py 或新增环境变量。

| 角色 | 权重目录示例 | TP / DP | 执行方式 |
| --- | --- | --- | --- |
| P | `/models/hy4flash_w4a4c8_prefill_ceilx_engram_rtg16_out` | 1 / 4 | eager |
| D | `/models/hy4flash_w4a8c8_ceilx_engram_rtg16_out` | 1 / 4 | FULL_DECODE_ONLY，FP8 KV |

权重目录中的 `c8` 不替代启动参数。两端均显式使用 `--quantization ascend`、`--dtype bfloat16` 和 `--kv-cache-dtype fp8`。注意力/共享专家可混用 MXFP8，吸收的 `kv_b_proj` 必须为 FLOAT。离线旋转不在运行时重复执行。

## 启动

先完成短输入功能检查，再扩展上下文和并发。P/D 两侧通过部署环境的 `launch_online_dp.py` 拉起四个独立 API rank，并配置外部负载均衡。每个模板收到设备、端口、DP 大小/rank/address/RPC port、TP 和 PCP 八个参数。

每个 rank 在启动前导出本物理设备对应的 `ASCEND_LOCAL_COMM_RES`，并设置：

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=127.0.0.1
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

两侧公共参数为：

```bash
--tensor-parallel-size 1 --data-parallel-size 4 --data-parallel-size-local 1 \
--data-parallel-external-lb --data-parallel-rank "$DP_RANK" \
--data-parallel-address 127.0.0.1 --data-parallel-rpc-port "$DP_RPC_PORT" \
--served-model-name hy4-flash --quantization ascend --dtype bfloat16 \
--kv-cache-dtype fp8 --enable-prefix-caching --enable-hybrid-kv-cache-manager \
--max-model-len 262144 --max-num-seqs 128 --max-num-batched-tokens 16384 \
--gpu-memory-utilization 0.85 --enable-expert-parallel --seed 1024 \
--engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
--additional-config '{"enable_fused_mc2":0,"multistream_overlap_shared_expert":false}' \
--limit-mm-per-prompt '{"image":0,"video":0}'
```

P 增加：

```bash
--enforce-eager \
--compilation-config '{"mode":0,"cudagraph_mode":"NONE"}' \
--kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30000,"engine_id":"hy4-p","kv_connector_extra_config":{"prefill":{"tp_size":1,"dp_size":4},"decode":{"tp_size":1,"dp_size":4}}}'
```

D 增加：

```bash
--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32],"max_decode_cudagraph_capture_tokens":512}' \
--kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30100,"engine_id":"hy4-d","kv_connector_extra_config":{"prefill":{"tp_size":1,"dp_size":4},"decode":{"tp_size":1,"dp_size":4}}}'
```

多机部署需替换监听/DP/传输地址、通信资源与端口。关闭 layerwise 传输。ACLGraph 不能只依据启动成功验收。验证时增加 `--cudagraph-metrics`，在真实生成后核对官方 `CUDAGraph Stats` 中的 `Runtime Mode` 为 `FULL`。

## 可选 DFly

安装 [PR #25715](https://github.com/vllm-project/vllm-ascend/pull/25715) 的配套运行时后，可为 D 增加：

```bash
--speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```

该运行时消费 target 的公共 cache 视图和 Top-K 快照；其配置、权重加载、草拟与采样仍由独立实现负责。

## 验证状态

本次迁移的状态与旧提交分开记录，不继承 #25730 完整组合的性能或精度成绩。

| 项目 | 状态 |
| --- | --- |
| 模型、paged KV、metadata CPU 回归 | 公共图管理器版本 217 项通过，20 个子测试通过 |
| 公共 cache/allocator/Mamba/图接口回归 | 373 项通过，runner 图相关另 45 项通过 |
| C8 gather 与 BF16/INT8 UVA 算子 | Ascend 950DT 36 项通过，包含真实 NPU/CPU 对齐 |
| 真实 P→KV→D、target 图回放与生成 | 公共图管理器，P DP2 + D DP2，AISBench 三轮 12/12 成功 |
| 完整精度与性能 | 未验证 |
| PP、视觉、多机 | 未在本次范围内 |

历史 `38962bde` 的 W4A8/W4A4/INT8 G16 短生成和 32 项 Engram 算子测试、以及先前独立 DFly 组合的草拟计数保留在 PR 记录中；它们不替代当前迁移的验证。所有新验证均使用 AISBench 并保留原生日志、预测和结果文件。

公共图管理器版本的真机功能检查使用 P W4A4 RTG16、D W4A8 BF16 RTG16，FP8 KV，EP2，P eager、D target FULL_DECODE_ONLY。物理 4/5 卡为 P、6/7 卡为 D；前四卡已有 M4 服务保持运行。功能容量为 16384 上下文、8 个最大序列、4096 个最大批 token；客户端并发 4、最多 64 输出 token、temperature 0、no_think。

短输入 30–33 token、分页输入 4640–4643 token 及同输入热缓存各发 4 条，三轮均零失败、零截断。两端均有实际请求，两个 D rank 都记录远端 KV 接收，官方图统计确认 `Runtime Mode=FULL`；Decode 四层 BF16 只读 UVA 同时生效。两道算术题分别返回 `156` 和 `15`，中文回复正常。原生配置、完整日志和 predictions 均归档下载并逐文件校验。

这些是功能检查，不构成数据集精度或性能对照。八卡 DP4/DP4、128K/C32、真实 FP8 checkpoint 和 INT8 G16 checkpoint 与 target 图的组合仍待验证。

本版删除私有 FlashAclGraphManager 和短/长双图切换，完整复用公共图管理器；V2 model_runner 文件与主线基线一致。此前 a85106a9 的私有管理器结果单独保留，不用于宣称本次性能一致。算子实现保持不变，尚未进行 ITL 对照或完整精度评测。
