# HY4 Flash 最小执行适配

这份适配默认提供普通自回归文本执行入口，作为分步适配的基础。目标是 Ascend 950DT、Model Runner V2、128×128 block-FP8 或 ModelSlim W4A8/W4A4 权重及 BF16 KV Cache。DFly 运行时、PD 分离、ACLGraph 和性能优化另行引入。

当前为实验性的短文本执行版本。功能冒烟不能替代完整模型精度和性能测试。

## 实现范围

- 复用上游模型骨架、iHC、MoE、权重映射及加载完整性检查。
- FP8、MXFP8 Linear 和 MXFP4 专家执行复用现有 Ascend 量化实现，没有修改公共量化文件。HY4 本地专家子类选择公共显式激活路径，保留 SiLU 前的 gate/up 截断。共享专家按其实际 Linear 格式选路，避免 W8A8 共享专家误用 W4A8 路由专家的融合路径。
- 复用公共 CacheOnlyAttentionLayer、完整历史页管理和 KV 分配器，没有新增缓存格式。
- IndexPool 复用上游张量数学；其 FP8 评分舍入属于模型算法，不是新增权重量化特性。
- Engram 从 #24524 的 `a006d90a` 复用 BF16/FP8/INT8 分组表加载、TP 分片、同机 DP 共享表、CPU 查表、只读 BF16 UVA、FP8 UVA、哈希和门控算子。公共 attention metadata 经 HY4 本地接口转换，不修改公共 worker 或 DS 模型。
- 公共 Engram 校验仅增加 HY4 架构分支，同机 DP 共享使用 HY4 自身加载逻辑；其他模型继续执行原校验。
- eager 执行中的稳定表映射可直接复用 UVA 查表。INT8 表和 FP32 group scale 均使用只读映射，在 NPU 按组反量化为 FP32；只有两者映射齐全才进入此分支，否则保留 CPU 查表及反量化。共享表仍需 `--engram-config` 显式指定 `dp_shared_memory=true` 和同机 DP > 1。
- VL 权重架构仅接通纯文本入口，图片和视频输入需要关闭。
- 给独立 DFly 运行时暴露公共 cache-only KV 视图和逐 token Top-K 快照；不新增 KV 分配器或改变普通 attention 的数学计算。

注意力按请求使用小查询块计算，IndexPool 从已缓存的 token key 重建分组。该基线保留完整历史，未实现滑窗回收或增量选页，长输入的速度和临时内存仍需真机检查。

## 环境与启动

使用包含当前 Ascend main 和其 `.github/vllm-main-verified.commit` 对应 vLLM 的源码环境。当前适配基于 vLLM `9d86a6a3`；不需要修改 setup.py 或增加算子构建依赖。

以下为短输入启动模板，权重路径替换为实际目录；FP8 权重尚待真机验证：

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve /models/Hy4-flash-FP8 \
  --served-model-name hy4-flash --port 8000 \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --enforce-eager --max-model-len 4096 \
  --max-num-seqs 8 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.75 \
  --engram-config '{"cpu_offload":true}' \
  --additional-config '{"enable_fused_mc2":0,"multistream_overlap_shared_expert":false}' \
  --limit-mm-per-prompt '{"image":0,"video":0}'
```

先用 AISBench 完成启动和短文本生成检查，再验证跨页、分块 Prefill、多请求 Decode 和长输入。所有测试保留 AISBench 原生日志和结果文件。

W4 权重沿用同一模板，替换模型目录并添加 `--quantization ascend`。支持的 ModelSlim 描述为 `W4A8_MXFP` 或 `W4A4_MXFP4`，group size 为 32；两者均复用公共 MXFP4 专家计算，可在普通自回归服务中执行。注意力和共享专家可以混用 `W8A8_MXFP8`，用于吸收 MLA 投影的 `kv_b_proj` 必须保留 `FLOAT`。服务器上已核对的两套 BF16 Engram 权重为：

| 权重 | 目录示例 |
| --- | --- |
| W4A8 | `/models/hy4flash_w4a8c8_ceilx_engram_rtg16_out` |
| W4A4 | `/models/hy4flash_w4a4c8_prefill_ceilx_engram_rtg16_out` |

这里的 `c8` 是既有目录名，本次执行仍使用 BF16 KV Cache。权重已离线处理的旋转不在运行时重复执行。Engram 表格式按实际 checkpoint 决定，不由 W4A8/W4A4 的专家量化配置推断。

## 验证状态

| 项目 | 状态 |
| --- | --- |
| CPU 数学与请求边界回归 | 已通过，实际命令及结果记录在 PR |
| W4A8 真实权重加载及短文本生成 | 950DT TP4+EP4，AISBench 两条请求成功：正常中文回复，乘法回复 156 |
| W4A4 真实权重加载及短文本生成 | 950DT TP4+EP4，AISBench 两条请求成功：正常中文回复，乘法回复 156 |
| INT8 G16 Engram 权重加载及短文本生成 | 950DT TP4+EP4，AISBench 两条请求成功；日志确认 G16 只读 UVA 查表 |
| FP8 权重端到端执行 | 待验证 |
| BF16 UVA / INT8 UVA、分组反量化及回退 | 真机 32 项通过；INT8 UVA 与 CPU 参考逐元素一致 |
| 全模型精度与吞吐 | 待验证，不沿用完整功能 PR 的结果 |
| 128K 输入和 C32 | 待验证 |
| 图片、视频、PD、ACLGraph | 本次范围外 |

## 与独立 DFly 运行时组合

安装 [DFly PR #25715](https://github.com/vllm-project/vllm-ascend/pull/25715) 后，可在上述 ModelSlim 启动模板增加：

```bash
--speculative-config '{"method":"dfly","num_speculative_tokens":5,"enforce_eager":true}'
```

两端代码组合仍使用 colocated TP4+EP4、BF16 KV 和 eager。模型侧将公共缓存几何及本次目标推理的完整 Top-K 行提供给 draft，并在读取 embedding 前处理异步验证中已废弃的负 token 槽位。DFly 的配置、权重加载、提议和采样由独立运行时处理；这里不复制它的实现。

该组合的真机冒烟及草拟、采信计数记录在两个 PR 中。长上下文、多请求、完整数据集精度、PD 和 ACLGraph 不由短回复验证覆盖。
