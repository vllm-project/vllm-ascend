# HY4 Flash 最小执行适配

这份适配只提供普通自回归文本执行入口，作为分步适配的基础。目标是 Ascend 950DT、Model Runner V2、128×128 block-FP8 或 ModelSlim W4A8/W4A4 权重及 BF16 KV Cache。投机推理、PD 分离、ACLGraph 和性能优化另行引入。

当前为待真机验证的开发版本。CPU 回归不能证明真实权重能够启动，也不能替代模型精度和性能测试。

## 实现范围

- 复用上游模型骨架、iHC、MoE、权重映射及加载完整性检查。
- FP8、MXFP8 Linear 和 MXFP4 专家执行复用现有 Ascend 量化实现，没有修改公共量化文件。HY4 本地专家子类选择公共显式激活路径，保留 SiLU 前的 gate/up 截断。
- 复用公共 CacheOnlyAttentionLayer、完整历史页管理和 KV 分配器，没有新增缓存格式。
- IndexPool 复用上游张量数学；其 FP8 评分舍入属于模型算法，不是新增权重量化特性。
- Engram 支持 NPU 表或普通 CPU 查表后回传，保留上游 TP 分片及权重加载。未引入 UVA、共享表或异步查表优化。
- VL 权重架构仅接通纯文本入口，图片和视频输入需要关闭。

注意力按请求使用小查询块计算，IndexPool 从已缓存的 token key 重建分组。该基线保留完整历史，未实现滑窗回收或增量选页，长输入的速度和临时内存仍需真机检查。

## 环境与启动

使用包含当前 Ascend main 和其 `.github/vllm-main-verified.commit` 对应 vLLM 的源码环境。当前适配基于 vLLM `9d86a6a3`；不需要修改 setup.py 或增加算子构建依赖。

以下为待验证的短输入启动模板，权重路径替换为实际 FP8 目录：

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

这里的 `c8` 是既有目录名，本次执行仍使用 BF16 KV Cache。权重已离线处理的旋转不在运行时重复执行；本次未加入 INT8 Engram 表、UVA 或融合量化优化。

## 验证状态

| 项目 | 状态 |
| --- | --- |
| CPU 数学与请求边界回归 | 已通过，实际命令及结果记录在 PR |
| FP8、W4A8、W4A4 权重真实加载及首个请求 | 待验证 |
| 全模型精度与吞吐 | 待验证，不沿用完整功能 PR 的结果 |
| 128K 输入和 C32 | 待验证 |
| 图片、视频、投机推理、PD、ACLGraph | 本次范围外 |
