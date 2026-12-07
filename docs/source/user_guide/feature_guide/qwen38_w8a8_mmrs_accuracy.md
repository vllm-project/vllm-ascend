# Qwen3.8 W8A8 MMRS 实际误差统计

2026-12-01 在同一 A3、CANN 9.3.0、torch_npu 2.10.0.post7 环境补测。
参考结果为原来的 `npu_quant_matmul + BF16 ReduceScatter`，比较
`npu_mm_reduce_scatter_base(..., comm_mode="aiv")` 的 BF16 输出。
这是融合带来的算子差异，不是 W8A8 相对原始 BF16 模型的量化损失。

## 结果

同卡双 die（4、5）和跨物理卡（4、6），以及 ND/NZ 的统计结果相同。
以下最大误差、RMSE、相对 L2 取单个用例的最大值；余弦取最小值。
逐元素一致率按该类测试的全部有效输出元素汇总，补齐行单独验证为零。

| 权重来源 | 用例数 | 最大绝对误差 | 最大 RMSE | 最大相对 L2 | 最小余弦相似度 | 数值逐元素一致率 |
| --- | --- | --- | --- | --- | --- | --- |
| 随机 INT8 权重 | 168 | 0.5 | 7.033623e-4 | 1.654192e-5 | 0.999999999863 | 99.99997934% |
| checkpoint 抽样真实权重 | 72 | 0 | 0 | 0 | 1 | 100% |

`相对 L2 = ||融合输出 - 参考输出||₂ / ||参考输出||₂`。
两种拓扑、两种布局的输入种子相同，便于横向比较；累计元素数包含这些重复输入。
随机权重累计比较 1,006,746,624 个输出元素，有 208 个数值不同；真实权重累计
比较 786,554,880 个输出元素，数值差均为零。所有输出有限，旧容差检查违规数为零。

随机权重的非零差异仅出现在本次 M=128/256 的用例。目标 Prefill 的
M=2048/4096 在随机权重和抽样真实权重测试中均逐元素数值一致。
这只描述本次覆盖的 shape、种子及权重，不能推出所有输入均无差异。

## 最差元素的复核

最大绝对误差样例位于随机权重 `down_proj`、M=128、seed=2026：
参考值 68.5，融合值 69.0，差值 0.5，为该幅度附近一个 BF16 数值间隔。
该用例相对 L2 为 1.654192e-5、RMSE 为 7.033623e-4。

也统计了逐点相对误差，最大值为 **50%**。对应随机权重 `o_proj`、
M=256、seed=123，输出位置 `[168, 2744]`：

- 参考值 -0.125，融合值 -0.0625，绝对误差 0.0625。
- 原路径的两个 rank 局部 BF16 值为 -10.375、10.25，归约后为 -0.125。
- 用同一量化输入和 INT8 权重的整数点积，再以 FP64 scale 反量化，
  该点的全局参考为约 -0.075128961；这里只计算了诊断抽样点。

该点的局部分量相消，使较小的绝对差异对应较大的逐点相对比值。
因此同时保留逐点相对误差和相对 L2，不能仅看平均误差或余弦值。

## 覆盖范围与复现

随机权重：两种布局 × 两种拓扑 × 三个种子（19/123/2026）× 14 个 shape。
包含 `o_proj` 的局部 K=3072、`down_proj` 的局部 K=8704，N=5120，
M=128/256/512/1024/2048/4096，以及 M=17/257 的补齐用例。
激活和 weight scale 在不同 rank 上独立；统计在 CPU FP64 中执行。

真实权重取自 `/mnt/weight/Qwen3.8-27B-w8a8`，仅抽样：

- `model.language_model.layers.3.self_attn.o_proj`。
- `model.language_model.layers.0.mlp.down_proj`。

按 TP=2 对 K 切分，转为运行时 `[K_local, N]` 布局，scale 按 BF16 部署
参数类型加载。M=257/2048/4096，三个种子、两种布局、两种拓扑。
**激活仍为随机数据，没有运行整个模型，也没有使用真实模型中间激活。**

```bash
cd /workspace
ASCEND_RT_VISIBLE_DEVICES=4,5 python \
  /vllm-workspace/vllm-ascend/benchmarks/check_w8a8_mmrs_accuracy.py \
  --label same_card --port 29543
ASCEND_RT_VISIBLE_DEVICES=4,5 python \
  /vllm-workspace/vllm-ascend/benchmarks/check_w8a8_mmrs_accuracy.py \
  --label same_card_checkpoint --port 29545 \
  --checkpoint /models/Qwen3.8-27B-w8a8
```

跨物理卡改用 `ASCEND_RT_VISIBLE_DEVICES=4,6`、不同 label 和空闲端口。
原始记录位于服务器
`/home/ubuntu/qwen38-mmrs-20261201/workspace/mmrs-error-*.json`，
包含每个 shape、种子及 rank 的误差、误差平方和、有效元素数、最差值及显存峰值。
四次完整运行退出码均为 0。`mmrs-error-summary.json` 保存汇总；
`mmrs-error-worst-relative.json` 保存上述逐点误差诊断。

随后运行的[真实模型纯 Prefill 测试](qwen38_w8a8_mmrs_prefill.md)中，
4096-token 首请求的输出 token 和 top-5 logprobs 在基线、融合间完全一致。
这仅是单请求、单输出 token 的检查，多 token logprobs、评测集和完整模型精度仍待验证。
