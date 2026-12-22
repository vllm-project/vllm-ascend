# HisparseFusedQuantLightningIndexerHit

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

`hisparse_fused_quant_lightning_indexer_hit` 在 AI Core 上对量化的 Index Query 和 Index Key 进行因果 TopK 检索，区分 Resident、Hot 命中和缺失项。算子合并同一请求下最多 4 路 Query 的缺失项，生成供 Copy-SFA 使用的回填计划，并将请求快照、槽位保护位图和评分键交给 [HiSparse FindEvict](../hisparse_find_evict/README.md) 更新映射。

A3 使用 INT8 和 FP16 反量化系数，A5 使用 FP8 E4M3FN 和 FP32 反量化系数。两种平台的 Index Head 权重均采用 BF16。

## 参数说明

`T` 为 Query 容量，`N` 为 Index Head 数（32 或 64），`I` 为 Index Key 物理块数。`Wi`、`Wr` 和 `Wh` 分别为 Index、Resident 和 Hot 块表的列数，`S = Wi * 128`。`B` 为请求容量，`P` 为状态池行数，`S` 为源 Token 容量，`H` 为 Hot Slot 容量。`S` 为 128 的倍数，最大为 `2^21`。`H` 为 32 的倍数，最大为 32768。张量均为 ND 格式。

| 参数名 | 输入/输出 | 数据类型 | 形状或含义 |
|:---|:---:|:---:|:---|
| `index_weights` | 输入 | BF16 | `[T, N]`，逐 Query、逐 Index Head 的聚合权重。 |
| `query_dequant_scale` | 输入 | FP16 / FP32 | `[T, N]`，Query 反量化系数。 |
| `query` | 输入 | INT8 / FP8 E4M3FN | `[T, N, 128]`，TND 排布的量化 Index Query。 |
| `index_key_dequant_scale` | 输入 | FP16 / FP32 | `[I, 128, 1]`，逐 Key Token 的反量化系数。 |
| `index_key_cache` | 输入 | INT8 / FP8 E4M3FN | `[I, 128, 1, 128]`，按物理块存放的量化 Index Key。 |
| `index_block_table` | 输入 | INT32 | `[B, Wi]`，Index Key 的逻辑块到物理块映射。 |
| `kv_block_size` | 输入 | Python int | 主 KV 缓存的块长，取 1～4096 的二次幂。 |
| `resident_hot_block_null_value` | 输入 | Python int | Resident 表和 Hot 表共用的空块值，须在 INT32 范围内。 |
| `resident_block_table` | 输入 | INT32 | `[B, Wr]`，逻辑源块到 Resident HBM 物理块的映射。 |
| `hot_block_table` | 输入 | INT32 | `[B, Wh]`，逻辑 Hot 块到 HBM 物理块的映射。 |
| `actual_seq_lengths_query` | 输入 | INT32 | `[B]`，各请求的 Query 在 TND 布局中的累计结束位置。 |
| `actual_seq_lengths_key` | 输入 | INT32 | `[B]`，各请求最后一路 Query 可见的实际 KV 长度。 |
| `num_valid_rows` | 输入 | INT32 | `[1]`，设备侧有效请求行数。 |
| `is_first_fill` | 输入 | INT32 | `[B]`，1 表示初始化，0 表示沿用已有映射。 |
| `req_pool_entries` | 输入 | INT32 | `[B]`，各请求对应的池行号。 |
| `cache_slots_pool` | 输入 | INT32 | `[P, S]`，源 Token 到 Hot Slot 的正向映射，未缓存项为 `INT32_MIN`。 |
| `req_epochs` | 输入 | INT32 | `[B]` 或 `[P]`，请求代次。按请求或池行索引，用于识别复用的池行。 |
| `row_state` | 输入 | INT32 | `[P, 4]`，依次记录请求代次、状态、已填充槽位数和淘汰游标。 |
| `evict_slots` | 输入 | INT32 | `[P, 1024]`，上一轮 FindEvict 选出的候选 Hot Slot。 |
| `evict_counts` | 输入 | INT32 | `[P]`，各池行的有效候选数。 |
| `used_slot_bitmap` | 原地读写 | INT32 | `[P, H / 32]`，按池行记录本轮需保护的 Hot Slot，每位对应一个槽位。 |
| `score_keys` | 输出 | UINT16 | `[B, 4, S]`，按请求和 Query 路数存放供 FindEvict 使用的评分键。 |
| `snapshot` | 输出 | INT32 | `[B, 8]`，各请求的执行模式、池行号、请求代次、Query 路数、KV 长度、Hot 容量、标志位和卸载 Token 数。 |
| `topk_src_ids` | 输出 | INT32 | `[T, 1, 2048]`，每路 Query 的 TopK 源 Token ID。 |
| `topk_dst_slots` | 输出 | INT32 | `[T, 1, 2048]`，与源 ID 配对的 Hot Slot，Resident 项为 `-1`。 |
| `topk_miss_counts` | 输出 | INT32 | `[T]`，每路 TopK 中缺失前缀的长度。 |
| `miss_src_ids` | 输出 | INT32 | `[B, 32768]`，每个请求需要搬运的源 Token ID。 |
| `miss_dst_slots` | 输出 | INT32 | `[B, 32768]`，与源 Token 配对的目标 Hot Slot。 |
| `miss_counts` | 输出 | INT32 | `[B]`，每个请求搬运计划中的有效项数。 |
| `slot_src_pool` | 输入 | INT32 | `[P, H]`，Hot Slot 到源 Token 的反向映射，可选，默认为 `None`。 |

## 约束说明

**SoC 与数据类型**

| SoC | Index Query、Index Key | 反量化系数 | `index_weights` 布局 |
|:---|:---|:---|:---|
| A3（`ascend910_93`） | INT8，arch22 | FP16 | BF16，连续 |
| A5（`ascend950`） | FP8 E4M3FN，arch35 | FP32 | BF16，行内连续，行步长不小于 `N` |

**静态形状与布局**

- 所有张量须位于同一 NPU。`B > 0`、`0 < T <= 4 * B`，Index Head 数为 32 或 64，Head Dim 为 128。Index Key 的 KV Head 数为 1，块长为 128。Key 和反量化系数在各自的块内连续。
- `1 <= Wi <= 16384`，正向映射和评分键的末维均为 `S = Wi * 128`。反向映射的列数须等于位图列数的 32 倍。
- 主 KV 块长 `kv_block_size` 须为 1～4096 的二次幂。对接 PreparePlan 时使用块长 128，Resident 和 Hot 的空块值均为 0。

**有效请求与缓存预算**

- `0 <= num_valid_rows[0] <= B`。有效请求排在批次前部，Query 累计结束位置严格递增且不超过 `T`。每个有效请求有 1～4 路 Query，最后一路可见的 KV 长度不超过 `S`。
- 同一批次的有效请求须使用互不重复的池行，行号在 `[0, P)` 内。复用池行时须更新请求代次并重新初始化映射。
- 仅卸载已有 Host 副本的完整 KV 块。卸载量小于 Hot 容量时按源 Token 顺序填充或追加。达到容量时，Hot 区须能容纳各路 Query 选中的卸载 Token 并集。

**请求状态与生命周期**

- `used_slot_bitmap` 在首次使用前清零。上一轮 FindEvict 完成后，才能读取更新后的映射和淘汰候选，或复用上一轮的评分缓冲区。图回放时只消费有效请求及其对应的 Query 输出。

## 调用示例

以下张量由调用方准备，位图和八个输出须预分配。调用返回 `None`。

```python
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch.ops._C_ascend.hisparse_fused_quant_lightning_indexer_hit(
    index_weights, query_dequant_scale, query,
    index_key_dequant_scale, index_key_cache, index_block_table,
    kv_block_size, resident_hot_block_null_value,
    resident_block_table, hot_block_table,
    actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows,
    is_first_fill, req_pool_entries, cache_slots_pool,
    req_epochs, row_state, evict_slots, evict_counts,
    used_slot_bitmap, score_keys, snapshot,
    topk_src_ids, topk_dst_slots, topk_miss_counts,
    miss_src_ids, miss_dst_slots, miss_counts,
    slot_src_pool,
)
```

对接 [HiSparse Copy-SFA](../hisparse_fused_scatter_copy_quant_sparse_flash_attention/README.md) 时，将 `miss_src_ids.unsqueeze(1)`、`miss_dst_slots.unsqueeze(1)` 和 `miss_counts` 分别作为三项搬运计划输入。

## 测试说明

在对应 SoC 的 vLLM Ascend 安装环境下运行以下命令。测试覆盖 1～4 路 Query、首次填充、稳态替换、混合请求、因果边界、长序列和 ACLGraph 回放，按芯片选择量化方式，并与原生 TopK 和 CPU 缓存模型对比。

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hisparse_fused_quant_lightning_indexer_hit.py
```
