# HisparseFusedQuantLightningIndexerManage

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

`hisparse_fused_quant_lightning_indexer_manage` 面向 HiSparse 稀疏 KV Cache 卸载场景。算子使用量化后的 Index Query 和 Index Key 进行因果 TopK 检索，维护源 Token 到 HBM Hot Slot 的映射，并输出供 Copy-SFA 使用的请求级回填计划。

A2/A3 使用 arch22 实现，Query 和 Key 采用 INT8，反量化系数采用 FP16。A5 使用 arch35 实现，Query 和 Key 采用 FP8 E4M3FN，反量化系数采用 FP32。三种平台的 Index Head 权重均采用 BF16。

## 参数说明

`B` 为请求容量，`T` 为 Query 容量，`N` 为 Index Head 数，`I` 为 Index Key 物理块数。张量均为 ND 格式。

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
| `cache_slots_pool` | 原地读写 | INT32 | `[POOL_SIZE, TOKEN_CAPACITY]`，保存跨调用的 Hot Slot 映射。 |
| `topk_src_ids` | 输出 | INT32 | `[T, 1, 2048]`，每路 Query 的 TopK 源 Token ID。 |
| `topk_dst_slots` | 输出 | INT32 | `[T, 1, 2048]`，与源 ID 配对的 Hot Slot，Resident 项为 `-1`。 |
| `topk_miss_counts` | 输出 | INT32 | `[T]`，每路 TopK 中缺失前缀的长度。 |
| `miss_src_ids` | 输出 | INT32 | `[B, 32768]`，每个请求需要搬运的源 Token ID。 |
| `miss_dst_slots` | 输出 | INT32 | `[B, 32768]`，与源 Token 配对的目标 Hot Slot。 |
| `miss_counts` | 输出 | INT32 | `[B]`，每个请求搬运计划中的有效项数。 |

## 约束说明

**SoC 与数据类型**

| SoC | Index Query、Index Key | 反量化系数 | `index_weights` 布局 |
|:---|:---|:---|:---|
| A2（`ascend910b`）、A3（`ascend910_93`） | INT8，arch22 | FP16 | BF16，连续 |
| A5（`ascend950`） | FP8 E4M3FN，arch35 | FP32 | BF16，行内连续，行步长可取 `N` 至 `UINT32_MAX` |

该接口用于推理，支持普通调用和 ACLGraph 捕获、回放。两套实现都读取 Query 和 Key 的反量化系数。各平台必须使用对应的数据类型。

**静态形状与布局**

- `B > 0`、`0 < T <= 14 * B`，池行数和 Index Key 物理块数均大于 0。Index Head 数 `N` 为 32 或 64，Head Dim 固定为 128，Index Key 的 KV Head 数固定为 1，Index Key 块长固定为 128。
- `index_block_table` 的每行宽度 `Wi` 为 1～16384。`cache_slots_pool` 的行宽必须等于 `TOKEN_CAPACITY = Wi * 128`，最大为 `2^21` 个 Token。主 KV 块长 `K = kv_block_size` 单独传入，可取 1～4096 的二次幂。Resident 表和 Hot 表宽度分别设置，均为正数。
- 所有输入与输出位于同一 NPU。Key 与 Key 反量化系数在物理块内连续，可在块之间留空。A2/A3 在多物理块时要求两者的块间步长分别至少为 16384 和 128 个元素，A5 在单物理块时也要求此下限。两者的块间步长均须能用 `uint32` 表示。除此之外，只有 A5 的 `index_weights` 支持行间留空，其余张量须连续。
- 调用方预分配六个 INT32 输出。`topk_src_ids`、`topk_dst_slots` 为 `[T, 1, 2048]`，`topk_miss_counts` 为 `[T]`，`miss_src_ids`、`miss_dst_slots` 为 `[B, 32768]`，`miss_counts` 为 `[B]`。空块标记须能用 INT32 表示。

**有效请求与缓存预算**

- `num_valid_rows` 的有效值为 `0 <= B_valid <= B`。有效请求占请求维度的连续前缀，累计 Query 结束位置严格递增，最后一个有效结束位置为 `T_valid <= T`。每个有效请求有 `Q = 1～14` 路 Query。图填充区域保持原值，`B_valid = 0` 时直接返回。
- 设该请求最后一路 Query 可见长度为 `A`，则 `Q <= A <= TOKEN_CAPACITY`。Index Key 表须覆盖 `ceil(A / 128)` 个逻辑块，主 KV 映射须覆盖 `ceil(A / K)` 个逻辑块。所有被访问的物理块索引须落入对应缓存的有效范围。
- 设 `L` 为已卸载满块的 Token 总数，`C` 为 Hot 缓存可用 Token 数。只有已写满且有可读 Host 副本的块才能卸载，其逻辑块号 `j` 须满足 `(j + 1) * K <= A`。未写满的尾块保持 Resident。存在卸载时，`L` 与 `C` 均为 `K` 的倍数，且 `0 < C <= 32640`。当 `L < C` 时，保留完整的 Hot 块表，只填充前 `L` 个 Slot。当 `L >= C` 时，容量须能容纳本轮选中的卸载 Token 并集。
- 存在卸载时，Hot 表的有效块从第 0 列连续排列，后续列填空块标记。有效 Hot 物理块须唯一。Hot 可写区域须与本轮使用的 Resident 区域及其他请求的可写区域互不重叠。
- `is_first_fill` 取 0 或 1。有效请求的 `req_pool_entries` 必须落在 `[0, POOL_SIZE)`，同一调用内互不重复，同一请求生命周期内保持固定。

**非法输入与图回放**

- Torch 入口校验静态形状、类型、设备和布局。调用方负责保证动态长度、物理块映射和缓存预算有效。
- 有效请求数越界时，内核直接返回。累计 Query 边界下降或超出 `[0, T]` 时，内核终止本批处理并清零有效请求前缀的 `miss_counts`。对于位置可安全确定且在更新池之前发现非法的单个请求，保留池行，能定位的 TopK 输出置 `-1`，相应缺失计数置 0。
- 图回放可以更新设备侧有效请求数、累计长度及填充标志。张量地址、形状、步长和标量属性沿用捕获值。

**请求状态与生命周期**

| 请求状态 | 行为 |
|:---|:---|
| 非卸载 | 实际范围内没有卸载块。逐路和请求级 Miss 计数均为 0。 `is_first_fill=0` 时跳过池行读写，`is_first_fill=1` 时将池行清为 `INT32_MIN`。 |
| 增量填充 | `0 < L < C`。首轮按源 ID 顺序填充，随后只追加新卸载的整页。Copy-SFA 在 Attention 前完成本轮追加，首次达到容量时重新首填。 |
| 首次填充 | `L >= C` 且 `is_first_fill=1`。先将各路 TopK 中的卸载 Token 去重并按源 ID 递增排列，再从其余卸载 Token 按源 ID 递增补到 `C` 项。清理池行并重建映射，目标 Slot 为 `[0, C)`，`miss_counts[b] = C`。 |
| 稳态卸载 | `L >= C` 且 `is_first_fill=0`。跨 Query 去重并按源 ID 递增输出缺失项，从本轮所有 Query 都未选中的 Hot Token 回收 Slot。有效计划中的目标 Slot 互不重复。 |

Resident 映射优先于 Hot 映射。池按完整源 Token ID 索引，池中无效位置使用 `INT32_MIN`。有效映射中，恰好 `min(L, C)` 个已缓存的卸载 Token 与 `[0, min(L, C))` 的 Hot Slot 一一对应。

- A5 的连续卸载和 Resident/Offloaded 混排在稳态下采用低分优先的淘汰策略。对本轮所有 Query 均未选中的 Hot Token，以各路 Query 得分的最小值作为淘汰分数。在淘汰分数相同且候选超过剩余回收名额时，优先回收编号较小的 Hot Slot。
- 全 Resident 时，A2/A3 的有效 TopK 按分数降序，同分项的次序未约定。A5 沿用 histogram TopK 的收集顺序，可见长度不足 2048 时按源 ID 递增输出全部可见 Token。全 Resident 请求的目的 Slot 均为 `-1`。
- 有卸载块时，每路 TopK 依次为 Miss、Hit 和填充。Miss 段和 Hit 段各自按源 ID 递增，Resident Hit 的目的 Slot 为 `-1`，填充位置的源 ID 和目的 Slot 均为 `-1`。
- 当 `L >= C` 时，首填中逐路 Miss 计数等于该路 TopK 的卸载 Token 数；即使所有路的 TopK 都命中 Resident，该请求仍需补齐到 `C` 项。每条请求级搬运计划只使用前 `miss_counts[b]` 项。首填的去重段和补齐段分别有序，稳态的整个有效前缀有序。

同一请求跨调用保持池行归属。第一次出现卸载块时须完成首填并实际执行回填计划，之后再进入稳态。池行复用、Hot 容量变化、Hot 物理页重排，或 Resident 归属及序列长度变化导致旧映射失效时，须重新首填。新增卸载满块后，若旧映射和 Hot 容量仍有效，可继续稳态。退出卸载后，可用全 Resident 请求并传入 `is_first_fill=1` 清理旧映射。

## 调用示例

以下张量由调用方准备，六个输出须预分配。调用返回 `None`。

```python
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch.ops._C_ascend.hisparse_fused_quant_lightning_indexer_manage(
    index_weights, query_dequant_scale, query,
    index_key_dequant_scale, index_key_cache, index_block_table,
    kv_block_size, resident_hot_block_null_value,
    resident_block_table, hot_block_table,
    actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows,
    is_first_fill, req_pool_entries, cache_slots_pool,
    topk_src_ids, topk_dst_slots, topk_miss_counts,
    miss_src_ids, miss_dst_slots, miss_counts,
)
```

对接 [HiSparse Copy-SFA](../hisparse_fused_scatter_copy_quant_sparse_flash_attention/README.md) 时，将 `miss_src_ids.unsqueeze(1)`、`miss_dst_slots.unsqueeze(1)` 和 `miss_counts` 分别作为三项搬运计划输入。

## 测试说明

在对应 SoC 的 vLLM Ascend 安装环境下运行以下命令。测试包含 100 个参数化用例，覆盖请求状态、MTP 路数、因果边界、长序列、索引页步长和 ACLGraph 回放，按芯片选择量化方式和 TopK 参考实现。

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hisparse_fused_quant_lightning_indexer_manage.py
```
