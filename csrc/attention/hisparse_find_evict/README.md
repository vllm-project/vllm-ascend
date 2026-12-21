# HisparseFindEvict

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

`hisparse_find_evict` 在 AICPU 上读取 [HiSparse QLIH](../hisparse_fused_quant_lightning_indexer_hit/README.md) 生成的请求快照和回填计划，更新源 Token 与 Hot Slot 的双向映射。卸载量小于 Hot 容量时，算子按顺序填充或追加槽位。达到容量后，算子重建映射或执行稳态替换，并从未受保护的槽位中选出下一轮的淘汰候选。

回填计划和评分键按批次行索引，映射、位图和候选列表按池行索引。算子校验请求代次，避免旧请求的追加计划写入已复用的池行。

## 参数说明

`B` 为请求容量，`P` 为状态池行数，`S` 为源 Token 容量，`H` 为 Hot Slot 容量。`S` 为 128 的倍数，最大为 `2^21`。`H` 为 32 的倍数，最大为 32768。张量均为 ND 格式。

| 参数名 | 输入/输出 | 数据类型 | 形状或含义 |
|:---|:---:|:---:|:---|
| `snapshot` | 输入 | INT32 | `[B, 8]`，各请求的执行模式、池行号、请求代次、Query 路数、KV 长度、Hot 容量、标志位和卸载 Token 数。 |
| `score_keys` | 输入 | UINT16 | `[B, 4, S]`，按请求和 Query 路数存放供 FindEvict 使用的评分键。 |
| `used_slot_bitmap` | 输入 | INT32 | `[P, H / 32]`，按池行记录本轮需保护的 Hot Slot，每位对应一个槽位。 |
| `miss_src_ids` | 输入 | INT32 | `[B, 32768]`，每个请求需要搬运的源 Token ID。 |
| `miss_dst_slots` | 输入 | INT32 | `[B, 32768]`，与源 Token 配对的目标 Hot Slot。 |
| `miss_counts` | 输入 | INT32 | `[B]`，每个请求搬运计划中的有效项数。 |
| `cache_slots_pool` | 原地读写 | INT32 | `[P, S]`，源 Token 到 Hot Slot 的正向映射，未缓存项为 `INT32_MIN`。 |
| `slot_src_pool` | 原地读写 | INT32 | `[P, H]`，Hot Slot 到源 Token 的反向映射，空槽位为 `-1`。 |
| `row_state` | 原地读写 | INT32 | `[P, 4]`，依次记录请求代次、状态、已填充槽位数和淘汰游标。 |
| `evict_slots` | 输出 | INT32 | `[P, 1024]`，为下一轮 QLIH 选出的候选 Hot Slot。 |
| `evict_counts` | 输出 | INT32 | `[P]`，各池行的有效候选数。 |

## 约束说明

**静态形状与布局**

- `B > 0`、`P > 0`。所有张量须位于同一 NPU 且连续。除 `score_keys` 为 UINT16 外，其余张量均为 INT32。
- `snapshot`、`score_keys` 和三项回填计划须来自同一次 QLIH 调用，按批次行排列。正反向映射、状态、位图和淘汰候选按池行排列，池行号由 `snapshot` 指定。
- `score_keys` 的末维须与正向映射的列数一致。反向映射的列数须为位图列数的 32 倍。每个池行预留 1024 个候选槽位，仅前 `evict_counts` 项有效。

**有效请求与缓存预算**

每个有效请求的 Query 路数 `Q` 为 1～4，KV 长度在 `[Q, S]` 内。设 `L` 为卸载 Token 数，`C` 为本轮可用 Hot 容量，`F` 为上一轮已填充槽位数。须满足 `0 <= L <= KV 长度`、`0 <= C <= H`。

| 请求状态 | 行为 |
|:---|:---|
| 清空（Clear） | `L = 0`，回填数为 0，清空该池行的映射。 |
| 首填（Fill） | `0 < L < C`，从槽位 0 开始连续填充 `L` 项。 |
| 追加（Append） | `0 <= F <= L < C` 且 `L > 0`，从槽位 `F` 开始追加 `L - F` 项。目标槽位须为空，源 Token 尚未缓存。 |
| 重建（Rebuild） | `L >= C > 0`，按计划重建全部 `C` 个槽位的双向映射。 |
| 稳态（Steady） | `L >= C > 0` 且 `F = C`，回填数不超过 `min(C, Q * 2048)`。只替换计划中的槽位。 |

**非法输入与图回放**

- 模式值不大于 0 或池行号越界时跳过该行。追加和稳态模式要求请求代次匹配、上一轮状态有效且游标在 `[0, C)` 内。有效池行的计划校验失败时，算子将 `row_state[row, 1]` 置为 `-1`。
- 同一批次内的有效请求不得共用池行。异步执行时，须等 FindEvict 完成后再复用输入缓冲区或读取更新后的状态。

## 调用示例

以下张量由调用方准备，两个候选输出须预分配。调用返回 `None`。

```python
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch.ops._C_ascend.hisparse_find_evict(
    snapshot, score_keys, used_slot_bitmap,
    miss_src_ids, miss_dst_slots, miss_counts,
    cache_slots_pool, slot_src_pool, row_state,
    evict_slots, evict_counts,
)
```

与 QLIH 分流执行时，FindEvict 须等待本轮 QLIH 完成。保留完整的 `miss_dst_slots` 缓冲区，其尾部可能存有评分键。下一轮 QLIH 复用缓冲区前须等待 FindEvict 完成。

## 测试说明

在对应 SoC 的 vLLM Ascend 安装环境下运行以下命令。测试与 QLIH 联合执行，使用 CPU 缓存模型核对双向映射、稳态替换和淘汰候选，并覆盖首次填充转稳态及 ACLGraph 回放。

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hisparse_fused_quant_lightning_indexer_hit.py
```
