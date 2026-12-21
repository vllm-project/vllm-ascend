# HisparsePreparePlan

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

`hisparse_prepare_plan` 在 AICPU 上为 HiSparse 解码准备 Source、Resident 和 Hot 块表，计算有效请求数、池行号、Query 累计结束位置和 KV 长度。源块表和 Hot 块表按批次行读取，Resident 块表按绑定的池行读取。

算子将本轮页表和序列长度与历史记录比较。请求首次出现、Hot 块发生变化、序列缩短、卸载页数减少或卸载量首次达到 Hot 容量时，算子置位 `first`。卸载量仍低于容量时，追加回填只需置位 `bulk`，无需每轮重建映射。

## 参数说明

`B` 为请求行数，`T` 为 Query Token 容量，`P` 为请求池容量，`B <= P`。`Ws`、`Wr` 和 `Wh` 分别为三张输入块表的列数，`W = max(Ws, Wr, Wh)`。历史张量额外保留一行供未绑定请求使用。张量均为 ND 格式。

| 参数名 | 输入/输出 | 数据类型 | 形状或含义 |
|:---|:---:|:---:|:---|
| `starts` | 输入 | INT32 | `[B + 1]`，各请求的 Query 起始位置及批次结束位置。 |
| `requests` | 输入 | INT32 | `[T]`，各 Query Token 对应的请求编号。 |
| `lengths` | 输入 | INT32 | `[B]`，各请求的 KV 序列长度。 |
| `states` | 输入 | INT32 | `[P]`，请求编号到状态池行号的映射，负值表示未绑定。 |
| `source` | 输入 | INT32 | `[B, Ws]`，按批次行排列的 Host 源块表。 |
| `resident` | 输入 | INT32 | `[P, Wr]`，按状态池行排列的 Resident 块表，空块值为 0。 |
| `hot` | 输入 | INT32 | `[B, Wh]`，按批次行排列的 Hot 块表。 |
| `last_hot` | 原地读写 | INT32 | `[P + 1, Wh]`，各池行上一轮的 Hot 物理块号。 |
| `last_pages` | 原地读写 | INT32 | `[P + 1]`，各池行上一轮的卸载页数，首次调用前初始化为 `-1`。 |
| `last_seq` | 原地读写 | INT32 | `[P + 1]`，各池行上一轮的 KV 序列长度。 |
| `tables` | 输出 | INT32 | `[3, P, W]`，依次存放 Source、Resident 和 Hot 块表，短行补 0。 |
| `valid` | 输出 | INT32 | `[1]`，有效且已绑定的请求数。 |
| `entries` | 输出 | INT32 | `[B]`，请求对应的池行号，未绑定行使用临时行 `P`。 |
| `ends` | 输出 | INT32 | `[B]`，各请求的 Query 累计结束位置。 |
| `seq` | 输出 | INT32 | `[B]`，各请求的 KV 序列长度。 |
| `first` | 输出 | INT32 | `[B]`，QLIH 的首次填充标志，1 表示重建状态。 |
| `bulk` | 输出 | INT32 | `[B]`，Copy-SFA 的批量回填标志，首次填充或未填满时追加均置 1。 |
| `page_stride` | 输入 | Python int | Resident 和 Hot 物理块号的缩放倍数，取正整数，Source 块号保持不变。 |

## 约束说明

**静态形状与布局**

- `0 < B <= P`、`T > 0`。所有张量均为同一设备上的 INT32 张量。三张输入块表允许行间填充，列步长须为 1，行步长不得小于列数。其余张量须连续。
- `source` 和 `hot` 至少有 `B` 行，`resident` 至少有 `P` 行，三张表的列数均须为正。`tables` 的形状为 `[3, P, W]`，其中 `W = max(Ws, Wr, Wh)`。
- 逻辑块长固定为 128，空块值为 0。`1 <= page_stride <= INT32_MAX`，缩放后的物理块号须在下游缓存的有效范围内。每个请求最多使用 255 个 Hot 块，即 32640 个槽位。

**有效请求与图回放**

- `starts` 须包含 `B + 1` 个非负、单调不减的 Query 边界。有效请求排在批次前部，`requests` 须覆盖实际 Query 范围。`lengths` 中的序列长度不得为负。
- 有效请求编号和绑定的池行号均须在 `[0, P)` 内。负的状态池行号表示未绑定。填充行和未绑定行共用临时行 `P`，不计入 `valid`。

**请求状态与生命周期**

- `last_hot`、`last_pages` 和 `last_seq` 均须为临时行预留空间。首次调用前将 `last_pages` 初始化为 `-1`，后续调用须保留同一索引组的历史记录。
- 同一批次内的有效请求须绑定不同池行。请求缺席一轮后再次出现时，即使 Hot 块号未变，也会重新首填。

## 调用示例

以下张量由调用方准备，七个输出须预分配。调用返回 `None`。

```python
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch.ops._C_ascend.hisparse_prepare_plan(
    starts, requests, lengths, states,
    source, resident, hot,
    last_hot, last_pages, last_seq,
    tables, valid, entries, ends, seq,
    first, bulk, page_stride,
)
```

对接 [HiSparse QLIH](../hisparse_fused_quant_lightning_indexer_hit/README.md) 和 [HiSparse Copy-SFA](../hisparse_fused_scatter_copy_quant_sparse_flash_attention/README.md) 时，分别将 `first` 和 `bulk` 作为两者的首次填充标志。

## 测试说明

在对应 SoC 的 vLLM Ascend 安装环境下运行以下命令。测试使用主机 C++ 编译器编译 PreparePlan 核心逻辑，与 Torch 实现逐步对比，覆盖卸载页数变化、Hot 块替换、请求复用和不同页步长。

```bash
pytest -sv tests/ut/hisparse/test_plan_pipeline.py
```
