# HisparseFusedScatterCopyQuantSparseFlashAttention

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

`hisparse_fused_scatter_copy_quant_sparse_flash_attention` 在一次调用中完成映射 DRAM 到 HBM Hot KV 缓存的回填，并对调用方给定的 TopK KV 执行稀疏注意力。Query 和输出采用 BF16 或 FP16。量化作用于 KV 缓存，A2/A3 使用 INT8，A5 使用 FP8 E4M3FN。

## 参数说明

`B` 为请求容量，`T` 为 Query 容量，`H` 为 Query Head 数，`P` 为缓存页大小。张量均为 ND 格式。

| 参数名 | 输入/输出 | 数据类型 | 形状或含义 |
|:---|:---:|:---:|:---|
| `query` | 输入 | BF16 / FP16 | `[T, H, 576]`，包含 512 维压缩 Query 和 64 维 RoPE Query。 |
| `hbm_kv_bytes` | 原地读写 | INT8 字节视图 | `[HBM_BLOCKS, P, 1, 656]`，Resident 与 Hot 共用的 HBM 页池。 |
| `dram_kv_bytes` | 输入 | INT8 字节视图 | `[DRAM_BLOCKS, P, 1, 656]`，设备可访问的映射 DRAM。 |
| `resident_block_null_value` | 输入 | Python int | Resident 表使用的空页标记，须在 INT32 范围内。 |
| `source_block_table` | 输入 | INT32 | `[B, Ws]`，逻辑源块到 DRAM 页的映射。 |
| `resident_block_table` | 输入 | INT32 | `[B, Wr]`，逻辑源块到 Resident HBM 页的映射。 |
| `hot_block_table` | 输入 | INT32 | `[B, Wh]`，逻辑 Hot 块到 HBM 页的映射。 |
| `actual_seq_lengths_query` | 输入 | INT32 | `[B]`，各请求的 Query 在 TND 布局中的累计结束位置。 |
| `actual_seq_lengths_key` | 输入 | INT32 | `[B]`，各请求包含本轮新增 Token 的逻辑 KV 长度。 |
| `is_first_fill` | 输入 | INT32 | `[B]`，1 表示首次填充，0 表示稳态。 |
| `topk_src_ids` | 输入 | INT32 | `[T, 1, 2048]`，源 Token ID，缺失项位于有效前缀最前，前缀后的填充项为 `-1`。 |
| `topk_dst_slots` | 输入 | INT32 | `[T, 1, 2048]`，与源 ID 配对的 Hot Slot，Resident 项允许为 `-1`。 |
| `topk_miss_counts` | 输入 | INT32 | `[T]`，各 Query 的缺失前缀长度。 |
| `copy_src_ids` | 输入 | INT32 | `[B, 1, 32768]`，请求级回填计划中的源 Token ID。 |
| `copy_dst_slots` | 输入 | INT32 | `[B, 1, 32768]`，与源 Token 配对的目标 Hot Slot。 |
| `copy_counts` | 输入 | INT32 | `[B]`，每个请求搬运计划中的有效项数。 |
| `scale_value` | 输入 | Python float | 注意力缩放系数，须可表示为有限的 FP32 值。 |
| `attention_out` | 输出 | BF16 / FP16 | `[T, H, 512]`，数据类型与 Query 一致，由调用方预分配。 |

### A5 分离 Query 入口

`torch.ops._C_ascend.hisparse_fused_scatter_copy_quant_sparse_flash_attention.split_query` 使用 BF16 的 `query[T, 64, 512]`，并在原参数末尾追加 `query_rope[T, 64, 64]`。两者的末维须连续，头维允许包含填充。内核直接把两段数据读入 L1，保留原有搬运计划和输出布局。此入口要求 `T <= 2048`、`B <= 128`、Resident 与 Hot 表宽不超过 8192、HBM 总行数不超过 INT32 上限，且缩放系数为正。其他布局仍使用打包入口。

## 约束说明

**SoC 与内核选择**

| SoC | KV latent 编码 | 执行路径 |
|:---|:---|:---|
| A2（`ascend910b`）、A3（`ascend910_93`） | INT8 | arch22 通用 ACLNN 内核 |
| A5（`ascend950`） | FP8 E4M3FN | arch35 通用 ACLNN 内核，或满足下列条件时走 A5 优化流水 |

本接口用于推理，支持普通调用和 ACLGraph 捕获、回放。三种平台都以 INT8 张量传入 KV 字节视图，实际字节编码须对应上表。Query 和输出均支持 BF16、FP16。

A5 优化流水要求同时满足 `query.dtype == BF16`、`H = 64`、`scale_value > 0`、`B <= 128`、`T <= 2048`、`Wr <= 8192`、`Wh <= 8192`，且 `HBM_BLOCKS * P <= INT32_MAX`。其他满足通用约束的 A5 输入走 arch35 通用路径。

**静态形状与布局**

- `0 < B <= INT32_MAX / 16`、`0 < T <= 16 * B`，`H` 可取 1、2、4、8、16、32、64、128。`query` 为 `[T, H, 576]`，调用方预分配 `[T, H, 512]` 的 `attention_out`，且类型与 Query 相同。`scale_value` 转为 FP32 后须为有限值。
- HBM 和 DRAM 均为 `[blocks, P, 1, 656]`，块数为正且须能用 `uint32` 表示。两侧共用页大小 `P`，取 1～4096 的二次幂。每 Token 依次存放 512 字节量化 latent、128 字节 BF16 RoPE 和 16 字节 FP32 反量化系数。
- KV 最内维步长为 1，相邻 Token 步长为 656 字节，页间步长至少为 `P * 656` 字节。三张块表形状分别为 `[B, Ws]`、`[B, Wr]`、`[B, Wh]`，表宽均为正且不超过 `INT32_MAX`。各表列步长为 1，行步长至少等于自身表宽。
- 请求级长度、填充标志和搬运计数为 `[B]`，逐 Query 缺失计数为 `[T]`。两张 TopK 表为 `[T, 1, 2048]`，两张搬运计划表为 `[B, 1, 32768]`。块表和其余元数据均为 INT32。除 KV、块表和分离 Query 允许上述步长外，其余张量须连续，所有张量须使用 Query 所在的 NPU 设备。

**动态长度、映射与搬运计划**

- 有效请求的累计 Query 结束位置严格递增，每请求有 1～16 路 Query，最后一个有效位置不超过 `T`。首个零值或重复的结束位置标记后续填充行。调用方须提供完整的因果可见 TopK，包含所有希望参与计算的尾块 Token。算子只消费给定的选中项和搬运计划。有效源 ID 须位于该路 Query 的因果可见范围内。有效 TopK 为空时输出全零，填充行的输出保持原值。
- Source 页号小于或等于 0 时无效。Resident 空页仅由 `resident_block_null_value` 标记，该标记须能用 INT32 表示。Hot 页 0 有效。所有实际访问的物理页须在对应缓存范围内。Resident 命中时优先读 Resident，其他有效 TopK 项须提供可解析的 Hot Slot。
- `is_first_fill` 取 0 或 1。`topk_miss_counts[t]` 不能超过该路 Query 的有效 TopK 数（最多 2048）；缺失项位于有效 TopK 的最前面。`0 <= copy_counts[b] <= 32768`，只读取每行有效计划前缀。32768 限制计划项数，Hot Slot ID 的取值由 Hot 表和实际缓存容量决定。
- 首次填充计划须覆盖本轮需初始化的 Hot Slot。稳态计划以请求为单位，覆盖各 Query 缺失项的去重并集。共享缺失须映射到同一 Hot Slot。每个请求的有效目标 Slot 须互不重复，可写区域须与其他请求的可写区域及本轮仍需读取的 Resident 区域隔离。
- DRAM 映射和调用方缓冲区须在异步执行及图回放期间保持有效。回放可更新有效长度、填充标志、TopK 和搬运计划，地址、形状、步长及标量属性沿用捕获值。

**请求状态与运行路径**

| 请求状态 | 行为 |
|:---|:---|
| 首次填充 | 按调用方提供的完整初始化计划回填 Hot KV，再计算稀疏注意力。 |
| 稳态 | 搬运计划为请求内各 Query 缺失前缀按源 Token 去重后的并集，目标 Hot Slot 须互异。稳态回填可与注意力计算重叠。 |

A2、A3 的默认阈值为 512 行。内核在每次图回放时读取有效请求各自的 `copy_counts`，首填请求也参与判断。只要有一个请求超过阈值，整批就先搬运再计算。所有请求均不超过阈值时，首填仍先搬运，稳态请求在注意力计算中读取缺失行并回写。判断使用每个请求的去重并集大小，与单路 Query 的缺失数和全批合计数无关。

单独面向 A3（`--soc=ascend910_93`）构建时，预搬运使用两个缓冲区，每个最多暂存 8 行。各行仍分别按物理页表寻址，每组共用一对就绪和回写完成事件。向量核跨请求连续分工，末组只回写有效行。A2 和多目标构建保持原有的逐行搬运。

A3 的标准 H32 路径将 16 行 × 512 列的 FP32 中间累积留在每个向量核的 UB 内。对于完整的 2048 个有效 TopK、128 行逻辑页且 Resident 空页编号为 0 的请求，向量核还会分批查表生成物理行号，按原顺序读取 KV。只有完整命中片段才复用这些行号。跨越 Miss 边界的片段以及短 TopK 等其他布局仍按行查表。

A5 优化流水中，任一有效请求的 `copy_counts` 大于 1024 时，整批先完成回填再计算注意力。否则首填请求先回填，稳态请求的回填可与注意力重叠。A5 优化流水直接读取请求级搬运计划，并按逐 Query 的 `topk_miss_counts` 安排等待。当至少有 8 个空闲核，且整批稳态回填总量不超过 1024 行时，优先使用空闲核的向量单元回填。该条件与单请求的 1024 行阈值独立。

## 调用示例

以下示例使用 LIM 生成的请求级搬运计划。对接时显式传入一致的 Resident 空页标记，并确保输出 Slot 只引用实际分配的 Hot 页，Copy-SFA 会将 Hot 页 0 视为有效页。调用原地更新 HBM 缓存和 `attention_out`，返回 `None`。

```python
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()
torch.ops._C_ascend.hisparse_fused_scatter_copy_quant_sparse_flash_attention(
    query, hbm_kv_bytes, dram_kv_bytes, resident_block_null_value,
    source_block_table, resident_block_table, hot_block_table,
    actual_seq_lengths_query, actual_seq_lengths_key, is_first_fill,
    topk_src_ids, topk_dst_slots, topk_miss_counts,
    miss_src_ids.unsqueeze(1), miss_dst_slots.unsqueeze(1), miss_counts,
    scale_value, attention_out,
)
```

## 测试说明

在对应 SoC 的 vLLM Ascend 安装环境下运行以下命令。测试覆盖映射 DRAM、HBM 回填、首次填充与稳态、不同页大小、缺失数量边界、ACLGraph 回放和多流执行。A5 用例同时覆盖优化流水和通用路径。

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py
```

普通安装通过 [ACLNN 构建脚本](../../build_aclnn.sh) 打包通用内核。A5 的完整构建还会通过 [CMake 规则](pipeline/build.cmake) 使用 CANN `bisheng` 构建并安装 `libhisparse_pipeline.so`。
