# apply_grammar_bitmask

## 功能说明

- 算子功能：`apply_grammar_bitmask` 用于 structured output / grammar decoding 场景，
  根据压缩的 grammar bitmask 对 logits 进行原地屏蔽。bitmask 中 bit 为 `1` 表示对应
  token 允许生成，保持 logit 不变；bit 为 `0` 表示对应 token 被 grammar 禁止，将
  对应 logit 填充为 `-inf`。

- `bitmask` 使用 INT32 压缩存储，每个 INT32 表示连续 32 个 token 的允许/禁止状态。

- `logits_indices` 用于建立 grammar bitmask 行与实际 logits 行之间的映射：
  `req, pos = divmod(logits_indices[i], MASK_STRIDE)`，目标行是 `cu_num_logits[req] + pos`。
  当目标行超出该请求的有效范围时跳过。

- 计算公式：

  对第 `r` 行 bitmask、第 `v` 个 token：

  $$
  word = \left\lfloor \frac{v}{32} \right\rfloor,\qquad
  bit = v \bmod 32
  $$

  $$
  allowed_{r,v}
  =
  \mathbb{1}
  \left[
  bitmask_{r,word} \;\&\; (1 \ll bit) \neq 0
  \right]
  $$

  设 $j$ 为第 $r$ 行 bitmask 对应的有效 logits 行。

  $$
  logits_{j,v}
  =
  \begin{cases}
  logits_{j,v}, & allowed_{r,v}=1 \\
  -\infty, & allowed_{r,v}=0
  \end{cases}
  $$

- 算法流程：

  1. Ascend 启动端根据选定的 `BLOCK_SIZE` 重新计算每行的块数
     `ceil(vocab_size / BLOCK_SIZE)`。每个任务处理一行 bitmask 的一个词表块。

  2. **VectorCore 均分任务**：Ascend NPU 上根据可用 VectorCore 数量确定实际 launch
     grid，并将所有 logical task 尽可能平均分配到各 Triton program，每个 program
     的任务数最多相差 1。

  3. **Bitmask 解包**：每次加载对应 vocab block 的 packed INT32 bitmask，通过按位与
     判断每个 token 对应 bit 是否为 0。

  4. **应用掩码**：对有效位置，按 bit 选择原始 logit 或 `-inf` 并写回。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:--------|:----------------|:------|:---------|:---------|
| logits | 输入/输出 | 二维 `[num_logits, vocab_size]` logits 张量。根据 grammar bitmask 原地将禁止 token 对应位置写为 `-inf`。 | BFLOAT16、FLOAT16、FLOAT32 | ND |
| logits_indices | 输入 | 一维 `[num_masks]` 映射表。每个元素编码请求编号和位置。 | INT32 | ND |
| cu_num_logits | 输入 | 每个请求的 logits 行起始偏移，末项是总行数。 | INT32 | ND |
| MASK_STRIDE | 属性 | 每个请求对应的掩码位置数。 | INT | - |
| bitmask | 输入 | 二维 `[num_masks, ceil(vocab_size / 32)]` packed grammar bitmask，每个 INT32 保存连续 32 个 token 的允许/禁止状态。 | INT32 | ND |
| vocab_size | 属性 | 实际词表大小，用于限制最后一个 vocab block 的有效范围。 | INT | - |
| BLOCK_SIZE | 属性 | 词表分块宽度。默认值 `8192` 允许自动加宽，其他值保持不变。 | INT | - |

## 约束说明

- `logits` 必须为二维张量，最后一维为词表。

- `logits` 最后一维 vocab 维度必须连续，即 `stride(1) == 1`。

- `logits_indices` 必须为一维 INT32 tensor，长度等于 `bitmask.shape[0]`。

- `MASK_STRIDE` 必须为正，`logits_indices[i] // MASK_STRIDE` 必须为合法的请求下标。

- `bitmask` 必须为二维 INT32 tensor，其第二维至少满足：

  $$
  bitmask.shape[1]
  \ge
  \left\lceil
  \frac{vocab\_size}{32}
  \right\rceil
  $$

- 每个 INT32 bitmask word 对应连续 32 个 token：
  bit `0` 对应第一个 token，bit `31` 对应第 32 个 token。

- bitmask bit 为 `1` 时保持对应 logit 不变；bit 为 `0` 时将对应 logit 写为 `-inf`。

- 支持 `logits_indices` 非 identity 映射，即 bitmask 行号与 logits 行号不要求相同。

- 最后一个 vocab block 不足 `BLOCK_SIZE` 时，通过 `block_offset < vocab_size` 做越界保护。

- 默认分块按 UB 容量估算可选宽度，向下对齐到 32 字节的压缩掩码。仅当最忙的 program
  迭代次数减少时才加宽。

- Ascend NPU 上实际 launch grid 根据 VectorCore 数量确定：

  ```python
  num_programs = min(get_vectorcore_num(), total_tasks)
  ```

  logical task 会按 `num_programs` 均分，每个 program 的任务数最多相差 1。

- 当前实现使用 `multibuffer=False`。

- `vocab_size` 和 `total_tasks` 是运行时参数。每行块数、`BLOCK_SIZE` 和 `MASK_STRIDE`
  为编译期常量，网格大小通过 `tl.num_programs(0)` 读取。

- 当前重点业务 shape：

  ```text
  logits.shape         = [64, 151936]
  logits.dtype         = BFLOAT16
  logits_indices.shape = [64]          # packed (req_idx, position) mapping
  logits_indices.dtype = INT32
  cu_num_logits.shape  = [num_reqs + 1]
  cu_num_logits.dtype  = INT32
  bitmask.shape        = [64, 4748]
  bitmask.dtype        = INT32
  BLOCK_SIZE           = 8192  # requested default
  ```

## JIT 预热

当 `kernel_config.enable_jit_warmup` 开启时，使用 Triton 的 MRV2 结构化输出 worker 在图捕获前
按请求数 `1..max_num_seqs` 和 `MASK_STRIDE` 计算可达的块宽，每个宽度只预热一次。
预热使用模型配置的 `head_dtype` 和词表长度，与运行时共用分块逻辑。
关闭预热、改变数据类型或显式传入非默认块宽时，首次调用可能触发编译。

## 调用示例

```python
import torch

from vllm_ascend.ops.triton.apply_grammar_bitmask import apply_grammar_bitmask_npu

device = torch.device("npu:0")

rows = 64
num_reqs = 16
logits_per_req = 4
vocab_size = 151936
block_size = 8192
mask_stride = logits_per_req
bitmask_words = (vocab_size + 31) // 32

logits = torch.randn(
    rows,
    vocab_size,
    dtype=torch.bfloat16,
    device=device,
)

# Cumulative logit rows per request.
cu_num_logits = torch.arange(
    0,
    (num_reqs + 1) * logits_per_req,
    logits_per_req,
    dtype=torch.int32,
    device=device,
)

# Each entry packs (req_idx, position) as req_idx * mask_stride + position.
req_idx = torch.arange(rows) // logits_per_req
position = torch.arange(rows) % logits_per_req
logits_indices = (req_idx * mask_stride + position).to(torch.int32).to(device)

# bit=1 means allowed. -1 means all 32 bits are 1.
bitmask = torch.full(
    (rows, bitmask_words),
    -1,
    dtype=torch.int32,
    device=device,
)

apply_grammar_bitmask_npu(
    logits,
    logits.stride(0),
    logits_indices,
    cu_num_logits,
    bitmask,
    bitmask.stride(0),
    vocab_size,
    MASK_STRIDE=mask_stride,
    BLOCK_SIZE=block_size,
)
```

## test ut

```bash
pytest -sv --noconftest \
  tests/e2e/pull_request/ops/singlecard_ops/triton/test_apply_grammar_bitmask_triton.py
```

## Grouped vocabulary tiles on Ascend A2

For BF16 or FP32 logits and at least 512 grammar mask rows, the launcher can group four adjacent
vocabulary tiles per task. It selects this schedule when the vocabulary has at least four
tiles and the mask has at least four rows per three available logit rows. The kernel
resolves the request and verification position once per group and skips the group when
that position is inactive. Mixed allowed and blocked tokens use contiguous load,
select and store.
