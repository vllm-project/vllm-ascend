# apply_penalties (MRV2)

## 功能说明

- 算子功能：MRV2 采样路径中，`apply_penalties` 对每个采样行（token）的 logits
  原地施加 repetition / frequency / presence 三类惩罚。状态由请求级请求槽位持有：
  `prompt_bin_mask` 标记 prompt 中出现过的 token，`output_bin_counts` 记录已输出
  token 的次数；投机解码时一行还会把它所在投机组里更早的行所产出的 token 计入次数。

- 对第 `t` 个采样行、第 `v` 个词表位置：

  $$
  r = idx\_mapping[t],\quad p = local\_pos[t],\quad s = t - p
  $$

  $$
  cnt_{t,v} = output\_bin\_counts[r, v]
  + \sum_{j=0}^{p-1} \mathbb{1}[token\_ids[s + j + 1] = v]
  $$

  $$
  seen_{t,v} = \underbrace{prompt\_bin\_mask[r, \lfloor v/32 \rfloor] \;\&\;
  (1 \ll (v \bmod 32)) \neq 0}_{prompt} \;\lor\; cnt_{t,v} \neq 0
  $$

  $$
  scale_{t,v} =
  \begin{cases}
  repetition\_penalty[r], & seen_{t,v} \\
  1, & \text{otherwise}
  \end{cases}
  $$

  $$
  logits'_{t,v} = logits_{t,v} \cdot
  \begin{cases} 1 / scale_{t,v}, & logits_{t,v} > 0 \\ scale_{t,v}, & \text{otherwise} \end{cases}
  $$

  $$
  logits''_{t,v} = logits'_{t,v} - frequency\_penalty[r] \cdot cnt_{t,v}
  - presence\_penalty[r] \cdot \mathbb{1}[cnt_{t,v} \neq 0]
  $$

  `repetition_penalty == 1.0` 时跳过 scale、`frequency_penalty == 0.0` 时跳过
  counts、`presence_penalty == 0.0` 时跳过 presence 项，三者都无效的行原样返回。

- 算法流程（逐行独立，无跨行写冲突）：

  1. **扁平 tile 切分**：`num_vocab_blocks = ceil(vocab_size / VOCAB_BLOCK_SIZE)`，
     行 `t` 的第 `b` 个词表块记为 tile `t * num_vocab_blocks + b`；共
     `total_tiles = num_tokens * num_vocab_blocks` 个 tile，按
     `tiles_per_worker = ceil(total_tiles / num_workers)` 连续切给
     `grid = (max(1, get_vectorcore_num()),)` 个 program（每个 VectorCore 一个
     program，program 数不随 batch / 词表变化）。
  2. **行内元数据**：program 把 tile 区间换算成行区间后，对每行读一次
     `expanded_idx_mapping` / 三个惩罚系数；三者都无效时整行跳过（不读 logits）。
  3. **draft token 计数**：在每个词表块内对 `prev_pos in [0, p)` 顺序累加
     `block == token_ids[start + prev_pos + 1]`，再 `cnt != 0` 得到输出掩码。
  4. **repetition 惩罚**：把该块对应的 packed `prompt_bin_mask` 字按
     `bits_matrix = (packed & (1 << arange(32))) != 0` 解开，按上式选 scale。
  5. **frequency / presence 惩罚**：`logits -= freq * cnt`；
     `logits -= pres * (cnt != 0)`；结果写回同一位置的 logits。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:--------|:----------------|:------|:---------|:---------|
| logits | 输入/输出 | 二维 `[num_tokens, vocab_size]`，logits 行原地更新；`logits.stride(1)` 必须为 1 | BFLOAT16 / FLOAT16 / FLOAT32 | ND |
| logits_stride | 属性 | `logits.stride(0)` | INT | - |
| expanded_idx_mapping | 输入 | 一维 `[num_tokens]`，采样行 -> 请求槽位 | INT32 | ND |
| token_ids | 输入 | 一维 `[>= num_tokens]`，每行对应的输入 token id（投机组内按行排布） | INT32 | ND |
| expanded_local_pos | 输入 | 一维 `[num_tokens]`，行在本投机组内的局部位置 `p`；`p=0` 表示该组首行 | INT32 | ND |
| repetition_penalty | 输入 | 一维 `[num_states]`，请求槽位 -> 重复惩罚系数 | FLOAT32 | ND |
| frequency_penalty | 输入 | 一维 `[num_states]` | FLOAT32 | ND |
| presence_penalty | 输入 | 一维 `[num_states]` | FLOAT32 | ND |
| prompt_bin_mask | 输入 | 二维 `[num_states, ceil(vocab_size / 32)]`，packed prompt 出现位图（bit `b` of word `w` = token `w*32+b`） | INT32 | ND |
| prompt_bin_mask_stride | 属性 | `prompt_bin_mask.stride(0)` | INT | - |
| output_bin_counts | 输入 | 二维 `[num_states, vocab_size]`，已输出 token 次数 | INT32 | ND |
| output_bin_counts_stride | 属性 | `output_bin_counts.stride(0)` | INT | - |
| vocab_size | 属性 | 词表大小，限制最后一个词表块的有效范围 | INT | - |
| total_tiles | 属性 | `num_tokens * NUM_VOCAB_BLOCKS` | INT | - |
| tiles_per_worker | 属性 | `ceil(total_tiles / num_workers)` | INT | - |
| NUM_VOCAB_BLOCKS | 属性（constexpr） | 每行的词表块数 | INT | - |
| BLOCK_SIZE | 属性（constexpr） | 词表块宽（当前 `VOCAB_BLOCK_SIZE = 4096`） | INT | - |

## 约束说明

- `logits` 为二维、`stride(1) == 1`，vocab 维连续；当前业务 dtype 为 BFLOAT16 /
  FLOAT16，kernel 内升到 FLOAT32 做算术后写回。
- `expanded_idx_mapping[i]` 必须落在 `[0, num_states)`；三条惩罚系数向量、
  `prompt_bin_mask`、`output_bin_counts` 的第 0 维均以 `num_states` 为界。
- `prompt_bin_mask` 第二维至少为 `ceil(vocab_size / 32)`；最后一个 word 中
  `vocab_size` 以上的 bit 不参与计算。
- `expanded_local_pos[i] = p` 时，`token_ids[i - p + 1 .. i]` 必为同组更早行的 token，
  且 `i >= p`。
- 最后一个词表块不足 `BLOCK_SIZE` 时以 `block < vocab_size` 做保护，`output_bin_counts`
  越界读用 `other=0`。
- `grid` 大小为 `max(1, get_vectorcore_num())`，与 `num_tokens` / `vocab_size` 无关；
  `num_tokens == 0` 时不 launch。
- `NUM_VOCAB_BLOCKS` 与 `BLOCK_SIZE` 是 `tl.constexpr`（每个模型/形状一个编译变体）；
  `vocab_size`、`total_tiles`、`tiles_per_worker` 是运行时参数，不随 batch 重编译。
- 当前实现使用 UB 内固定 `BLOCK_SIZE = 4096`：A2 上 8192 会编译期 UB 溢出，1024 / 2048
  更慢（见 PR #18613 的 profiling）。
- 图模式（ACL Graph capture）下同其他 MRV2 sampling kernel，由 worker 侧统一
  capture；本 kernel 内无 host 同步。

## Origin and Differences

- **Origin**：移植自 vLLM 上游
  `vllm/v1/worker/gpu/sample/penalties.py` 的 `_penalties_kernel` / `apply_penalties`
  （同文件另含 `bincount`，见 [bincount.md](bincount.md)）。
- **Differences**：
  - 上游为 2-D grid `(num_tokens, ceil(vocab_size / BLOCK_SIZE))`，`BLOCK_SIZE = 8192`
    由 `triton.heuristics` 给出。Ascend 侧改为 1-D grid，一个 program 负责
    `tiles_per_worker` 个连续 tile（按 `(token, vocab_block)` 扁平编号），由 PR #18613
    引入：A2 上原实现每个 program 只做一个 tile，83% 的 vector-core 时间是 scalar
    pipe；改为每个 core 一个 program 后 `[8, 154880]` 的 kernel 从 92.10 µs 降到
    46.58 µs（1.98×）。
  - `BLOCK_SIZE` 由上游 8192 改为 `VOCAB_BLOCK_SIZE = 4096`（A2 UB 约束）。
  - "NPU 不支持链式 or"，`use_penalty` 拆成三次 `or` 赋值。
  - `output_bin_mask` 上游为 `output_bin_counts > 0`，Ascend 为 `!= 0`（counts 恒
    >= 0，等价）。
  - 提供 `apply_penalties_torch` / `decode_prompt_bin_mask` 两个纯 torch 参考实现，
    仅用于 CPU 单测与设备测的 bit 级对比，不在推理路径上。

## 优化分析（#14157）

task #14157 列出的三个方向与当前代码的关系：

1. **`for prev_pos in tl.range(pos)` 顺序累加 draft token 计数**
   - 该循环每行最多 `pos` 次（投机解码 `pos <= num_speculative_tokens`，通常 <= 3），
     且只在 `use_penalty` 的行上跑；每次只是从 `token_ids` 读一个 int32 并和整个
     `BLOCK_SIZE` 向量比较。用 `tl.load` + `block == prev_token` 替代的方案（先收集
     到 UB 再一次性比较）在 `pos` 小的时候向量开销更大；把 `pos` 个 token 一次性读入
     UB 再 `(block[:, None] == prev[None, :]).sum(1)` 需要 `BLOCK_SIZE * pos` 的
     UB（4096 * 3 * 2B = 24KB 尚可，但 `pos` 是运行期值不能做 constexpr 形状）。
   - **结论**：在 `pos <= 3` 的真实投机配置下，保留顺序循环是合理取舍；要改需要
     NPU 实测 `pos=1/3/7` 的 scalar/vector 占比再定。可回退方案：把循环体里的
     `token_ids` 读提前到 `vocab_block_idx` 循环外（每行读一次 `pos` 个 token 到局部
     变量），省去每个词表块重复的标量 load —— 纯标量减少，无 UB 变化，风险低。
2. **`BLOCK_SIZE = 4096` 固定**
   - 4096 是 A2 UB 下 1024/2048/4096/8192 扫描后的最优（PR #18613）。A5 (950) UB
     更大，8192 可编译但 `get_ub_size_bytes()` 目前检测不到，故未做自适应；自适应
     需要 `BLOCK_SIZE` 从 constexpr 变运行时（会多编译变体）或按设备类型选 constexpr
     （A2/A5 各一）。属于 follow-up，不在本 PR。
3. **减少无效 launch**
   - 上游 `PenaltiesState.apply` 已在 `use_penalty` 全 false 时跳过 launch；Ascend
     侧 kernel 对每行 `use_penalty` 为 false 时提前 skip 整行且不读 logits（已实现）。
     `num_tokens == 0` 已在 launcher 提前返回（单测 `test_empty_batch_does_not_launch`
     固化）。

本 PR 的改动范围：仅新增 CPU 参考实现 + 单测 + 本文档，不改 kernel 行为，不改变
关闭优化或非目标路径行为。

## 精度与验证

- CPU 单测（`tests/ut/worker/v2/test_penalties.py`，45 passed）：
  - launcher：grid 为 vectorcore 数、空 batch 不 launch、tile 切分与覆盖唯一性、
    constexpr 仅 `NUM_VOCAB_BLOCKS` / `BLOCK_SIZE`、batch 相关参数为运行时；
  - 参考实现：无惩罚 no-op、混合 batch 跳过中性请求、rep/freq/pres 各组合与手算
    公式一致（含 logits 正负号分叉）、draft token 计数按组内前行累加、同槽位两行
    共享 base counts 且不污染状态、packed bitmask 解包（1/7/31/32/33/65/151936
    词表尾块）、超出 vocab_size 的 bit 被忽略。
- 设备精度（需 NPU，CI）：
  `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_penality.py`
  （Triton kernel vs `pytorch_apply_penalties`，BF16 atol/rtol 1e-2，FP16 1e-3）。

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_penality.py
```

## Example

```python
import torch

from vllm_ascend.worker.v2.sample.penalties import apply_penalties

device = torch.device("npu:0")
num_tokens, num_states, vocab_size = 4, 8, 151936

logits = torch.randn(num_tokens, vocab_size, dtype=torch.bfloat16, device=device)
idx_mapping = torch.randint(0, num_states, (num_tokens,), dtype=torch.int32, device=device)
token_ids = torch.randint(0, vocab_size, (num_tokens,), dtype=torch.int32, device=device)
local_pos = torch.zeros(num_tokens, dtype=torch.int32, device=device)
repetition_penalty = torch.full((num_states,), 1.1, dtype=torch.float32, device=device)
frequency_penalty = torch.full((num_states,), 0.1, dtype=torch.float32, device=device)
presence_penalty = torch.full((num_states,), 0.1, dtype=torch.float32, device=device)
prompt_bin_mask = torch.zeros(num_states, (vocab_size + 31) // 32, dtype=torch.int32, device=device)
output_bin_counts = torch.zeros(num_states, vocab_size, dtype=torch.int32, device=device)

apply_penalties(
    logits,
    idx_mapping,
    token_ids,
    local_pos,
    repetition_penalty,
    frequency_penalty,
    presence_penalty,
    prompt_bin_mask,
    output_bin_counts,
)
```
