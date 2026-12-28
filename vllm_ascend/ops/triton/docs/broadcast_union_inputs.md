# broadcast_union_inputs

## Description

- **Function**: Replicate the three single-head `UnionSparseGen` sparse-attention outputs `(union_idx, union_count, exact)` across `kv_heads` into contiguous `[kv_heads, ...]` tensors in a single Triton launch (`broadcast_union_inputs`).
- **Formula**: For each tensor $T_k \in \{0, 1, 2\}$ of flattened length $N_k$ (`shape[0] == 1`) and each KV head $h \in [0, \text{KV\_HEADS})$:

  ```text
  out_k[h, i] = src_k[0, i]    for 0 <= i < N_k
  ```

- **Algorithm flow** (three branch-free contiguous per-core 32 KB tile loops in one AIV launch):
  1. Partition `union_idx`, `union_count`, and `exact` into 8,192-element (`32 KB`) 1D `INT32` tiles (`tiles0`, `tiles1`, `tiles2`).
  2. Launch `min(tiles0 + tiles1 + tiles2, num_vector_cores)` persistent AIV programs.
  3. Partition the global tile pool `[0, tiles0 + tiles1 + tiles2)` evenly across AIV programs (`[(pid * total) // nprog, ((pid + 1) * total) // nprog)`) and map each core's contiguous sub-range to the three tensors without inner pointer-switching branches so `bishengir` keeps MTE2-to-MTE3 hardware double-buffering active, reading each source slice once and storing it to `KV_HEADS` contiguous head planes (`h * N_k + offs`).
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (`INT32` contiguous NPU tensors). Non-NPU, non-`INT32`, or non-contiguous inputs fall back to `t.expand(kv_heads, *t.shape[1:]).contiguous()`.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `union_inputs` | Input | 3-tuple `(union_idx, union_count, exact)` emitted by `union_sparse_gen` with leading singleton head dim `[1, ...]` | `tuple[Tensor, Tensor, Tensor]` (`INT32`) | Contiguous ND |
| `kv_heads` | Attribute | Local KV head count; returns `union_inputs` unchanged when `kv_heads <= 1` | `int` | Scalar |
| `(out_idx, out_cnt, out_exact)` | Output | Contiguous replicated sparse metadata tensors `[kv_heads, ...]` consumed by `generic_block_sparse_attention` | `tuple[Tensor, Tensor, Tensor]` (`INT32`) | Contiguous ND |

## Constraints

- `aclnnGenericBlockSparseAttention` requires contiguous `[kv_heads, ...]` sparse tensors when `kv_heads > 1` (passing `dim0 == 1` or stride-0 `expand` views is rejected by CANN).
- Runtime element and tile counts (`n0`, `n1`, `n2`, `tiles0`, `tiles1`, `tiles2`) are marked `do_not_specialize`, so one compiled binary per `KV_HEADS` serves arbitrary prefill sequence lengths without recompilation.
- Upstream override registration: N/A (Ascend Qwen4Exp Union GBSA helper).

## Origin and Differences

- **Origin**: Replaces three separate `[t.expand(kv_heads, *t.shape[1:]).contiguous() for t in union_inputs]` (`3 x aclnnInplaceCopy_BroadcastTo`) launches in `vllm_ascend/models/qwen4_exp/gbsa_union.py`.
- **Differences**: Fuses three dynamic `BroadcastTo` launches into one static hardware-double-buffered AIV launch with a single HBM read per source element.

## Test Cases

As a pure data-movement operator (`INT32` replication), the precision tolerance is bit-exact (`torch.equal`, `rtol=0, atol=0`) against `[t.expand(kv_heads, *t.shape[1:]).contiguous() for t in union_inputs]` across single-tile and multi-tile (> 8,192 elements with unaligned tails) inputs.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_sigmoid_mul.py -k broadcast_union_inputs
```
