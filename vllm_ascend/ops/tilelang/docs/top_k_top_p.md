# Top-k / top-p filter

## Description

- **Function**: Applies the sampling top-k and top-p mask to every row of the
  logits matrix in place of the sorted reference implementation. Filtered tokens
  become `-inf` so the following softmax assigns them zero probability. Devices
  that expose the `TILELANG_TOP_K_TOP_P` capability and have TileLang installed
  run this operator by default; every unsupported input keeps the existing
  aclnn / PyTorch path.
- **Formula**: With `m = max_j x_j` and `w_i = exp(x_i - m)`:
    - top-k keeps `A_k = {i : x_i >= theta_k}`, where `theta_k` is the largest
      threshold with `|A_k| >= k`; boundary ties are all kept.
    - top-p keeps `A_p = {i in A_k : w_i > lambda}` plus `q` tokens with
      `w_i == lambda` taken from the highest token IDs, where `lambda` is the
      boundary resolved by the search, `target = p * sum_{i in A_k} w_i`, and
      `q = ceil((target - M(hi)) / lambda)` with `M(hi) = sum_{w_i >= hi} w_i`.
    - `out_i = x_i` when `i` is kept, otherwise `-inf`.
- **Algorithm flow**: `T.Kernel(num_rows)` maps one row to one AIV program; the
  kernel is pure Vector (`T.SimdVF`), so no Cube work, no `T.dual_copy`, and no
  global workspace is involved.
  1. `T.Pipelined` row scan: reduce the row max and count non-negative entries.
  2. top-k search (only when `has_top_k`): interpret FP32 bit patterns as
     unsigned integers and probe three quartiles per round, resolving two bits
     per round for at most 16 rounds; negative logits use the monotone key
     `+inf_bits - |bits|`.
  3. Weight pass (only when `has_top_p`): write `w_i = exp(x_i - m)` into the
     output buffer as a workspace, zeroed outside `A_k`, and accumulate
     `sum w`.
  4. top-p search: same three-probe partition search on `[0, 1 + 1e-3]` with
     `M(lo) >= target > M(hi)`, terminated early when
     `0 <= M(lo) - target < lo` (the whole `GE(lo)` partition is then kept).
  5. Mask pass: compute the tie quota, count boundary ties per chunk, and pack
     one keep bit per token into `mask_ub`. Chunks are visited from the highest
     token IDs down; a cut chunk builds an inclusive prefix scan over its tie
     flags and keeps the `remaining` ties with the largest ranks, then the quota
     is decremented.
  6. Apply pass: reload the logits and write `-inf` for masked tokens.
- **Supported products**: 950PR&950DT Products

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input | Row-wise logits, one program per row | FP32 | 2D `[num_rows, vocab_size]`, stride(1) == 1 |
| `top_k` | Input | Per-row top-k; the argument may be `None`, which selects the `has_top_k=False` specialization. Values `<= 0` or `>= vocab_size` disable the filter for that row | INT32 | 1D `[num_rows]` |
| `top_p` | Input | Per-row top-p; `None` selects `has_top_p=False`. Values `>= 1` disable the filter for that row | FP32 | 1D `[num_rows]` |
| `output` | Output | Masked logits | FP32 | 2D `[num_rows, vocab_size]` |

## Constraints

- `vocab_size >= 64` and `vocab_size % 64 == 0`; `logits` must be contiguous on
  the token axis (`stride(1) == 1`), while the row stride is free.
- `logits` must be FP32. The v2 sampler copies logits into a contiguous FP32
  buffer before applying top-k/top-p, so any other dtype would never be warmed;
  it returns `None` instead. `top_k` must be INT32 and `top_p` FP32. Any other
  dtype, a non-2D tensor, a row-count mismatch, or a missing owner makes
  `try_apply_top_k_top_p` return `None` so the caller falls back.
- NaN logits are rejected by a `T.device_assert`; `-inf` logits are valid and
  receive zero weight.
- On-chip budget: the chunk length is
  `BD = min(8192, max(64, next_power_of_2(vocab_size)))`, the mask costs
  `vocab_size / 4` bytes of UB (`vocab_size / 64 * 4` UINT32 words), and the
  pipeline depth is capped at two stages. Vocabulary sizes that do not fit one
  stage in UB are rejected before warmup, so the caller falls back instead of
  compiling. Tie counts are packed into UINT16, so a chunk must not exceed
  65535 elements.
- ACL Graph: run-time compiled specializations must exist before capture.
  `configure_top_k_top_p` registers the k-only, p-only and both variants in the
  shared JIT warmup registry, and a cold capture raises instead of compiling.
- Compile key: `(vocab_size, has_top_k, has_top_p)`. Only these three axes
  trigger recompilation; batch size, row stride and the per-row `k` / `p`
  values are dynamic.
- `torch.compile`: the wrapper allocates the FP32 output itself, so the operator
  works under FakeTensor tracing; the kernel body is opaque to Dynamo.

## Origin and Differences

- **Origin**: Derived from the reference semantics of
  `vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p_pytorch` (sorted
  threshold plus tie handling) and from DeepInfer's sort-free partition search
  for top-p.
- **Differences**:
    - Sorting is replaced by an integer bisection over FP32 bit patterns, which
      keeps the cost at a handful of bandwidth-bound passes on NPU.
    - top-p boundary ties are resolved deterministically from the highest token
      IDs, whereas the reference leaves the order of equal values to
      `torch.sort`, which is not stable.
    - `top_p >= 1` and `top_k <= 0` are treated as disabled, matching the
      upstream skip logic.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_top_k_top_p.py
```

The module is guarded by
`pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), ...)` and
compares against the aclnn operator this kernel replaces,
`torch_npu.npu_top_k_top_p`, for FP32, 64/320 vocabularies, k-only,
p-only and combined masks, extreme magnitudes, `-inf` rows and boundary ties.
Top-k retain sets must match exactly; top-p retain sets may differ by fewer
than four tokens or under 0.5% of the retained set, because the two sides sum
probabilities in a different order. Retained logits are still compared with
`rtol=0, atol=0`. The module also asserts warmup reuse (no recompilation at
run time) and rejects cold ACL Graph capture.

## Example

```python
from vllm_ascend.ops.tilelang.top_k_top_p_sampler import try_apply_top_k_top_p

masked = try_apply_top_k_top_p(logits, top_k, top_p)  # top_k / top_p may be None
if masked is None:
    masked = apply_top_k_top_p_pytorch(logits, top_k, top_p)
```

The wrapper selects this path whenever the device exposes
`TILELANG_TOP_K_TOP_P` and TileLang is installed; a `None` return means the input
does not fit the specialization, so the aclnn path (or the PyTorch reference)
runs instead.
