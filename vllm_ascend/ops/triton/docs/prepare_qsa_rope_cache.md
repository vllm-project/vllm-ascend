# QSA RoPE cache gather (`prepare_qsa_rope_cache_npu`)

## Description

- **Function**: Gather packed QSA rotary cache rows for a one-dimensional token
  position vector or a three-axis MRoPE position tensor into contiguous
  `width = 2 * HALF_WIDTH` rows, optionally writing the cosine and sine halves
  into separate contiguous split-output buffers in the same Triton launch.
- **Formula**: For each output row, with token index `t` and optional axis
  `a in [0, 3)`:
  `position = positions[a, t]` (or `positions[t]` when `positions` is 1-D) and
  `safe_position = min(max(position, 0), cache_rows - 1)`.
  For every column `j in [0, 2 * HALF_WIDTH)`:
  `output[a, t, j] = cos_sin[safe_position, j]`.
  When the split-output pair is provided, for every
  `j in [0, HALF_WIDTH)`:
  `cos_output[a, t, j] = cos_sin[safe_position, j]` and
  `sin_output[a, t, j] = cos_sin[safe_position, HALF_WIDTH + j]`.
  No arithmetic or dtype conversion is performed; all outputs are exact copies
  of the selected cache row or its two halves.
- **Algorithm flow** (one program per output row, independently):
  1. Validate the tensor contract. Unsupported layouts return `False` without a
     launch so the caller keeps its eager gather fallback; empty positions pass
     validation and return `True` without launching.
  2. Compute the row index `row = program_id(0)`, the token index
     `token = row % num_tokens`, and, for three-axis positions, the axis
     `axis = row // num_tokens`.
  3. Load the position with the runtime axis/token strides, clamp it to
     `[0, cache_rows - 1]`, and address the cache row with the runtime row
     stride.
  4. Load the first and second `HALF_WIDTH` slices masked by
     `offset < HALF_WIDTH`, store them into the packed row, and, when
     `WRITE_SPLIT_OUTPUT` is enabled, store the same values into the split
     cosine and sine rows.
- **Split-output contract**: `output` is always written as a packed
  `[..., width]` row laid out as `[cos | sin]`. `cos_output` and `sin_output`
  are an optional pair: either both are `None` (packed-only mode) or both are
  provided. When provided, `cos_output` receives the first `HALF_WIDTH`
  columns and `sin_output` receives the last `HALF_WIDTH` columns of every
  packed row, in the same launch and at the same row order as `output`.
  Supplying only one of the two buffers, or a split buffer with a mismatched
  shape, non-contiguous layout, dtype or device, makes the wrapper return
  `False` without launching. The split outputs never replace `output`; the
  packed buffer is always written. Callers that need separate cosine and sine
  tensors for `triton_mrope` pass the pair so the rotary kernel consumes
  contiguous halves without `chunk` or `contiguous` copies.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT (A5) NPUs with
  Triton available.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `positions` | Input | Token positions for the gather; one row per token or three rows for MRoPE axes | NPU int32 or int64 | 1-D `[T]` or 2-D `[3, T]`; arbitrary non-negative token stride and, for 2-D, axis stride |
| `cos_sin` | Input | Rotary cache rows, each storing `cos` followed by `sin` | Floating-point; same dtype as every output | `[cache_rows, 2 * HALF_WIDTH]`, `cache_rows > 0`, even positive width, inner stride 1, positive row stride |
| `output` | Output | Packed rotary rows written in place | Same as `cos_sin` | Contiguous `[*positions.shape, 2 * HALF_WIDTH]` on the same NPU device |
| `cos_output` | Output | Optional split cosine buffer written in place | Same as `cos_sin` | Contiguous `[*positions.shape, HALF_WIDTH]` on the same NPU device; required together with `sin_output` |
| `sin_output` | Output | Optional split sine buffer written in place | Same as `cos_sin` | Contiguous `[*positions.shape, HALF_WIDTH]` on the same NPU device; required together with `cos_output` |
| `HALF_WIDTH`, `HAS_MROPE`, `WRITE_SPLIT_OUTPUT`, `BLOCK` | Attribute | Derived compile-time kernel constants: `cos_sin.shape[1] // 2`, `positions.ndim == 2`, `cos_output is not None`, and `next_power_of_2(HALF_WIDTH)` | Python int / bool | N/A |

## Constraints

- All tensors must be on the same NPU device and Triton must be available;
  otherwise the wrapper returns `False` without launching. CPU tensors keep the
  eager fallback.
- `positions` must have rank 1, or rank 2 with shape `(3, T)`. Position values
  outside `[0, cache_rows - 1]` are clamped: negative positions select row `0`
  and positions greater than or equal to `cache_rows` select row
  `cache_rows - 1`.
- `cos_sin` must have rank 2, a positive even last dimension, inner stride 1,
  and the same dtype and device as the outputs. Its row stride may be larger
  than the width, for example a view into a padded cache allocation.
- `output` and the optional split pair must have the exact shapes and
  contiguous layout stated in the parameter table. The wrapper does not
  support partial split output; pass both `cos_output` and `sin_output` or
  neither.
- Empty positions (`positions.numel() == 0`) still validate the full tensor
  contract and return `True` without launching when valid.
- `output` and the split buffers are intentional in-place outputs. They must
  not alias each other, `positions`, or `cos_sin`; inputs are never modified.
  Only rows and columns selected by the launch are written.
- `positions`, `cos_sin`, `output`, `cos_output`, and `sin_output` keep their
  captured addresses during NPU graph replay. The kernel reads the current
  positions and cache contents on every replay and writes the captured output
  buffers in place. Position and cache strides, `cache_rows`, and `num_tokens`
  are marked `do_not_specialize`; `HALF_WIDTH`, `HAS_MROPE`,
  `WRITE_SPLIT_OUTPUT`, and `BLOCK` are compile-time constants, and pointer
  dtypes can introduce additional variants.

## Origin and Differences

- **Origin**: Replaces the eager gather in
  `Qwen4ExpPreparedInputAdapter.prepare_positions`
  (`vllm_ascend/models/qwen4_exp/input_adapter.py`):
  `safe = positions.clamp(0, rows - 1); gathered = cache[safe]; packed.copy_(gathered)`
  followed by two copies of `gathered[..., :half]` and `gathered[..., half:]`
  into the split buffers.
- **Differences**: The fused Ascend Triton launcher gathers the packed rows and
  both split halves in one device launch and reads arbitrary positive
  positions/cache strides directly. It removes the eager clamp, index, and
  copy launches as well as the separate contiguous copies of the cosine and
  sine halves consumed by MRoPE. Unsupported layouts fall back to the original
  eager gather via a `False` return. Upstream vLLM is not modified.

## Test Cases

CPU contract tests cover the launch grid, strides, split-output and fallback
validation:

```bash
pytest -q tests/ut/ops/triton/qwen4_exp/test_prepare_qsa_rope_cache.py
```

NPU regression tests run the compiled kernel directly and inside an NPU graph
with fixed output buffers. They replay changed, strided three-axis positions
and compare the packed, cosine and sine buffers bit-for-bit against the
original eager gather:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_prepare_qsa_rope_cache.py
```

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_rope_cache import (
    prepare_qsa_rope_cache_npu,
)

used = prepare_qsa_rope_cache_npu(
    positions,
    cos_sin_cache,
    packed_rows,
    cos_rows,
    sin_rows,
)
if not used:
    # Eager fallback for unsupported layouts or CPU tensors.
    ...
```
