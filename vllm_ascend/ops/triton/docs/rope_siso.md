# _triton_rope_siso

Source: `vllm_ascend/ops/triton/rope.py` (host wrapper: `rope_forward_triton_siso`).

## Description

- **Function**: Single-input single-output (SISO) variant of [`_triton_rope`](./rope.md): applies rotary position embedding (RoPE) **in place** to one `[num_tokens, num_heads, head_dim]` tensor instead of a Q/K pair. It supports partial rotary (`rope_dim != head_dim`), NeoX and GPT-J (interleaved) styles, and either a pre-selected `cos`/`sin` pair or `cos_sin_cache` + `positions`. The SFA (sparse flash attention) indexer in `vllm_ascend/attention/indexer.py` rotates its Q and K projections separately with an explicit `rope_dim`.
- **Formula**: For each token row `m`, each head, and the first `rope_dim` elements of the head (the remaining `head_dim - rope_dim` elements are left untouched):

    ```text
    if IS_NEOX_STYLE:  x1 = x[..., : rope_dim // 2],  x2 = x[..., rope_dim // 2 : rope_dim]
    else:              x1 = x[..., 0 : rope_dim : 2], x2 = x[..., 1 : rope_dim : 2]

    o1 = x1 * cos(m) - x2 * sin(m)
    o2 = x2 * cos(m) + x1 * sin(m)
    ```

    with `o1` written back to the position of `x1` and `o2` to the position of `x2`; `cos(m)`, `sin(m)` are the `rope_dim / 2` rotation coefficients of position `m`, loaded in fp32.
- **Algorithm flow** (processed row by row, independently):
  1. Host side (`rope_forward_triton_siso`): use `qk` directly when it is contiguous, otherwise create a contiguous copy, then read `num_tokens, n_head, head_dim` and pad the head count (`pad_n_head = next_power_of_2(n_head)`). The grid is a persistent `n_row = min(num_tokens, get_vectorcore_num())` programs.
  2. Host side: choose the complete `cos_sin_cache` + `positions` pair first, or use the complete `cos`/`sin` pair and view each table as `[num_tokens, -1]`. If `rope_dim` is omitted or equals `-1`, use the cache's last dimension or twice the reshaped cosine row width, respectively. Validate the resulting dimension, then compute `pad_rope_dim = next_power_of_2(rope_dim)` for the launch.
  3. Kernel side: each program strides over the token rows with `for row_idx in tl.range(pid, num_tokens, num_programs)`, so a fixed grid covers any `num_tokens`.
  4. Kernel side: load the rotation coefficients of the row in fp32. With `USE_COS_SIN=True`, `pos_idx = positions[row_idx]` indexes `cos_sin_cache`, whose row holds `[cos(0 : rope_dim // 2), sin(rope_dim // 2 : rope_dim)]`; otherwise `cos`/`sin` are indexed by `row_idx`. `cos_mask = arange(0, pad_rope_dim // 2) < rope_dim // 2` masks the padding lanes.
  5. Kernel side: load the two rotation halves for **all** heads of the row at once as a `[pad_n_h, pad_rope_dim // 2]` tile. The offsets differ per style: NeoX uses `head * hd + i` and `head * hd + i + rope_dim // 2`; GPT-J uses `head * hd + 2 * i` and `head * hd + 2 * i + 1`. The mask `(head < n_h) & (i < rope_dim // 2)` disables the padded heads and lanes.
  6. Kernel side: compute `x1 * cos - x2 * sin` and `x2 * cos + x1 * sin`, store both tiles back to their own offsets, and advance to the next row.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products.

## Parameters

> [!NOTE]
> The table lists kernel arguments. The wrapper supplies the launch parameters and passes `None` for unused input pointers and strides.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `qk_ptr` | Input / Output (in place) | Tensor to rotate `[num_tokens, n_h, hd]`, contiguous; rotated in place and returned | fp16 / bf16 / fp32 | ND |
| `qk_row_stride` | Input (attribute) | Row stride of `qk` (`qk.stride(0)`, i.e. `n_h * hd`) | int32 | scalar |
| `cos_ptr` | Input | Position-selected cosines, first `rope_dim // 2` entries of each row; `None` when `USE_COS_SIN=True` | fp16 / bf16 / fp32 | ND |
| `cos_row_stride` | Input (attribute) | Row stride of `cos`; `None` when `USE_COS_SIN=True` | int32 | scalar |
| `sin_ptr` | Input | Position-selected sines, first `rope_dim // 2` entries of each row; `None` when `USE_COS_SIN=True` | fp16 / bf16 / fp32 | ND |
| `sin_row_stride` | Input (attribute) | Row stride of `sin`; `None` when `USE_COS_SIN=True` | int32 | scalar |
| `cos_sin_ptr` | Input | Packed cache, one row per position with `rope_dim // 2` cosines followed immediately by the same number of sines; `None` when `USE_COS_SIN=False` | fp16 / bf16 / fp32 | ND |
| `cos_sin_row_stride` | Input (attribute) | `cos_sin_cache.stride(0)`, measured in elements; `None` when `USE_COS_SIN=False` | int32 | scalar |
| `pos_ptr` | Input | Token positions `[num_tokens]` used to index `cos_sin_cache`; `None` when `USE_COS_SIN=False` | int64 | ND |
| `num_tokens` | Input (attribute) | Number of token rows to process | int32 | scalar |
| `n_h` | Input (attribute) | Number of heads of `qk`, compile-time `constexpr` | int32 | scalar |
| `hd` | Input (attribute) | Head dimension `head_size`, compile-time `constexpr` | int32 | scalar |
| `rope_dim` | Input (attribute) | Rotary dimension, compile-time `constexpr` | int32 | scalar |
| `pad_n_h` | Input (attribute) | `next_power_of_2(n_h)`, the head-tile size, compile-time `constexpr` | int32 | scalar |
| `pad_rope_dim` | Input (attribute) | `next_power_of_2(rope_dim)`, compile-time `constexpr` | int32 | scalar |
| `BLOCK_SIZE` | Input (attribute) | Reserved tile-size attribute, set to `pad_n_head` by the wrapper; the kernel currently tiles by `pad_n_h` and does not read it | int32 | scalar |
| `IS_NEOX_STYLE` | Input (attribute) | `True` for half-split (NeoX) rotation, `False` for interleaved (GPT-J) rotation, compile-time `constexpr` | bool | scalar |
| `USE_COS_SIN` | Input (attribute) | `True` to read `cos_sin_ptr` + `pos_ptr`, `False` to read `cos_ptr`/`sin_ptr`, compile-time `constexpr` | bool | scalar |

## Constraints

- `qk` must be 3-D `[num_tokens, n_head, head_dim]`. An already-contiguous input is modified in place. For a non-contiguous input, the wrapper creates and rotates a contiguous copy instead, so the caller's original view is unchanged and the returned tensor must be used.
- The resolved `rope_dim` must be positive, even, and at most `head_dim`. Each separate coefficient row must have at least `rope_dim // 2` columns, and a packed cache row must have at least `rope_dim` columns. A dimension or row width outside these limits raises `ValueError` before rotary padding and launch. For partial rotation the kernel leaves the trailing `head_dim - rope_dim` elements of each head untouched.
- Cache mode requires one position per token. Both the first dimension and the total number of elements in `positions` must equal `num_tokens`. The wrapper accepts `[num_tokens]` and `[num_tokens, 1]` and makes strided inputs contiguous. It raises `ValueError` before launch for shapes such as `[num_tokens, 2]`.
- An incomplete cache pair falls back to separate tables if both are supplied. Each separate table must have `num_tokens` rows and support the `view(num_tokens, -1)` operation. Passing neither complete pair raises `ValueError`.
- The wrapper raises `ValueError` if the selected coefficient tables have a column stride other than 1. Rows may have trailing padding. With separate tables, pass an explicit dimension to read only the first `rope_dim // 2` coefficients of each row. In cache mode the effective dimension determines the split between cosines and sines, even with an explicit dimension and a larger row stride. For example, at `rope_dim=96` the sines start at column 48. Padding the rotary dimension to 128 gives 64 lanes per half, of which the kernel masks the last 16.
- `positions` values must be within `[0, cos_sin_cache.shape[0])`; they are loaded as `int64`.
- All heads of a row are processed in a single `[pad_n_h, pad_rope_dim // 2]` tile, so the tile and its intermediates must fit in unified buffer (UB). The SFA indexer's K projection has a single head. Larger head counts and rotary dimensions can exceed the available UB.
- Rotation is computed in fp32 and cast back to the input dtype on store. For fp32 support, use fp32 for both the input and the selected coefficient tables. The accuracy tests cover matching dtypes only.
- `num_tokens` is dynamic (the grid is capped by the vector-core count and the kernel strides over rows), so the kernel is graph-mode friendly: the launch grid does not depend on runtime tensor values, and no host synchronization occurs inside.

## Origin and Differences

- **Origin**: Developed for vllm-ascend, derived from `_triton_rope` in the same file (which implements the vLLM `rotary_embedding` custom op). The SFA indexer calls `apply_indexer_rope` in `vllm_ascend/ops/rotary_embedding.py` for Q and K. With a nonzero rotation dimension and Triton available, this helper calls the SISO wrapper. Otherwise it skips zero-width rotation or uses the NPU operator for the selected rotation style.
- **Differences**:
    - NPU adaptation for performance: rotates a single tensor in place with a persistent grid of `min(num_tokens, get_vectorcore_num())` programs and an inner row-stride loop; the whole row (all heads) is handled in one tile, which removes the head-loop overhead for the small-head-count SFA case, and the in-place update removes the split/concat copies of the `npu_rotary_mul` path;
    - Modified for a specific vllm-ascend logic or different input parameters: single input / single output instead of the Q+K pair, so callers that rotate Q and K in separate steps (SFA `q_li` / `k_li`) do not have to build a dummy tensor; keeps the same `cos_sin_cache` + `positions` and pre-selected `cos`/`sin` dual interface, the partial-rotary pass-through, and the NeoX / GPT-J switch as `_triton_rope`.

## Test Cases

`test_rope_siso.py` exercises separate tables and packed caches with omitted, `-1`, and explicit dimensions. Small-head cases cover rotary dimensions 64, 96, and 128, both rotation styles, and matching fp16, bf16, or fp32 inputs and coefficients. Two focused cases use strided positions and separate tables wider than the explicit rotation requires.

The tests compare every element with an independent PyTorch reference using `atol=rtol=1e-3` for fp16 and bf16. For fp32 they use `atol=2^-16`, `rtol=2^-10`, and a maximum absolute error of 0.01. The unrotated tail must match exactly, and the output must share the contiguous input's storage. CPU tests inspect launch arguments and check that invalid dimensions, short rows, mismatched token counts, and multiple positions per token are rejected before rotary padding and launch.

> [!NOTE]
> Single-operator accuracy test cases are placed under `tests/e2e/pull_request/ops/singlecard_ops/triton`.

The 64-head cases in `test_rope.py` compare explicit dimensions against a PyTorch reference. Some large tiles exceed the unified buffer capacity on A2 and A3. The same file also tests graph replay for interleaved rotation.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_rope_siso.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_rope_siso.py
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_rope.py -k "siso"
```
