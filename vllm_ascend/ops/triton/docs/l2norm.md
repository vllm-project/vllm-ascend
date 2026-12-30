# l2norm_fwd_kernel2_loop

Source: `vllm_ascend/ops/triton/fla/l2norm.py` (host wrapper: `l2norm_fwd`).

## Description

- **Function**: Row-wise L2 normalization of the last dimension of a tensor. It is the forward-only NPU Triton kernel behind `l2norm_fwd`, used by the FLA (flash-linear-attention) chunked gated delta rule path to normalize Q/K before the attention computation (`use_qk_l2norm_in_kernel=True` in `vllm_ascend/ops/triton/fla/chunk.py`).
- **Formula**: For every row `x` of the flattened 2-D input (row length `N`, accumulation in fp32):

    ```text
    y[i, :] = x[i, :] * rsqrt(sum(x[i, :] ^ 2) + eps)
    ```

    Unlike `torch.nn.functional.normalize(x, dim=-1, p=2)` (which divides by `max(||x||_2, eps)`), `eps` is added inside the square root prior to `rsqrt`.
- **Algorithm flow** (processed row by row, independently):
  1. Host side (`l2norm_fwd`): return an empty tensor immediately if `x.numel() == 0`. If `not x.is_contiguous()`, materialize a contiguous copy (`x = x.contiguous()`) so dense row-major pointer arithmetic (`rindex + N * row_idx`) cannot read or write across strided row gaps. Flatten to 2-D `[T, D]` via `x.view(-1, D)` (`T = prod(shape[:-1])`, `D = shape[-1]`), allocate a contiguous output (`output_dtype` if given, otherwise `x.dtype`), and verify the padded width `BD = next_power_of_2(D)` satisfies `BD <= 65536 // max(element_size, 4)` (`16384` elements = 64 KiB in fp32 for fp32/fp16/bf16).
  2. Host side: derive a UB-safe power-of-two row tile cap `max_ub_rows` from a 32 KiB single FP32 tile budget (`max_ub_rows = pow2_floor(max(1, 32768 // (BD * 4)))`). On Atlas A2/A3 (192 KiB VectorCore UB), this leaves headroom for concurrent live FP32 tiles (`xs`, `square`, output), input/output cast staging, masks, reduction vectors, and double-buffering, avoiding UB-overflow compilation failures on wide feature dimensions (`D >= 512`).
  3. Host side: choose between two launch modes using `num_core = get_vectorcore_num()` and `small_mblock = min(32, max_ub_rows)`:
     - **Single-wave tiled** (`T <= num_core * small_mblock`, e.g. `T <= 1536` for `D=128` or `T <= 768` for `D=512` on 48-core 910B2C): launch `grid = (cdiv(T, MBLOCK),)` with `MBLOCK = small_mblock` and `NUM_CHUNKS = 1` to avoid dispatching idle vector cores and persistent loop overhead.
     - **Persistent grid** (`T > num_core * small_mblock`): launch `grid = (num_core,)` with `MBLOCK = min(64, max_ub_rows)` and `NUM_CHUNKS = cdiv(cdiv(T, num_core), MBLOCK)`.
  4. Kernel side: loop over `NUM_CHUNKS` chunks. Compute `row_idx = base_row + chunk * MBLOCK + arange(0, MBLOCK)`, column indices `rindex = arange(0, BD)`, and combined mask `(row_idx < M) & (rindex < N)`. Load `[MBLOCK, BD]` (`other=0.0`), cast to fp32, compute `square_sum = sum(xs * xs, axis=1)` and `rsqrt(square_sum + eps)`, cast `xs * rsqrt` explicitly to `Y.dtype.element_ty`, and store back to `Y` with the same mask.
  5. Host side: view the output back to the original input shape.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `X` | Input | Contiguous flattened 2-D input tensor `[M, N]` (`l2norm_fwd` calls `.contiguous()` when needed) | fp32 / fp16 / bf16 | ND |
| `Y` | Output | Contiguous normalized output `[M, N]`, same shape as `X`; dtype is `output_dtype` if provided, otherwise `X.dtype` | fp32 / fp16 / bf16 | ND |
| `eps` | Input (attribute) | Epsilon added to the sum of squares before `rsqrt`, default `1e-6`; not specialized (`do_not_specialize`) | fp32 | scalar |
| `M` | Input (attribute) | Total number of rows `T = prod(shape[:-1])`; not specialized (`do_not_specialize`) | int32 | scalar |
| `N` | Input (attribute) | Feature dimension `D = shape[-1]`, compile-time `constexpr` | int32 | scalar |
| `BD` | Input (attribute) | Power-of-two padded column block `next_power_of_2(D)`, required to satisfy `BD <= 65536 // max(element_size, 4)` (`16384` for fp32/fp16/bf16), compile-time `constexpr` | int32 | scalar |
| `MBLOCK` | Input (attribute) | Number of rows per chunk, compile-time `constexpr`, capped by `max_ub_rows` (`min(32, max_ub_rows)` for single-wave, `min(64, max_ub_rows)` for persistent) | int32 | scalar |
| `NUM_CHUNKS` | Input (attribute) | Number of chunks processed by one program (`1` for single-wave tiled; `cdiv(cdiv(T, num_vectorcore), MBLOCK)` for persistent); not specialized (`do_not_specialize`) | int32 | scalar |

## Constraints

- **Non-contiguous inputs**: `l2norm_fwd` accepts arbitrary non-contiguous views safely by calling `x.contiguous()` before flattening. Existing `vllm-ascend` callers (`vllm_ascend/ops/triton/fla/chunk.py` via `@input_guard` and explicit `.contiguous()` in `chunk_gated_delta_rule_checkpoint`) already pass contiguous tensors, so `is_contiguous()` incurs zero extra device copy on those model paths. For direct callers passing non-contiguous views: higher-rank views that cannot flatten to 2-D without copying (e.g. 4-D transposed or packed QKV `[1, T, H, D]` views) already triggered an implicit copy inside the previous `x.reshape(-1, D)`, while 2-D-flattenable strided slices (e.g. `full[:, :128]`) previously suffered silent corruption and now pay one `.contiguous()` copy to produce exact results. Keeping the dense kernel stride avoids penalizing the contiguous fast path.
- **Empty inputs**: tensors with `x.numel() == 0` return an empty tensor matching `x.shape`, `output_dtype or x.dtype`, and `x.device` without launching the kernel.
- **Feature dimension bound**: Because the kernel upcasts loaded rows to fp32 (4 bytes/element) and pads columns to `BD = next_power_of_2(D)`, `BD` must satisfy `BD <= 65536 // max(X.element_size(), 4)` (`D <= 16384` for fp32, fp16, and bf16). Inputs with `D >= 16385` (including bf16/fp16 `D = 16385..32768`, which pad to `BD = 32768` = 128 KiB in fp32 and would overflow 192 KiB UB during compilation) raise `RuntimeError: l2norm_fwd: This layer doesn't support feature dim > 16384 (64KB in fp32; padded BD=...), got ...` before kernel compilation.
- `eps > 0` is expected (default `1e-6`); it guards `rsqrt` against all-zero rows and shifts normalization on tiny-norm rows according to `x * rsqrt(sum(x^2) + eps)`.
- `M` is dynamic: combined row and column masks handle arbitrary `T` and non-power-of-two `D`.
- The reduction is always performed in fp32 regardless of the input dtype; the result is explicitly cast to `Y.dtype.element_ty` on store.
- Forward only (inference); no backward pass is provided. Graph mode (ACLGraph / NPUGraph): supported — the grid depends only on `num_vectorcore` and tensor shape, with no host synchronization.
- Standalone cold-process calls are supported: `l2norm_fwd` lazily calls `init_device_properties_triton()` before querying `get_vectorcore_num()`.

## Origin and Differences

- **Origin**: Adapted from `vllm/model_executor/layers/fla/ops/l2norm.py` of vLLM (itself copied from the flash-linear-attention project, MIT license; see the file header).
- **Differences**:
    - NPU adaptation for performance and UB safety: uses a 32 KiB single-FP32-tile budget (`max_ub_rows`) to prevent UB overflows on wide `D >= 512`, a single-wave tiled grid for small row counts (`T <= num_core * min(32, max_ub_rows)`), and a persistent grid of `get_vectorcore_num()` programs with `MBLOCK = min(64, max_ub_rows)` for larger row counts;
    - Correctness hardening: guards non-contiguous inputs with `.contiguous()`, early-returns on empty tensors, masks padded columns `rindex < N` using `BD = next_power_of_2(D)`, and casts outputs explicitly to `Y.dtype.element_ty`;
    - Forward-only kernel (backward pass and `residual`/`bias` variants dropped), with `eps`, `M`, and `NUM_CHUNKS` marked `do_not_specialize` to avoid recompilation across token counts, preserving the upstream `l2norm_fwd(x, eps, output_dtype)` signature.

## Test Cases

> [!NOTE]
> Single-operator accuracy test cases are placed under `tests/e2e/nightly/single_node/ops/singlecard_ops/triton`.

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_l2norm.py` compares `l2norm_fwd` against the exact FP32 operator formula `x * rsqrt(sum(x^2) + eps)` (`_l2norm_ref`) across:

- `test_l2norm`: fp32, fp16, and bf16 `(B, T, H, D)` shapes covering non-power-of-two `D` (`60`, `96`, `100`), small-batch single-wave rows (`(1, 16, 16, 128)`), single-wave / persistent crossover boundaries (`(1, 96, 16, 128)` and `(1, 100, 16, 128)`), large persistent batches (`(1, 2048, 16, 128)`), and wide feature dimensions (`D = 512`, `D = 2048`).
- `test_l2norm_non_contiguous_and_edge_cases`: non-contiguous 2-D slice (`full[:, :128]`), 4-D transposed view, empty tensor with `output_dtype=torch.float32`, and NPUGraph capture/replay.
- `test_l2norm_small_norm_epsilon`: fp32/bf16/fp16 rows containing a tiny-norm entry (`1e-4`, yielding `~0.0995` under default `eps=1e-6` vs `1.0` from `F.normalize`), an all-zero row, a normal-scale row, and a non-default `eps=1e-4` check.
- `test_l2norm_max_feature_dim_boundary`: fp32/bf16/fp16 boundary validation confirming `D = 16383` and `D = 16384` (`BD = 16384`) succeed and `D = 16385` (`BD = 32768`) raises `RuntimeError` before Triton compilation.
- `test_l2norm_cold_process_standalone`: fresh-subprocess standalone call verifying `l2norm_fwd` initializes Triton device properties lazily without prior `init_device_properties_triton()`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_l2norm.py
```
