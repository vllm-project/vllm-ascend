# layernorm_gated

## Description

- **Location**:
  - `vllm_ascend/ops/triton/layernorm_gated.py` — `_layer_norm_fwd_1pass_kernel_npu`, wrapper `layer_norm_fwd_npu`
  - `vllm_ascend/ops/layernorm.py` — `LayerNormFn` and `AscendRMSNormGated`
- **Function**: Single-pass fused LayerNorm / RMSNorm with optional gating (`SiLU`/`Swish` or `Sigmoid`), applied either before or after normalization (`norm_before_gate`), across one or more feature groups (`ngroups = N // group_size`).
- **Normalization axes**: Normalizes strictly along the last dimension of `x` (`group_size` elements per group; `ngroups = N // group_size`, where `group_size = N` gives standard per-row LayerNorm / RMSNorm).
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products; works in both eager and ACLGraph / NPUGraph capture-replay modes, including standalone cold-process calls.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | 2-D tensor `(M, N)` with `x.stride(-1) == 1` | fp16 / bf16 / fp32 | ND |
| `weight` | Input | 1-D affine scale `(N,)`, `weight.stride(-1) == 1` | fp16 / bf16 / fp32 | ND |
| `bias` | Input (optional) | 1-D affine bias `(N,)`, `bias.stride(-1) == 1` | fp16 / bf16 / fp32 | ND |
| `eps` | Attribute | Variance stabilizer added inside `sqrt(var + eps)` | fp32 | scalar |
| `z` | Input (optional) | Gate tensor with `z.stride(-1) == 1`; see 3-D stride contract below | fp16 / bf16 / fp32 | ND |
| `out` | Output (optional) | Pre-allocated 2-D output `(M, N)` with `out.stride(-1) == 1` | same as `x` | ND |
| `group_size` | Attribute (optional) | Elements per norm group; must divide `N` (defaults to `N`, `ngroups = 1`) | int | scalar |
| `norm_before_gate` | Attribute | If `True`, computes `norm(x) * act(z)`; else `norm(x * act(z))` | bool | scalar |
| `is_rms_norm` | Attribute | If `True`, runs RMSNorm and returns `mean = None` | bool | scalar |
| `activation` | Attribute | `"swish"` / `"silu"` (`0`) or `"sigmoid"` (`1`) | str | scalar |

## 3-D `z` Stride Contract & Fallbacks

- **`layer_norm_fwd_npu` direct inputs** (`z.stride(-1) == 1` always required):
  - **2-D `(M, N)`**: arbitrary `z.stride(0)` indexed as `rows * stride_z_row + cols + group * G` (`Z_HEADS = 0`).
  - **3-D `(T, H, N)`** (`T * H == M`, `z.stride(0) >= 0`, `z.stride(1) >= 0`): consumed **zero-copy** (`Z_HEADS = H`) by decomposing flattened row index `rows` into `rows // Z_HEADS` and `rows % Z_HEADS`, then indexing `(rows // Z_HEADS) * stride_z_token + (rows % Z_HEADS) * stride_z_row + cols + group * G` (with `int64` `stride_z_token`). Supports both packed-projection splits (`stride_z_row == N`, `stride_z_token > H * N`) and non-dense head strides such as transposed `[H, T, N].transpose(0, 1)` or padded-head `[T, H, 2*N][:, :, :N]`. Works with both single-group (`group_size=None`) and grouped (`group_size < N`) normalization because `cols + group * G` stays inside the unit-strided last axis.
- **`LayerNormFn.forward` / `AscendRMSNormGated` fallback behavior**:
  - Forwards `z` directly as a 3-D view — for both `out=None` and caller-owned `out` paths — whenever `z.ndim == 3`, `not z.is_contiguous()`, `z.shape[1] > 0`, `z.stride(-1) == 1`, `z.stride(0) >= 0`, and `z.stride(1) >= 0`.
  - All other layouts — contiguous 3-D tensors (zero-copy `reshape`), 1-D/2-D/4-D+ tensors, `z.shape[1] == 0`, negative strides, or non-unit last-dimension strides (`z.stride(-1) != 1`) — fall back to `z.reshape(-1, z.shape[-1])` followed by `.contiguous()` if `z.stride(-1) != 1`.

## Tiling & Launch Policy

- **UB element budget**: `max_ub_rows = max(1, min(64, 8192 // BLOCK_N))` (`8192 * 4 B = 32 KiB` per fp32 tile). On 192 KiB VectorCore UB (Atlas A2/A3), doubling the budget to `16384` fails compilation with UB overflow for `BLOCK_N >= 256`, whereas fixed `BLOCK_M = 64` failed compilation for `D >= 512`.
- **Row tile size `BLOCK_M`**:
  - `ngroups == 1` and `BLOCK_N <= 256`: `min(8, max_ub_rows)` when `M < num_cores * 4` (small-batch decode); `min(32, max_ub_rows)` when `z is not None` (keeps extra gate tile double-buffered); `max_ub_rows` when `z is None`.
  - `ngroups > 1` and `M <= 32`: `min(32, max_ub_rows)`.
  - Otherwise: `max_ub_rows`.
- **Grid selection**:
  - Persistent vector-core grid `(num_cores, 1)` with `row_iter = cdiv(num_m_blocks, num_cores)` is used only when `ngroups == 1` and `num_m_blocks >= 2 * num_cores` (at least two full waves across cores, amortizing weight/bias loads without wave tail imbalance).
  - Otherwise, a single-chunk tiled grid `(num_m_blocks, ngroups)` with `row_iter = 1` is launched (preserving full group-level parallelism and avoiding tail imbalance on grouped and medium-sized norms).

## Constraints

- `M == 0` returns pre-shaped `(out, mean, rstd)` without launching the kernel.
- `group_size` must satisfy `group_size <= 65536 // x.element_size()` and divide `N`.
- Standalone cold-process calls are supported: `layer_norm_fwd_npu` lazily calls `init_device_properties_triton()` before querying `get_vectorcore_num()`.

## Test Cases

> [!NOTE]
> Single-operator accuracy tests live in `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py`.

Covers LayerNorm / RMSNorm parity with and without `z`/`bias`/`group_size`, packed-split 3-D strided `z` (both with `out` and `out=None`), FP32 `rstd` accuracy checks, NPUGraph capture/replay, non-dense head strides (`[H, T, D].transpose(0, 1)` and padded-head slices), `AscendRMSNormGated` end-to-end storage/stride passthrough & fallback checks, and cold-process standalone invocation.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py
```
