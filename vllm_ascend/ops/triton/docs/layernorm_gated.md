# layernorm_gated

Source: `vllm_ascend/ops/triton/layernorm_gated.py` (kernel `_layer_norm_fwd_1pass_kernel_npu`, wrapper `layer_norm_fwd_npu`, caller wrapper `LayerNormFn` / `AscendRMSNormGated` in `vllm_ascend/ops/layernorm.py`).

## Description

- **Function**: Single-pass forward LayerNorm or RMSNorm with optional grouping (`group_size`) and optional elementwise gating `z` (`swish`/`silu` or `sigmoid`, applied either before or after normalization). Used by `AscendRMSNormGated` in GDN output projection (`vllm_ascend/attention/gdn.py`) to avoid copying strided `z` slices extracted from packed projections.
- **Normalization axis & formula** (accumulated in fp32 along the last axis `N` in groups of size `G = group_size or N`, `ngroups = N // G`):
  - If `z is not None` and `not norm_before_gate`: `x = x * act(z)` prior to statistics.
  - LayerNorm (`is_rms_norm=False`): `mean = sum(x) / G`, `var = sum((x - mean)^2) / G`, `rstd = 1 / sqrt(var + eps)`, `x_hat = (x - mean) * rstd`.
  - RMSNorm (`is_rms_norm=True`): `var = sum(x^2) / G`, `rstd = 1 / sqrt(var + eps)`, `x_hat = x * rstd`.
  - Affine: `y = x_hat * weight (+ bias)`.
  - If `z is not None` and `norm_before_gate`: `y = y * act(z)`.
  - Activation: `act(z) = z * sigmoid(z)` for `activation in ("swish", "silu")`, `sigmoid(z)` for `"sigmoid"`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (eager and ACLGraph/NPUGraph capture/replay).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | 2-D tensor `(M, N)` with `x.stride(-1) == 1` | fp16 / bf16 / fp32 | ND |
| `weight` | Input | 1-D scale tensor `(N,)` with `weight.stride(-1) == 1` | fp16 / bf16 / fp32 | ND |
| `bias` | Input (optional) | 1-D shift tensor `(N,)` with `bias.stride(-1) == 1`, or `None` | fp16 / bf16 / fp32 | ND |
| `eps` | Input (attribute) | Numerical stability epsilon (`do_not_specialize`) | fp32 | scalar |
| `z` | Input (optional) | Optional gate tensor matching `x`'s logical elements; see **3-D `z` Stride Contract** below | fp16 / bf16 / fp32 | ND |
| `out` | Output (optional) | Pre-allocated 2-D output `(M, N)` with `out.stride(-1) == 1` | same as `x` | ND |
| `group_size` | Attribute (optional) | Elements per norm group; must divide `N` (defaults to `N`, `ngroups = 1`) | int | scalar |
| `norm_before_gate` | Attribute | If `True`, computes `norm(x) * act(z)`; else `norm(x * act(z))` | bool | scalar |
| `is_rms_norm` | Attribute | If `True`, runs RMSNorm and returns `mean = None` | bool | scalar |
| `activation` | Attribute | `"swish"` / `"silu"` (`0`) or `"sigmoid"` (`1`) | str | scalar |

## 3-D `z` Stride Contract & Fallbacks

- **`layer_norm_fwd_npu` direct inputs** (`z.stride(-1) == 1` always required):
  - **2-D `(M, N)`**: arbitrary `z.stride(0)` indexed as `rows * stride_z_row + cols + group * G`.
  - **3-D `(T, H, N)`** (`T * H == M`, `z.stride(0) >= 0`, `z.stride(1) >= 0`): consumed **zero-copy** (`STRIDED_3D_Z=True`) by decomposing flattened row index `rows` into `tok = rows // H` and `head = rows % H`, then indexing `tok * stride_z_row + head * stride_z_head + cols + group * G`. Supports both packed-projection splits (`stride_z_head == N`, `stride_z_row > H * N`) and non-dense head strides such as transposed `[H, T, N].transpose(0, 1)` or padded-head `[T, H, 2*N][:, :, :N]`. Works with both single-group (`group_size=None`) and grouped (`group_size < N`) normalization because `cols + group * G` stays inside the unit-strided last axis.
- **`LayerNormFn.forward` / `AscendRMSNormGated` fallback behavior**:
  - Forwards `z` directly as a 3-D view when `z.ndim == 3`, `not z.is_contiguous()`, `z.shape[1] > 0`, `z.stride(-1) == 1`, `z.stride(0) >= 0`, and `z.stride(1) >= 0`.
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

Covers LayerNorm / RMSNorm parity with and without `z`/`bias`/`group_size`, packed-split 3-D strided `z`, NPUGraph capture/replay, non-dense head strides (`[H, T, D].transpose(0, 1)` and padded-head slices), `AscendRMSNormGated` end-to-end storage/stride passthrough & fallback checks, and cold-process standalone invocation.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py
```
