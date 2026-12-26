# Gated LayerNorm / RMSNorm

## Description

- **Location**: `vllm_ascend/ops/triton/layernorm_gated.py`, public wrapper `layer_norm_fwd_npu`.
- **Function**: Normalize each row and group, apply per-channel weight and optional bias, and optionally gate before or after normalization. Computation and statistics use fp32; output retains the activation dtype.
- **Notation**: For input `[M,N]`, `M` is the row count, `N` the total channel count, `N_group` the normalization width per group, and `G=N/N_group`. `BM` is rows per tile, `BN` is `N_group` rounded up to a power of two, and `P` is the vector-core count.
- **Formula** (per group of width `N_group`):
    - LayerNorm: `mean = sum(x) / N_group`, `rstd = rsqrt(sum((x - mean)^2) / N_group + eps)`, `y = (x - mean) * rstd * weight + bias`.
    - RMSNorm: `rstd = rsqrt(sum(x^2) / N_group + eps)`, `y = x * rstd * weight + bias`; bias is omitted when absent.
    - With gate tensor `z`, use `gate(z) = z * sigmoid(z)` for `swish`/`silu`, or `sigmoid(z)` for `sigmoid`. Apply `x *= gate(z)` before normalization when `norm_before_gate=False`, or `y *= gate(z)` after the affine transform when true.
- **Algorithm flow**:
  1. Select a row tile and execution path, and allocate output and statistics.
  2. BASE processes one row tile per program. HOIST loads weight and optional bias once per program and reuses them in a grid-stride row loop.
  3. Normalize, apply affine transformation and optional gating, then store masked outputs and group-major statistics. LayerNorm masks padded columns before reduction and divides by the actual group width.
- **Callers**: `AscendRMSNormGated` in `vllm_ascend/ops/layernorm.py` uses `LayerNormFn` to flatten leading dimensions, call this wrapper and restore the output shape. On GDN's direct-output `forward_oot` path, input rows are flattened to `[T*H_local,D_v]`. The unit-last-stride 3D gate is preserved without copying. The norm-scatter branch uses a separate kernel. FLA's separately registered `FusedRMSNormGated` is a different path.
- **Supported modes**: Ascend NPU forward inference, LayerNorm or RMSNorm, optional gate/bias and both gate orders. Adaptive paths require the resource and interface conditions below; other inputs retain upstream BASE/BM64.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Activations `[M,N]` | fp16 / bf16 / fp32 | 2D ND |
| `weight` | Input | Per-channel scale `[N]` | fp16 / bf16 / fp32 | 1D ND |
| `bias` | Optional input | Per-channel bias `[N]`, or `None` | fp16 / bf16 / fp32 | 1D ND |
| `eps` | Attribute | Stability constant added before reciprocal square root | float | scalar |
| `z` | Optional input | Gate activations `[M,N]` or `[T,H,N]` (including packed views) with `T*H=M`, or `None` | fp16 / bf16 / fp32 | 2D / 3D ND |
| `out` | Optional input/output | Caller-provided output, otherwise allocated by the wrapper | same as `x` | 2D ND |
| `group_size` | Optional attribute | Per-group width `N_group`; `None` defaults to `N` | int | scalar |
| `norm_before_gate` | Attribute | Gate after normalization when true, before when false; default true | bool | scalar |
| `is_rms_norm` | Attribute | RMSNorm when true, LayerNorm when false; default false | bool | scalar |
| `activation` | Optional attribute | `swish` (default), `silu` (alias), or `sigmoid`; unsupported names raise `ValueError`, also when `z=None` | str | scalar |
| return value | Output | `(out, mean, rstd)`; `mean=None` for RMSNorm | output dtype / fp32 statistics | `[M,N]`, `[G*M]` |

## Constraints

- Input `x` is `[M,N]` with positive `M` and `N_group`; `N` must be divisible by `group_size`. `group_size=None` normalizes the full row. Define `G=N/N_group`; `weight` and optional `bias` have shape `[N]`, and optional `out` matches `x`. Gate `z` matches `x` or is `[T,H,N]` with `T*H=M`; both kernels use separate token and head strides for 3D gates. All tensors require unit last-dimension stride.
- Optimized paths share fp16/bf16/fp32 activation qualification: `x`, optional `z` and `out` have the same dtype. Weight and bias each independently use that dtype or fp32. Device compatibility and non-overlapping output storage are caller preconditions; supplied `out` is overwritten and reused, while inputs and parameters remain unchanged.
- Adaptive BASE supports one or more groups; HOIST requires one group. For 3D gates, row `r` reads token `r // H` and head `r % H`. The offset guard bounds each row by `max(head_stride, ceil(token_stride / H))` elements per row. Both require a known positive vector-core count `P`, UB capacity of at least 192 KiB, and signed 32-bit offsets including padded lanes and actual row strides. Other inputs retain BASE/BM64 and its upstream resource limitations. BASE also retains the `65536 / element_size` feature-width guard.
- In the NPU branch, the wrapper calls the existing cached `init_device_properties_triton()` before reading P and UB. Device properties are queried only while the cache is uninitialized. The shared UB getter retains its existing detection/default behavior, including the 192 KiB compatibility default. Initialization/query errors propagate.
- Graph capture and replay are managed by the caller. Replay reuses captured execution rather than rerunning the Python selector.
- Statistics are fp32 in group-major layout `group*M+row`; RMSNorm returns `mean=None`. Use finite floating inputs and positive finite `eps`. This module has no backward implementation.

## Origin and Differences

- **Origin**: Adapted from Flash Linear Attention's gated LayerNorm and the Triton LayerNorm tutorial; see the source header.
- **Differences**:
    - Independently selects the largest power-of-two row tile fitting the fixed 192 KiB budget using an empirical working-set estimate. Single-group tiles are capped at BM32 and grouped BASE at BM16; the original fallback remains BASE/BM64. The coefficients and 8 KiB reserve are empirical, not compiler allocation measurements; larger reported capacities do not enlarge the budget. See the constants and formulas in `layernorm_gated.py`.
    - For single-group BASE, let `K = ceil(P / 4)`. Target BM8 for `M <= 8*K`, BM16 through `16*K`, then BM32, subject to the resource and offset limits. Grouped inputs use resource-limited BASE. For one group, HOIST is selected when available and `ceil(M / HOIST_BM) / P >= 5`, launching `min(P, ceil(M / HOIST_BM))` programs. The caps and shared cutoff are empirical performance choices, not per-shape optima.
    - When a packed token has exactly one row tile of heads, both kernels address the token directly using the tile index. Other head counts use per-row token and head indices.
    - Uses the existing cached device initializer and getters, preserving the public signature, activation aliases and statistics layout.
    - Both LayerNorm kernels explicitly clear padded columns before the mean reduction, including after pre-gating.

## Test Cases

The single-card test uses a CPU fp32 reference that preserves independent weight/bias precision. Coverage includes fp16/bf16/fp32, LayerNorm/RMSNorm, both gate orders and activation IDs, optional bias/gate, grouping, column tails, real GDN shapes such as M20449/N128, representative BASE/HOIST execution, row strides, caller-output reuse and unchanged padding.

Each applicable `out`, `mean` and `rstd` must be finite. At least 99% of elements must satisfy `abs(actual-reference) <= atol + rtol*abs(reference)`, and the maximum absolute error must meet the following bound:

| Compared tensor dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| fp16 | 2^-9 | 2^-9 | 0.1 |
| bf16 | 2^-6 | 2^-6 | 1 |
| fp32 | 2^-10 | 2^-16 | 0.01 |

Statistics always use fp32 tolerances. CPU tests check dispatch boundaries, resource estimates, wrapper launch arguments and gate semantics. The single-card suite tests the accuracy assertion directly and covers a representative HOIST launch on A2/A3/A5 with at least 192 KiB UB. NPU tests check representative numerical and storage behavior; they do not repeat detailed selection assertions.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m unittest discover -s tests/ut/ops -p 'test_layernorm_gated.py' -v
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py
```
