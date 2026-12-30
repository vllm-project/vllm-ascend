# Gated LayerNorm / RMSNorm

## Description

- **Location**: `vllm_ascend/ops/triton/layernorm_gated.py`, public wrapper `layer_norm_fwd_npu`.
- **Function**: Normalize each row and group, apply per-channel weight and optional bias, and optionally gate before or after normalization. Computation and statistics use fp32; output defaults to the activation dtype.
- **Notation**: For input `[M,N]`, `M` is the row count, `N` the total channel count, `N_group` the normalization width per group, and `G=N/N_group`. `BM` is rows per tile, `BN` is `N_group` rounded up to a power of two, and `P` is the vector-core count.
- **Formula** (per group of width `N_group`):
    - LayerNorm: `mean = sum(x) / N_group`, `rstd = rsqrt(sum((x - mean)^2) / N_group + eps)`, `y = (x - mean) * rstd * weight + bias`.
    - RMSNorm: `rstd = rsqrt(sum(x^2) / N_group + eps)`, `y = x * rstd * weight + bias`; bias is omitted when absent.
    - With gate tensor `z`, use `gate(z) = z * sigmoid(z)` for `swish`/`silu`, or `sigmoid(z)` for `sigmoid`. Apply `x *= gate(z)` before normalization when `norm_before_gate=False`, or `y *= gate(z)` after the affine transform when true.
- **Algorithm flow**:
  1. Select a row tile and schedule, reuse or allocate the output, and allocate statistics.
  2. BASE processes one row tile per program. HOIST loads weight and optional bias once per program and reuses them in a grid-stride row loop.
  3. Normalize, apply affine transformation and optional gating, then store masked outputs and group-major statistics. LayerNorm masks padded columns before reduction and divides by the actual group width.
- **Callers**: On GDN's direct-output path, `AscendRMSNormGated.forward_oot` uses `LayerNormFn` to flatten activations to `[T*H_local,D_v]`, preserve the 3D gate view and restore the output shape.
- **Supported modes**: Forward inference on Atlas A2, Atlas A3 and 950PR/950DT (A5), LayerNorm or RMSNorm, optional gate/bias and both gate orders. All devices share the resource and workload rules below.

## Parameters

Pass `bias=None` to omit the bias. Arguments after `eps` have defaults.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Activations `[M,N]` | fp16 / bf16 / fp32 | 2D ND |
| `weight` | Input | Per-channel scale `[N]` | fp16 / bf16 / fp32 | 1D ND |
| `bias` | Input | Per-channel bias `[N]`, or `None` | fp16 / bf16 / fp32 | 1D ND |
| `eps` | Attribute | Stability constant added before reciprocal square root | float | scalar |
| `z` | Optional input | Gate activations `[M,N]` or `[T,H,N]` (including packed views) with `T*H=M`, or `None` | fp16 / bf16 / fp32 | 2D / 3D ND |
| `out` | Optional input/output | Caller-provided output, otherwise allocated with the dtype of `x` | fp16 / bf16 / fp32 | 2D ND |
| `group_size` | Optional attribute | Per-group width `N_group`; `None` defaults to `N` | int | scalar |
| `norm_before_gate` | Attribute | Gate after normalization when true, before when false; default true | bool | scalar |
| `is_rms_norm` | Attribute | RMSNorm when true, LayerNorm when false; default false | bool | scalar |
| `activation` | Optional attribute | `swish` (default), `silu` (alias), or `sigmoid`; unsupported names raise `ValueError`, also when `z=None` | str | scalar |
| return value | Output | `(out, mean, rstd)`; `mean=None` for RMSNorm | output dtype / fp32 statistics | `[M,N]`, `[G*M]` |

## Constraints

- Use positive row and group sizes with `N` divisible by `N_group`. All tensors require unit last stride and may independently use fp16, bf16 or fp32. Use finite inputs, positive finite `eps` and compatible devices. Supply non-overlapping output storage. The wrapper reuses `out` and preserves inputs and parameters.
- The NPU wrapper calls the cached `init_device_properties_triton()` before reading `P` and UB capacity. The shared UB getter includes a 192 KiB compatibility default. Initialization and query errors propagate.
- Adaptive scheduling requires positive `P`, at least 192 KiB of reported UB and signed 32-bit offsets for all accesses, including padded lanes. Inputs outside these limits use the original BASE/BM64 path with its existing UB limits. BASE retains the `65536 / element_size` feature-width guard.
- Statistics use group-major indexing (`group * M + row`). Graph replay reuses the schedule selected at capture. The wrapper supports forward inference only.

## Origin and Differences

- **Origin**: Extends the vLLM Ascend gated normalization forward kernel, adapted from Flash Linear Attention and the Triton LayerNorm tutorial.
- **Differences**:
    - **Tile capacity.** A wider group increases the bytes per row. For BASE and HOIST separately, subtract fixed costs from the 192 KiB budget, divide by bytes per row and round down to a power of two, capped at 32 rows. The empirical estimates in `_ub_cost` include an 8 KiB reserve and conversion space unless all activations (`x`, optional `z` and `out`) use fp32. At BN512, bf16 RMSNorm with SiLU after normalization and no bias fits BASE16 and HOIST8.
    - **Host cost.** At module load, the worst-case estimate (conversion, bias and gating before normalization) gives the largest BN where both BM32 tiles fit. With this budget it is 128. Single-group calls within this width reuse both caps if the conservative stride bound fits. Other calls use per-mode sizing and a tighter offset check.
    - **Workload.** Grouped inputs use BASE capped at BM16. For one group, `_schedule` uses smaller tiles to expose parallelism on short inputs. With `K = ceil(P / 4)`, BASE targets BM8 through `8*K` rows, BM16 through `16*K`, then BM32, subject to UB and padded-offset limits. Both sizing paths use this rule.
    - **Parameter reuse.** When `M > P * BASE_BM`, BASE needs more than one wave of programs. If HOIST fits, it launches `min(P, ceil(M / HOIST_BM))` programs and reuses parameters across tiles. At P=40 and BASE_BM=32, one wave covers 1,280 rows. A 32-head packed gate first exceeds this at 41 tokens (1,312 rows).
    - Both kernels address 3D gates using token and head strides. When `H=BM`, the tile index identifies the token directly. Otherwise row `r` maps to token `r // H` and head `r % H`.
    - LayerNorm clears padded columns after optional pre-gating and before reducing the mean.

## Test Cases

The single-card test compares against `layer_norm_gated_ref`, a CPU fp32 reference that preserves independent weight and bias precision. Coverage includes fp16/bf16/fp32, LayerNorm/RMSNorm, both gate orders and activation IDs, optional bias/gate, grouping, column tails, packed GDN gates such as `[128,32,128]` with strides `[12288,128,1]`, representative BASE/HOIST execution, row strides, caller-output reuse and unchanged padding.

Each applicable `out`, `mean` and `rstd` must be finite. At least 99% of elements must satisfy `abs(actual-reference) <= atol + rtol*abs(reference)`, and the maximum absolute error must meet the following bound:

| Compared tensor dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| fp16 | 2^-9 | 2^-9 | 0.1 |
| bf16 | 2^-6 | 2^-6 | 1 |
| fp32 | 2^-10 | 2^-16 | 0.01 |

Statistics always use fp32 tolerances. CPU tests check dispatch boundaries, resource estimates, wrapper launch arguments and gate semantics. Run the single-card suite manually on supported hardware. Its module fixture requires an NPU even for the accuracy assertion boundary test. It checks HOIST execution at M20449/N128 on eligible A2/A3/A5 devices and runs the broader numerical matrix on A2/A3.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m unittest discover -s tests/ut/ops -p 'test_layernorm_gated.py' -v
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_layernorm_gated.py
```
