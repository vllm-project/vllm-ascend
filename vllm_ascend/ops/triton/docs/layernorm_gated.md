# Gated LayerNorm / RMSNorm

## Description

- **Location**: `vllm_ascend/ops/triton/layernorm_gated.py`, public wrapper `layer_norm_fwd_npu`.
- **Function**: Normalize each row and group, apply per-channel weight and optional bias, and optionally gate before or after normalization. Computation and statistics use fp32; output retains the activation dtype.
- **Formula** (per group of width `N_group`):
    - LayerNorm: `mean = sum(x) / N_group`, `rstd = rsqrt(sum((x - mean)^2) / N_group + eps)`, `y = (x - mean) * rstd * weight + bias`.
    - RMSNorm: `rstd = rsqrt(sum(x^2) / N_group + eps)`, `y = x * rstd * weight + bias`; bias is omitted when absent.
    - With gate tensor `z`, use `gate(z) = z * sigmoid(z)` for `swish`/`silu`, or `sigmoid(z)` for `sigmoid`. Apply `x *= gate(z)` before normalization when `norm_before_gate=False`, or `y *= gate(z)` after the affine transform when true.
- **Algorithm flow**:
  1. Select a row tile and execution path, and allocate output and statistics.
  2. BASE processes one row tile per program. HOIST loads weight and optional bias once per program and reuses them in a grid-stride row loop.
  3. Normalize, apply affine transformation and optional gating, then store masked outputs and group-major statistics. LayerNorm masks padded columns before reduction and divides by the actual group width.
- **Callers**: `AscendRMSNormGated` in `vllm_ascend/ops/layernorm.py` uses `LayerNormFn` to flatten leading dimensions, call this wrapper and restore the output shape. GDN output normalization flattens `[T,H_local,D_v]` to `[T*H_local,D_v]`; model heads are rows, not normalization groups. FLA's separately registered `FusedRMSNormGated` is a different path.
- **Supported modes**: Ascend NPU forward inference, LayerNorm or RMSNorm, optional gate/bias and both gate orders. Recorded adaptive-route device validation uses Ascend910B3, including a limited Qwen3.5-4B model capture/replay check; additional-device coverage remains pending.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Activations `[M,N]` | fp16 / bf16 / fp32 | 2D ND |
| `weight` | Input | Per-channel scale `[N]` | fp16 / bf16 / fp32 | 1D ND |
| `bias` | Optional input | Per-channel bias `[N]`, or `None` | fp16 / bf16 / fp32 | 1D ND |
| `eps` | Attribute | Stability constant added before reciprocal square root | float | scalar |
| `z` | Optional input | Gate activations `[M,N]` or packed `[T,H,N]` with `T*H=M`, or `None` | fp16 / bf16 / fp32 | 2D / 3D ND |
| `out` | Optional input/output | Caller-provided output, otherwise allocated by the wrapper | same as `x` | 2D ND |
| `group_size` | Optional attribute | Per-group width `N_group`; `None` defaults to `N` | int | scalar |
| `norm_before_gate` | Attribute | Gate after normalization when true, before when false; default true | bool | scalar |
| `is_rms_norm` | Attribute | RMSNorm when true, LayerNorm when false; default false | bool | scalar |
| `activation` | Optional attribute | `swish` (default), `silu` (alias), or `sigmoid`; unsupported names raise `ValueError`, also when `z=None` | str | scalar |
| return value | Output | `(out, mean, rstd)`; `mean=None` for RMSNorm | output dtype / fp32 statistics | `[M,N]`, `[G*M]` |

## Constraints

- Input `x` is `[M,N]` with positive `M` and `N_group`; `N` must be divisible by `group_size`. `group_size=None` normalizes the full row. Define `G=N/N_group`; `weight` and optional `bias` have shape `[N]`, and optional `out` matches `x`. Gate `z` matches `x` or is `[T,H,N]` with `T*H=M`; packed 3D gates preserve separate token/head strides through upstream BASE/BM64. All tensors require unit last-dimension stride.
- Optimized paths share fp16/bf16/fp32 activation qualification: `x`, optional `z` and `out` have the same dtype. Weight and bias each independently use that dtype or fp32. Device compatibility and non-overlapping output storage are caller preconditions; supplied `out` is overwritten and reused, while inputs and parameters remain unchanged.
- Adaptive BASE supports one or more groups; HOIST requires one group. Adaptive gate inputs are 2D; packed 3D gates retain upstream BASE/BM64. Both require a known positive vector-core count `P`, UB capacity of at least 192 KiB, and signed 32-bit offsets including padded lanes and actual row strides. Other inputs retain BASE/BM64 and its upstream resource limitations. BASE also retains the `65536 / element_size` feature-width guard.
- In the NPU branch, the wrapper calls the existing `init_device_properties_triton()` before the no-argument P/UB getters. The first standalone call queries device properties; initialized workers and repeated calls reuse the existing cache. UB uses the shared getter's existing detection/default behavior, including its 192 KiB compatibility default. This operator does not track UB provenance or add hardware-family validation. Invalid property/core queries retain the initializer's errors; there is no silent fallback from initialization failure. No explicit synchronization, tensor copies or global configuration changes are added by the wrapper.
- Statistics are fp32 in group-major layout `group*M+row`; RMSNorm returns `mean=None`. Use finite floating inputs and positive finite `eps`. This module has no backward implementation.

## Adaptive row tiles

Let `BN` be `N_group` rounded up to a power of two. BASE and HOIST independently choose the largest power-of-two BM fitting a fixed 192 KiB estimated UB budget, capped at BM16 and BM32 respectively. There is no separate width or mathematical-mode whitelist. Each candidate checks its own padded offsets; if even BM1 does not fit, that candidate is unavailable. If BASE is unavailable, the wrapper retains BASE/BM64.

The working-set estimate uses `F=4*BM*BN` for an fp32 matrix, `V=4*BN` for a parameter vector, and `C=element_size*BM*BN` for fp16/bf16 conversion (`C=0` for fp32 activations). With `z`, `b` and `p` denoting gate, bias and normalize-before-gate flags:

```text
BASE  = (3+z)*F + (1+z*(1-p))*C + (1+b)*V + R
HOIST = (5+2*z+b)*F + (1+int(z or b))*C + R
R = 8 KiB
```

Coefficients represent live intermediates and buffer reuse, calibrated against compile/device evidence. HOIST includes parameter broadcasts in its matrix coefficient; fp32 parameter storage does not change activation conversion costs. The 8 KiB reserve covers statistics, alignment and scratch. These are empirical estimates, not compiler allocation measurements or guaranteed upper bounds; larger reported UB capacities do not enlarge the budget.

For example, BF16 RMSNorm with post-gating and no bias yields BASE/BM16 and HOIST/BM8 at BN512. At BN8192, gated BF16 RMSNorm has no fitting HOIST candidate, while lighter no-gate/no-bias modes can use HOIST/BM1.

For one group, select HOIST when available and `ceil(M/HOIST_BM)/P >= 0.25`, otherwise BASE. Grouped inputs always use BASE, with per-group resource sizing and signed 32-bit checks covering group offsets and group-major statistics. HOIST launches `min(P, ceil(M/HOIST_BM))` programs and uses that grid size as its loop stride. The BM caps and shared quarter-wave cutoff are empirical performance choices; below one wave this ratio is a wave fraction, not iterations per active program. The scalar selector, constants and estimate are colocated with the kernels in `layernorm_gated.py`.

## Origin and Differences

- **Origin**: Adapted from Flash Linear Attention's gated LayerNorm and the Triton LayerNorm tutorial; see the source header.
- **Differences**:
    - Reuses the BASE kernel with adaptive row tiles and adds persistent HOIST execution for parameter reuse.
    - Uses the existing cached device initializer and getters, preserving the public signature, activation aliases and statistics layout.
    - Both LayerNorm kernels explicitly clear padded columns before the mean reduction, including after pre-gating.

## Test Cases

The single-card test uses a CPU fp32 reference that preserves independent weight/bias precision. Coverage includes fp16/bf16/fp32, LayerNorm/RMSNorm, both gate orders and activation IDs, optional bias/gate, grouping, column tails, real GDN shapes such as M20449/N128, adaptive-route boundaries, row strides, caller-output reuse and unchanged padding.

Each applicable `out`, `mean` and `rstd` must be finite. At least 99% of elements must satisfy `abs(actual-reference) <= atol + rtol*abs(reference)`, and the maximum absolute error must meet the following bound:

| Compared tensor dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| fp16 | 2^-9 | 2^-9 | 0.1 |
| bf16 | 2^-6 | 2^-6 | 1 |
| fp32 | 2^-10 | 2^-16 | 0.01 |

Statistics always use fp32 tolerances. NPU and CPU unit tests share `tests/accuracy_utils.py`. Host tests check dispatch, wrapper launch arguments, gate semantics and accuracy-assertion boundaries; they do not emulate Triton execution.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m unittest discover -s tests/ut/ops -p 'test_layernorm_gated.py' -v
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py
```

Previously tested B3 public-wrapper checks pass the numerical criteria and expected launches, including model-selected BASE/HOIST through BN8192. Full-width N8192 and column-tail N4097 cases include no-gate/no-bias HOIST/BM1 in all three activation dtypes. Compile-only checks are separate from device numerics; performance measurements retain their tested-source attribution. The selector colocation and first-call initialization change also passed a finite B3 smoke: four cases with two seeds (8/8 items), covering BASE16, HOIST32, N192 LayerNorm and grouped caller-out. Each item queried device properties once on its first public call and added no query on its repeat; repeated outputs matched exactly, all compared elements met the tolerance and grouped output padding was preserved. The two kernel bodies and selector rules are unchanged.

The finite model regression uses Qwen3.5-4B BF16/TP1 on B3 with v0.30.0, against the unmodified image implementation. Greedy outputs match token-for-token on the first 16 GSM8K test samples (zero-shot, thinking disabled, temperature 0, seed 0): all requests stop without truncation. This fixed-subset equivalence is the proposed model-regression criterion; benchmark scoring has not been performed. Limited eager and FULL_DECODE_ONLY model timing comparisons do not establish a stable end-to-end speedup.

The graph diagnostic records the target kernel during capture and successful wrapper-level replay calls for batch sizes 1 and 16. Replay reuses the captured kernel configuration rather than rerunning the Python selector. Per-key equivalence to eager routing is not established. In-tree NPU CI/Nightly and broader device/workload coverage remain separate from these offline checks. See [PR #17602](https://github.com/vllm-project/vllm-ascend/pull/17602) for the submitted results and their scope.

## JIT specialization and recompilation

| Argument/configuration | Specialization behavior |
| --- | --- |
| Tensor pointers and optional `bias`/`z` | Dtype, alignment class and `None` versus Tensor can specialize; contents and full addresses are not keys. |
| Row strides, row count and group width (`M`/`N` in BASE, `num_rows`/`group_size` in HOIST), `eps`, HOIST `num_m_blocks` | Marked `do_not_specialize`; `num_m_blocks` belongs only to HOIST. Runtime type differences still matter. |
| `BLOCK_M`, `BLOCK_N` | Compile-time tile sizes derived from shape and resource estimates. |
| `NORM_BEFORE_GATE`, `IS_RMS_NORM`, `ACTIVATION` | Compile-time mathematical modes; `swish`/`silu` share ID0, `sigmoid` uses ID1. |

Changing only the launch grid does not create a specialization, but shape-dependent tile selection, compiler/target/source changes and cache state can require compilation. No autotuning or warmup registration is added.

The finite eager Qwen3.5-4B workload observed BASE/BM16/BN128 and HOIST/BM32/BN128 specializations. With a cold Triton cache, startup compiled HOIST once and the first request compiled BASE once; subsequent repeats and tested input-length/batch changes added no backend compilations. A new process using the same disk cache loaded both artifacts without backend compilation. These observations do not imply that all variants compile at startup or that arbitrary workloads cannot recompile; the [Triton contribution guide](../../../../docs/source/developer_guide/contribution/triton_operators.md) describes the reporting requirements.
