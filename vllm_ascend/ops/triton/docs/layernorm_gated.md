# Gated LayerNorm / RMSNorm

## Description

- **Function**: Normalize each row and group, apply per-channel weight and optional bias, and optionally gate with `silu(z)` (activation `swish` or `silu`) or `sigmoid(z)` before or after normalization. Entry: `layer_norm_fwd_npu` in `vllm_ascend/ops/triton/layernorm_gated.py`.
- **Formula** (per group, computed in fp32):
    - LayerNorm: `mean = sum(x) / N_group`, `rstd = rsqrt(sum((x - mean)^2) / N_group + eps)`, `y = (x - mean) * rstd * weight + bias`.
    - RMSNorm: `rstd = rsqrt(sum(x^2) / N_group + eps)`, `y = x * rstd * weight + bias`; bias is omitted when absent.
    - With `z`, let `gate(z) = z * sigmoid(z)` for `swish`/`silu` (default `swish`), or `gate(z) = sigmoid(z)` for `sigmoid`. Apply `x *= gate(z)` before normalization when `norm_before_gate=False`, or `y *= gate(z)` after the affine transform when true.
- **Algorithm flow** (rows and groups are independent):
  1. Validate the two-dimensional input layout, select a row tile and execution path, and allocate output/statistics.
  2. BASE processes one row tile per program. HOIST uses a grid-stride loop with the grid capped at the vector-core count and loads the weight and optional bias before the loop.
  3. Normalize and apply the affine transform and optional gate in fp32, then store masked outputs and group-major statistics. LayerNorm excludes padded columns from the mean and variance reductions and divides by the actual per-group width.
- **Supported modes**: Ascend NPU inference with LayerNorm or RMSNorm, optional bias, and pre/post gate. The wider adaptive tiles are specific to the gated RMSNorm modes below. Hardware and runtime coverage are reported with the source version in the PR test results.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Activations `[M,N]` | fp16 / bf16 / fp32 | 2D ND |
| `weight` | Input | Per-channel scale `[N]` | fp16 / bf16 / fp32 | 1D ND |
| `bias` | Optional input | Per-channel bias `[N]`, or `None` | fp16 / bf16 / fp32 | 1D ND |
| `eps` | Attribute | Stability constant added before reciprocal square root | float | scalar |
| `z` | Optional input | Gate activations `[M,N]`, or `None` | fp16 / bf16 / fp32 | 2D ND |
| `out` | Optional input/output | Caller-provided output, otherwise allocated by the wrapper | same as `x` | 2D ND |
| `group_size` | Optional attribute | Per-group width `N_group`; `None` defaults to `N` | int | scalar |
| `norm_before_gate` | Attribute | Gate after normalization when true, before when false; default true | bool | scalar |
| `is_rms_norm` | Attribute | RMSNorm when true, LayerNorm when false; default false | bool | scalar |
| `activation` | Optional attribute | `swish` (default), `silu` (alias), or `sigmoid`; unsupported names raise `ValueError`, also when `z=None` | str | scalar |
| return value | Output | `(out, mean, rstd)`; `mean=None` for RMSNorm | output dtype / fp32 statistics | `[M,N]`, `[G*M]` |

## Constraints

- `M` and `N_group` must be positive, and `N` divisible by `group_size`. `weight` and optional `bias` have shape `[N]`; optional `z` and `out` match `x`. All require contiguous last dimensions.
- `G=N/N_group` counts normalization groups within each row. For GDN output normalization, `[T,H_local,D_v]` is flattened to `[M,N]` with `M=T*H_local` and `N=D_v`: each row is one token/value-head pair, and model heads do not become normalization groups. `group_size=None` gives `G=1`.
- Statistics use group-major indexing `group*M+row`. Caller-provided `out` is reused and overwritten; input `x`, `weight`, `bias`, and `z` are otherwise read only. Allocate a separate `out`; overlapping output/input storage is not qualified. No caller-visible layout or dtype conversion is introduced by this wrapper. Device, dtype compatibility and non-overlapping storage remain caller preconditions inherited from the upstream wrapper.
- Multi-group inputs retain the BASE/BM64 launch. Single-group optimization requires a known positive runtime vector-core count `P`, a reported UB capacity of at least 192 KiB, qualified modes and signed 32-bit offsets including padded lanes. Other inputs retain BASE/BM64, which can still have the upstream UB limitation. `P` controls workload selection and caps the HOIST grid; it is not a device model identifier. Activation dtype mismatches among `x`, `z` and `out`, and unsupported resource/layout combinations, do not enter the optimized paths. Parameter precision is qualified separately.
- Single-group NPU calls require device properties initialized through the existing `init_device_properties_triton()` contract. The UB getter uses the detected device property or its existing compatibility default. Grouped calls do not query these properties.
- BASE's existing `65536 / element_size` feature-width guard is separate from the compiler's full-tile UB limit.
- Forward inference only; positive finite `eps` and finite floating inputs are the intended domain. There is no backward implementation in this module. Graph replay and full-model qualification are not established by the recorded single-operator tests.

## Adaptive row tiles

Within the single-group resource envelope, both kernels use the same candidate-selection procedure: choose the largest power-of-two BM whose estimated working set fits the 192 KiB calibrated budget. BASE and HOIST have empirical BM caps of 16 and 32. Larger reported UB capacities do not increase the budget or widen qualification.

Both routes share qualification for FP16/BF16/FP32 LayerNorm or RMSNorm, optional gate/bias, either gate order, and SiLU or sigmoid. Each weight/bias independently uses the activation dtype or FP32; `x`, optional `z` and `out` share a supported floating dtype. Unit inner strides and non-overlapping caller-provided output remain required, and actual row strides use each candidate's padded-offset check.

| Route | Candidate width envelope | Resource requirement |
| --- | --- | --- |
| BASE | Determined by its model-fitting BM | At least BM1 fits the common estimate |
| HOIST | Determined by its model-fitting BM | At least BM1 fits its independent estimate |

`BN` is `N_group` rounded up to a power of two. There is no separate width or dtype/gate-order list for either route. At BN8192, no-gate/no-bias modes admit HOIST/BM1: the estimate is 184 KiB for FP16/BF16 and 168 KiB for FP32. Heavier modes can have no fitting HOIST candidate. At BN16384, even the lightest BM1 estimates are 264 KiB for BASE and 328 KiB for HOIST, so both are unavailable under the fixed budget. Finite B3 public-wrapper checks cover model-selected BASE and HOIST through BN8192, including no-gate/no-bias HOIST/BM1 in FP16/BF16/FP32. These checks validate the recorded cases; the estimate does not guarantee every possible input or compiler allocation.

For BF16 RMSNorm with SiLU post-gating, the model produces the following tiles. This table describes formula outputs; it is not a dispatch lookup table.

| Rounded column tile `BLOCK_N` | BASE BM | HOIST BM | First HOIST M at P40 |
| --- | --- | --- | --- |
| 1–128 (powers of two) | 16 | 32 | 289 |
| 256 | 16 | 16 | 145 |
| 512 | 16 | 8 | 73 |
| 1024 | 8 | 4 | 37 |
| 2048 | 4 | 2 | 19 |
| 4096 | 2 | 1 | 10 |
| 8192 | 1 | — | — |

FP16 pre-gate RMSNorm at `BLOCK_N=1024` has BASE/BM8 and HOIST/BM4 candidates and uses the same workload cutoff. `BLOCK_N` is `N_group` rounded up to a power of two. BASE and HOIST each check their own padded row/column offsets using the actual operand strides. If even BM1 does not fit the estimate, the candidate is unavailable; there is no forced BM1 clamp. This naturally excludes HOIST at BN8192 for BF16 gated RMSNorm while allowing lighter no-gate/no-bias modes to use the same candidate and workload procedure.

The byte estimate uses `F=4*BM*BN` for one FP32 matrix, `V=4*BN` for a parameter vector, and `C=element_size*BM*BN` for FP16/BF16 conversion. Native FP32 activations use `C=0` because their loading work set is already counted in `F`. FP32 weights do not change BF16/FP16 activation conversion costs: parameter vectors compute in FP32 regardless of storage precision. With `z`, `b` and `p` denoting gate, bias and normalize-before-gate flags:

```text
BASE  = (3+z)*F + (1+z*(1-p))*C + (1+b)*V + R
HOIST = (5+2*z+b)*F + (1+int(z or b))*C + R
R = 8 KiB
```

These are effective working-set estimates calibrated from dataflow and compile/device evidence, not measured compiler allocation or a guaranteed UB upper bound. HOIST's broadcast parameters are included in its matrix coefficient rather than counted again as vectors. The coefficients assume buffer reuse; the empirical reserve covers unmodeled statistics, alignment and scratch. The reserve is not a uniquely fitted or measured fixed overhead. Previously successful larger tiles can be conservatively excluded by this common model.

After independently qualifying both candidates, every width uses one execution rule: select HOIST when `4 * ceil(M/HOIST_BM) >= P`, otherwise BASE. An unavailable HOIST candidate selects BASE. This is the integer form of `S = ceil(M/HOIST_BM) / P >= 0.25`; below one wave, `S` is a wave fraction rather than fractional iterations for active programs. HOIST launches `min(P, ceil(M/HOIST_BM))` programs and uses that grid size as its loop stride. The BM caps and quarter-wave cutoff are empirical performance choices supported by B3 comparisons and boundary probes, not UB limits or guarantees of optimal performance for every shape.

Inputs outside qualification use BASE/BM64: unknown/smaller UB, unavailable P, unsupported activation/output or parameter dtype combinations, and out-of-range padded offsets. Invalid supplied P values are rejected by scalar validation. This fallback retains the upstream launch configuration; it does not guarantee that upstream resource or indexing limits are repaired.

## Origin and Differences

- **Origin**: The existing vLLM-Ascend gated normalization implementation is adapted from Flash Linear Attention's gated LayerNorm and the Triton LayerNorm tutorial; see the source-file header.
- **Differences**:
    - NPU adaptation: selects smaller BASE row tiles for eligible inputs and uses persistent execution with parameter reuse for suitable workloads.
    - Reuses the BASE implementation, adds a persistent HOIST kernel, and uses the existing initialized device-property getters. Both activation IDs, the public signature and statistics layout are preserved.
    - Both LayerNorm kernels explicitly mask padded columns before reducing the mean, including after pre-gating.

## Test Cases

The single-card test compares output and group-major statistics against a CPU fp32 reference. It covers LayerNorm/RMSNorm, optional bias/gate, all activation names, pre/post gating, grouping, caller-provided `out`, the shared HOIST boundary including new narrow widths, N192/N512 resource-envelope points, and flattened GDN shapes including M20449/N128. Two-seed mixed-parameter cases keep BF16/FP16 activation tensors separate from FP32 weights/biases, checking BASE and independently qualified HOIST routes, output reuse and padded storage. On devices matching the resource guard it also checks the public wrapper's wide BASE and HOIST launches as well as their numerical results.

For every compared tensor, both finite-value checks and both contribution-guide accuracy conditions must pass: at least 99% of elements satisfy `abs(actual-reference) <= atol + rtol*abs(reference)`, and the maximum absolute error does not exceed the bound below.

| Compared tensor dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| fp16 | 2^-9 | 2^-9 | 0.1 |
| bf16 | 2^-6 | 2^-6 | 1 |
| fp32 | 2^-10 | 2^-16 | 0.01 |

Output uses its own dtype; `mean` and `rstd` always use the fp32 row of this table, independently of input dtype. CPU unit tests and NPU tests share the assertion in `tests/accuracy_utils.py`.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m unittest discover -s tests/ut/ops -p 'test_layernorm_gated_*.py' -v
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_layernorm_gated.py
```

The host suite requires CPU PyTorch. It exercises scalar dispatch, wrapper launch arguments, accuracy-assertion boundaries using real CPU tensors, and the actual pre/post gate branch AST for each kernel. It does not compile Triton or emulate its vector/reduction execution. The module-level A2/A3 skip guard covers every device test, and the autouse initialization fixture also skips unsupported devices before initializing properties.

### Recorded B3 public-wrapper checks

The following finite regressions use Ascend910B3 with 40 vector cores and two seeds per case. All recorded kernel/BM/BN/grid configurations matched the plan. Applicable `out`, `mean` and `rstd` tensors were finite; every element met the tolerance above, and all maximum-error checks passed. Input/parameter invariance, row strides, caller-output reuse and padding checks also passed.

| Tested source | Scope | Numerical/route checks |
| --- | --- | --- |
| `5331b39cc` | Independent activation/parameter precision, both gate orders, BASE-only and qualified mixed-parameter HOIST | 22/22 passed |
| `5331b39cc` | Native parameters, narrow-width cutoffs, wide small-BM routes, FP32, strided/caller output | 18/18 passed |
| `41ab563b9` | LayerNorm column tails at N127/N384, pre/post gate, BASE/HOIST, mixed parameters and strided/caller output | 16/16 passed |
| `f41228237` | Narrow mixed-parameter HOIST, both gate orders, column tails and strided/caller output | 24/24 passed |
| `edc4ff3d1` | General BN256/512 and qualified wide RMS modes, FP32 parameters, optional inputs, strides and caller output | 40/40 passed |
| `edc4ff3d1` | Four N128 mixed-parameter RMSNorm/LayerNorm comparisons, BASE64 and HOIST32, both gate orders | 16/16 passed |
| `09862f7e0` | Model-selected BASE/HOIST at BN1024–8192, LayerNorm/RMSNorm, optional gate/bias, native/FP32 parameters, column tails and strided/caller output | 88/88 passed |

The model-selected regression includes 32 BN8192 checks: 20 BASE/BM1 and 12 HOIST/BM1, with logical widths 4097 and 8192. The HOIST cases have no gate or bias and cover FP16/BF16/FP32; heavier modes can still have no fitting candidate. Both kernels passed the 18 supplementary BN8192 compile-only specializations, alongside two existing FP32 RMSNorm signatures. Compilation and device correctness remain separate evidence.

The column-tail source also passed eight local compile-only specializations targeting B3. Compilation and device numerics are separate checks. The two earlier regressions remain attributed to their tested source; they are not additional reruns of the corrected kernels. The numerical conclusions come from the returned device summaries; the full target tensor/log trees were not independently rechecked locally.

The four N128 mixed-parameter comparisons also passed eight target-kernel canaries and produced median paired speedups of 1.1141x–1.2319x over frozen upstream BASE/BM64 (`716645a5721f8d740a7041580705011d30f1e012`). Each point uses three ABBA blocks and six pairs; all 24 pairs are retained. These are finite single-operator results, not performance guarantees for every qualified mode.

Host checks cover runtime vector-core counts beyond P40, including the P48 narrow-width boundary at M352/M353 and the capped public-wrapper grid. The B3/P40 device results above remain attributed to their tested sources.

## Production integration and initialization

`register_ascend_customop` in `vllm_ascend/utils.py` maps vLLM's `RMSNormGated` to `AscendRMSNormGated` in `vllm_ascend/ops/layernorm.py`. Its `forward_oot` passes the activation through `LayerNormFn.forward`, which flattens leading dimensions, ensures contiguous last dimensions/parameters, calls `layer_norm_fwd_npu`, and restores the original output shape. This is a shared model-layer operator, used by gated delta-network output normalization (Qwen3-Next/GDN); it is not a runner-only kernel. FLA's separately registered `FusedRMSNormGated` is a different path and is not covered by this optimization.

The production worker calls the existing `init_device_properties_triton()` during device initialization (`vllm_ascend/worker/worker.py`) before runtime use. Direct single-group NPU wrapper callers must honor the same initialization contract. The wrapper does not initialize devices, synchronize, perform host/device copies, mutate global configuration or register warmup variants. It allocates the output when absent and fp32 statistics on the input device. Callers use the public wrapper rather than launching either private kernel.

## JIT specialization and recompilation

White-box analysis of the kernel arguments and launch configuration:

| Argument/configuration | Domain and specialization behavior |
| --- | --- |
| `x`, `out`, `weight`, optional `bias`/`z`, statistics pointers | Floating pointer dtype and alignment classes can specialize. Optional `None` versus Tensor also changes signatures; heuristics derive `HAS_BIAS` and `HAS_Z`. Contents and full pointer addresses are not keys. |
| Runtime row strides, `M`, per-group `N`, `eps` | Included in `do_not_specialize` in both kernels. Runtime type differences still matter; explicit constexpr values are unaffected. Shape changes can still change tiling and selected kernel. |
| HOIST `num_m_blocks` | Runtime loop bound included in `do_not_specialize`. Changing the grid alone is not a new specialization. |
| `BLOCK_M`, `BLOCK_N` | Compile-time tile extents required for `tl.arange` and layout generation; values depend on the selected BM and power-of-two feature width. |
| `NORM_BEFORE_GATE`, `IS_RMS_NORM` | Compile-time control flow removes unused normalization/gating operations. |
| `ACTIVATION` | Compile-time branch ID: 0 for both `swish` and `silu`, 1 for `sigmoid`. The alias shares an ID; sigmoid introduces a necessary math variant in both kernels. Validation still applies when no gate is supplied. |
| Compiler/target/source/cache | Effective compiler options, backend/target, source and cache state can require fresh compilation. No autotuning or new compiler option is introduced. |

The bounded variant space follows the algorithm and tile differences. This is a source analysis; observed compilation counts must be measured separately for startup and serving.

## Validation and reporting

Report source commits, hardware, toolchain, shapes, dtypes, activation and gate order with each result. Keep host checks, operator accuracy/performance, and model evaluation separate, following the [Triton contribution guide](../../../../docs/source/developer_guide/contribution/triton_operators.md). Measure compilation counts for reachable model shapes and metadata, separating startup from serving and distinguishing compilation from cache hits.

No warmup registration is added. If variants are registered later, validate registration and reuse through the same public wrapper and the selected component's active registry window. Graph replay and additional hardware require their own validation.

Source-specific results and outstanding validation items are maintained in the [PR testing section](https://github.com/vllm-project/vllm-ascend/pull/17602). Historical measurements remain attributed to their tested source and environment.
