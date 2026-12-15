# Contributing TileLang operators

This guide covers TileLang operator contributions for 950PR&950DT Products.
See [RFC #23332](https://github.com/vllm-project/vllm-ascend/issues/23332)
for the TileLang integration roadmap.

## Deliverables checklist

- [ ] PR description covering the changes, integration path and validation results.
- [ ] Kernel source and a public Python wrapper under `vllm_ascend/ops/tilelang/`. Update the [operator inventory](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/vllm_ascend/ops/tilelang/README.md).
- [ ] Operator document at `vllm_ascend/ops/tilelang/docs/<operator>.md` following the [operator template](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md).
- [ ] Single-card NPU accuracy tests. For nightly coverage, place new tests under `tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/`. See [Testing](#testing) for collection and device guards.
- [ ] CPU unit tests, when applicable: `tests/ut/ops/tilelang/test_<operator>.py` for host-side wrapper or dispatch logic and `tests/ut/model_executor/warmup/` for warmup logic. Name warmup test files after the component they exercise.
- [ ] Repository-wide deliverables: see the [contribution guide](index.md) and [release note guide](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/README.md).

## Overall objectives

TileLang operators merged into the project should meet quality requirements in four areas:

1. **Functionality:** Implement the required functionality and preserve compatibility across applicable devices supported by the project.
2. **Accuracy:** Meet operator-level and model-level accuracy criteria.
3. **Performance:** Performance optimization PRs improve over the baseline. Other PRs avoid unjustified performance regressions.
4. **Clean Code:** Keep code readable and maintainable, use reasonable specialization, and avoid undeclared external side effects.

## Detailed requirements

Contributors must provide the following content in the deliverables before merge.

### Functionality

- [ ] The PR description includes:
    - [ ] Functionality, inputs and outputs, production callers, and whether the operator is framework-wide or model-specific.
    - [ ] Motivation, such as model support, a bug fix, performance optimization, or temporary compatibility. Temporary implementations include a replacement and removal plan.
    - [ ] Cross-device compatibility and actual validation results. Device-specific optimization preserves functionality and correctness on other applicable devices through supported dispatch or an existing fallback.
- [ ] The document follows the [operator template](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md) and describes functionality, algorithm, parameters, constraints, origin and differences, and test entry points.
- [ ] The implementation matches the documented inputs, outputs and behavior, including dispatch conditions for hardware, dtype, shape, strides and configuration.
- [ ] The operator is integrated into the corresponding model or shared operator call path through an existing CustomOp or attention entry point.
- [ ] The integration provides the operator schema, FakeTensor implementation and mutation declarations (`mutates_args`) required by `torch.compile` when applicable.

### Accuracy

- [ ] The PR description includes:
    - [ ] Operator accuracy results against a reference implementation.
    - [ ] Model accuracy results against the baseline, recording the dataset revision, prompt template, sampling settings and seed.
- [ ] Test files provide:
    - [ ] Coverage of all declared input categories and relevant boundaries, including shapes, dtypes and layouts.
    - [ ] For framework-wide operators, coverage of the general interface and representative real shapes from applicable models.
    - [ ] For model-specific operators, coverage of real shapes and parameter combinations reachable in the target models under the declared configurations.
    - [ ] Parameterized representative cases and boundaries, avoiding redundant cases.
    - [ ] Checks of declared mutations and state updates across successive invocations, as well as returned outputs.
- [ ] The Markdown document identifies the reference implementation, applicable accuracy criteria and test commands.

See [Reference accuracy criteria](#reference-accuracy-criteria) in the appendix. Data movement and integer or index outputs require exact comparison as appropriate to their semantics.

### Performance

For non-performance PRs, avoid unjustified performance regressions. New functionality may justify a reasonable end-to-end regression; quantify and explain it. Model performance may be reported as percentage changes rather than absolute figures.

- [ ] The PR description includes:
    - [ ] Operator performance results against the baseline.
    - [ ] Model performance results on a representative workload, identifying latency or throughput metrics.
    - [ ] Matching comparison conditions, including versions, devices, inputs, model configuration and measurement methodology.
    - [ ] Cold compilation, cache restoration and steady execution measured separately, with persistent workspace and graph-buffer memory costs accounted for.

### Clean Code

- [ ] Source files meet these requirements:
    - [ ] Clear responsibility boundaries, reasonable reuse, and comments explaining important design choices. See [coding guidelines](#tilelang-operator-coding-guidelines).
    - [ ] Clear naming consistent with surrounding code. Name each operator document after the operator and follow the [package layout](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/vllm_ascend/ops/tilelang/README.md).
    - [ ] No silent changes to caller-visible dtype, layout, contents or external state. Permitted in-place behavior is documented and tested.
    - [ ] Compilation and execution errors retain their diagnostics.
- [ ] The PR description includes a recompilation risk assessment based on [JIT specialization and recompilation](#jit-specialization-and-recompilation):
    - [ ] **White-box analysis:** Parameter domains, compile-key fields, generated PrimFuncs and compiler options, with justification for compile-time choices.
    - [ ] **Black-box validation:** Observed shapes and compile keys on a representative model workload, with compilation counts separated by startup and serving phases.
    - [ ] Causes and mitigation of unnecessary variants, plus remaining compilation conditions.
- [ ] Where warmup is used:
    - [ ] Source files include the wrapper and registration site for required variants.
    - [ ] Test files cover key space, registration windows and runtime coverage.
    - [ ] The Markdown document describes warmup scope and related configuration.

Reduce unnecessary specialization before warming up required variants. Follow the upstream [vLLM JIT kernel warmup guide](https://docs.vllm.ai/en/latest/contributing/jit_kernel_warmup/), [TileLang JIT warmup on Ascend](../Design_Documents/tilelang_jit_warmup.md), and the [operator integration](#operator-integration) summary below.

## Appendix

### Reference accuracy criteria

- **Absolute tolerance (`atol`)**: a fixed error allowance, including when the reference is near zero.
- **Relative tolerance (`rtol`)**: an error allowance proportional to the absolute reference value.

Compare each output element `actual_i` with its reference `golden_i`:

$$
\left|\mathrm{actual}_i-\mathrm{golden}_i\right| \leq \mathrm{atol}+\mathrm{rtol}\cdot\left|\mathrm{golden}_i\right|
$$

| Output dtype | rtol | atol | Maximum absolute error |
| --- | --- | --- | --- |
| FP16 | $2^{-9}$ | $2^{-9}$ | 0.1 |
| BF16 | $2^{-6}$ | $2^{-6}$ | 1 |
| FP32 | $2^{-10}$ | $2^{-16}$ | 0.01 |

Both conditions must hold:

1. At least 99% of elements satisfy the combined tolerance.
2. The maximum absolute error across all elements does not exceed the corresponding limit.

The maximum-error rule is $\max\left(\mathrm{fixed\_limit},\;32\cdot\mathrm{ULP}_{1.0}\right)$, where $\mathrm{ULP}_{1.0}$ is the unit in the last place at 1.0 for the output dtype; use the explicit limits in the table.

### TileLang operator coding guidelines { #tilelang-operator-coding-guidelines }

#### Naming

- Use `snake_case` for functions, ordinary parameters and local variables.
- Use `UPPER_SNAKE_CASE` for constants. Choose descriptive names for buffers, dimensions and tuning parameters.
- Replace unexplained magic numbers with named constants or derived expressions. Explain the purpose and selection rationale of algorithm and tuning constants.

#### Public interface and integration

- Expose a Python wrapper; callers use it instead of compiling or launching a PrimFunc directly.
- Encapsulate input validation, output allocation, compile-key construction and tiling in the wrapper.
- Document supported shapes, dtypes, layouts and in-place behavior. Reject unsupported inputs or use an existing fallback.
- Use consistent compile-key and launch-configuration rules for warmup and runtime execution.
- Keep compiler imports inside worker-side methods. Use `HAS_TILELANG` from `vllm_ascend.ops.tilelang` for package detection and check hardware and operator support separately.

#### Interface structure example

The following pseudocode shows the interface boundaries; it is not a runnable operator implementation. The component retains one JIT wrapper per worker device.

```python
class YourOp:
    def __init__(self):
        self._kernel = YourOpJitKernel()

    def register_warmup(self, inputs):
        self._kernel.register_warmup(inputs)

    def __call__(self, input):
        output = ...
        self._kernel(input, output)
        return output
```

Call `register_warmup(...)` during the active registry window, then use the same component's public entry point for runtime calls.

#### 950PR&950DT Products kernel design

- Start with TileLang's high-level Python DSL (`tilelang.ascend.language`). If it cannot express the required computation, use TileLang Ascend primitives such as `T.simd.*` in a `T.SimdVF` region, explicit data transfers, or synchronization and scheduling primitives.
- Use embedded Ascend C or patch generated `kernel_source` only when profiling demonstrates the need. Report missing DSL capabilities upstream in TileLang and document the workaround and its migration or removal plan in the PR description and operator document.
- Document how `T.Kernel` distributes work across blocks and how each block owns its output tiles. Test partial tiles, padding and the write boundaries of any in-place updates.
- Describe the Cube and Vector split, including why Vector work uses SIMT (`T.SimtVF`) or SIMD (`T.SimdVF`) regions, as `T.Parallel` inside `T.SimtVF` does not auto-tensorize to SIMD instructions. By default, TileLang handles AIC/AIV assignment and Cube/Vector synchronization within one `T.Kernel`; explain any explicit synchronization and verify buffer reuse across iterations when using `T.Pipelined`.
- For mixed Cube/Vector kernels, state whether Cube results pass directly from L0C to paired AIV UB via `T.dual_copy` or stage through global memory/workspace. Document the corresponding 1:2 AIC/AIV tile split, UB capacity limits, or workspace memory costs.
- Record on-chip buffer layouts, accumulator dtype, alignment or tile-size constraints, and the target-shape assumptions behind any custom cache hints (such as `l2_cache_ctrl`).

See [Writing Ascend Kernels](https://github.com/tile-ai/tilelang/blob/v0.1.15/tilelang/ascend/README.md#writing-ascend-kernels) for the Ascend dialect and scheduling model.

### JIT specialization and recompilation { #jit-specialization-and-recompilation }

`AscendTileLangJitKernel` reuses the upstream `VllmTileLangJitKernel`. An immutable compile key deduplicates warmup work; TileLang's native specialization keys control runtime cache reuse. Include every input or option that changes the PrimFunc or compilation settings:

| Input or configuration | Compile-key requirement |
| --- | --- |
| Tensor shape, dtype or stride | Include values used to construct buffer types, indexing or generated code. |
| Tiling and algorithm choices | Include choices that change generated code. |
| Optional arguments | Include presence or mode when it changes the PrimFunc interface or implementation. |
| Compiler options | Include choices affecting pass configuration, compiler flags or the executor interface, such as `out_idx`. |

Do not add launch-time tensor contents or full addresses to the key unless the implementation embeds them into the compiled program. Source, compiler, target and cache-state changes can also affect TileLang's persistent artifact reuse; a wrapper cache hit and a persistent-cache load are distinct from compilation.

Keep request counts and token rows as runtime inputs when the operator and backend support them. If they must affect code generation, document the bounded set of compile keys, how inputs map to them, and what happens outside that set.

Validate key coverage against observed production inputs. After reducing variants, repeat accuracy and performance checks, then warm the required keys. Verify cold compilation and reuse from a second process with the same persistent cache when changing the compiler integration or dependencies.

### Operator integration { #operator-integration }

See [TileLang JIT warmup on Ascend](../Design_Documents/tilelang_jit_warmup.md) for the full startup flow, component registration windows, worked example, and troubleshooting guide.

#### Implement the JIT wrapper

Subclass `AscendTileLangJitKernel` from `vllm_ascend.ops.tilelang.ascend_jit_warmup` and implement:

| Method | Purpose |
| --- | --- |
| `kernel(key)` | Return the selected TileLang JIT implementation. Import TileLang lazily and retain the JIT instance for runtime cache reuse. |
| `get_warmup_keys(...)` | Return the compile keys for the registered warmup inputs. |
| `warmup_inputs(key)` | Supply every `__call__` argument using upstream `TileLangWarmupTensor` metadata where tensors are required. |
| `__call__` | Use upstream `@kernel_launcher` to describe kernel selection and launch arguments. |

Use upstream TileLang's `tilelang.ascend.language` dialect. Configure the JIT implementation with `target="ascend"` and `execution_backend="tvm_ffi"`, together with the operator's compiler options. Keep the warmup path free of tensor-data access, device allocations and kernel execution.

#### Register warmup and reuse the wrapper

Create one wrapper per worker device. Call `register_warmup(...)` inside the model runner's active `JitWarmupRegistry` window and register all reachable graph buckets. Registration outside an active registry window is a no-op. Call the same wrapper with real tensors for runtime execution.

The worker compiles registered TileLang kernels before ACL Graph capture. Upstream `compile(key)` reuses the wrapper's launch specification to compile without executing the operator and populates TileLang's native call cache. The Ascend adapter checks device ownership and rejects a compilation miss during ACL Graph capture.

#### Integrate execution

TileLang's TVM FFI adapter installs the PyTorch NPU stream callback automatically and reads the current PyTorch NPU stream for each invocation. Validate non-default streams and changing inputs across graph replay.

Allocate persistent workspaces through `current_workspace_manager()` before memory profiling and graph capture, and retain their storage across replay. Test workspace reuse, output addresses and write boundaries, including first execution during capture when supported.

### Dependencies

Use the pinned TileLang and TVM FFI wheels from `Dockerfile.a5`, `Dockerfile.a5.openEuler`, and the selected-test workflow; versions are listed in [Dependency Version Management](dependency_version_management.md). TileLang bundles TVM; do not install a separate `apache-tvm` package.

Keep the CANN environment, BiSheng compiler, CCE-capable linker, headers and runtime libraries available for worker-side JIT compilation. SHMEM communication support is tracked separately in the RFC.

### Testing { #testing }

From the repository root, run the wrapper and warmup unit tests:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/model_executor/warmup/test_jit_warmup_tilelang.py tests/ut/model_executor/warmup/test_kernel_warmup.py
```

In a 950PR&950DT Products image with a visible NPU, run the infrastructure smoke test:

```bash
pytest -q tests/e2e/pull_request/one_card/test_tilelang_a5.py
```

These tests cover compilation, cache reuse, device ownership, stream and graph execution, workspace reuse, and FakeTensor integration. The smoke test in the PR suite uses example kernels to exercise the infrastructure. Validate each production operator with its own single-card accuracy tests and the model coverage described above.

The [A3 and A5 single-card nightly jobs](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/.github/workflows/configs/nightly_config.yaml) both collect `tests/e2e/nightly/single_node/ops/singlecard_ops/`. For scheduled coverage, add new tests under `singlecard_ops/tilelang/test_<operator>.py`.

Guard each module with `pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")`. Import `tilelang` and any modules that require it inside the test or a fixture so pytest can collect the module even when TileLang is unavailable.

Extend existing tests in place. The sibling `ops/tilelang/` directory is outside both jobs. Run those tests explicitly on Ascend 950, as in this Kimi RecoverSSM example.

```bash
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_kda_recoverssm.py
```

See [Testing](testing.md) for PR coverage requirements and runner selection.
