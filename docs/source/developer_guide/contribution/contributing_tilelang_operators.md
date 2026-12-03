# Contributing TileLang operators

TileLang operators target 950PR&950DT Products — the Ascend 950 hardware
family (Atlas 850E, Atlas 650E, Atlas 850, Atlas 650, and others), the A5
class in CI and runner terms. See
[RFC #23332](https://github.com/vllm-project/vllm-ascend/issues/23332)
for the TileLang integration roadmap.

This page covers the TileLang-specific parts of an operator contribution:
deliverables, CustomOp and `torch.compile` registration, the coding
guidelines, the TileLang specialization model, the JIT wrapper and warmup
registration, dependencies and testing. The shared quality bar —
functionality, accuracy, performance and clean code requirements, including
everything the PR description must state — is in the
[operator contribution quality bar](operator_quality_bar.md).

## Deliverables checklist

- [ ] PR description, stating everything required by
    [What your PR must include](operator_quality_bar.md#what-your-pr-must-include).
- [ ] Kernel source and a public Python wrapper under `vllm_ascend/ops/tilelang/`.
- [ ] Markdown operator document: `vllm_ascend/ops/tilelang/docs/<operator>.md`, covering functionality, algorithm, parameters, constraints, origin and test entry points per `vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md`.
- [ ] Single-card NPU operator tests: `tests/e2e/nightly/single_node/ops/tilelang/test_<operator>.py`. Extend the operator's existing test file for additional cases. The directory is reserved for these tests: no scheduled job collects it yet. Register it as an A5-only target in `nightly_config.yaml` when the first operator test is added. Guard each test module with `pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")` and import `tilelang` inside the test or a fixture so pytest can collect the module when the package is unavailable.
- [ ] CPU unit tests, when applicable: `tests/ut/model_executor/warmup/` for warmup and wrapper logic, named after the component they exercise; unit tests mirror the source path under `tests/ut/` (see [Write and run tests](testing.md)).
- [ ] Repository-wide deliverables: see the [contribution guide](index.md) and [release note guide](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/README.md).

## CustomOp and torch.compile registration

- Integrate the operator through an existing CustomOp or attention entry
    point. The implementation matches the documented inputs, outputs and
    behavior, including dispatch conditions for hardware, dtype, shape,
    strides and configuration.
- Provide the operator schema, FakeTensor implementation and mutation
    declarations (`mutates_args`) that `torch.compile` requires, matching
    the runtime behavior.

## TileLang operator coding guidelines { #tilelang-operator-coding-guidelines }

The shared [clean code baseline](operator_quality_bar.md#clean-code-baseline)
applies. In addition:

### Public interface and integration

- Expose a Python wrapper; callers use it instead of compiling or launching a PrimFunc directly.
- Encapsulate input validation, output allocation, compile-key construction and tiling in the wrapper.
- Keep compiler imports inside worker-side methods. Use `HAS_TILELANG` from `vllm_ascend.ops.tilelang` for package detection and check hardware and operator support separately.

### Interface structure example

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

### 950PR&950DT Products kernel design

- Start with TileLang's high-level Python DSL (`tilelang.ascend.language`). If it cannot express the required computation, use TileLang Ascend primitives such as `T.simd.*` in a `T.SimdVF` region, explicit data transfers, or synchronization and scheduling primitives.
- Use embedded Ascend C or patch generated `kernel_source` only when profiling demonstrates the need. Report missing DSL capabilities upstream in TileLang and document the workaround and its migration or removal plan in the PR description and operator document.
- Document how `T.Kernel` distributes work across blocks and how each block owns its output tiles. Test partial tiles, padding and the write boundaries of any in-place updates.
- Describe the Cube and Vector split, including why Vector work uses SIMT (`T.SimtVF`) or SIMD (`T.SimdVF`) regions, as `T.Parallel` inside `T.SimtVF` does not auto-tensorize to SIMD instructions. By default, TileLang handles AIC/AIV assignment and Cube/Vector synchronization within one `T.Kernel`; explain any explicit synchronization and verify buffer reuse across iterations when using `T.Pipelined`.
- For mixed Cube/Vector kernels, state whether Cube results pass directly from L0C to paired AIV UB via `T.dual_copy` or stage through global memory/workspace. Document the corresponding 1:2 AIC/AIV tile split, UB capacity limits, or workspace memory costs.
- Record on-chip buffer layouts, accumulator dtype, alignment or tile-size constraints, and the target-shape assumptions behind any custom cache hints (such as `l2_cache_ctrl`).

See [Writing Ascend Kernels](https://github.com/tile-ai/tilelang/blob/v0.1.15/tilelang/ascend/README.md#writing-ascend-kernels) for the Ascend dialect and scheduling model.

## JIT specialization and recompilation { #jit-specialization-and-recompilation }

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

## Operator integration { #operator-integration }

See [TileLang JIT warmup on Ascend](../Design_Documents/tilelang_jit_warmup.md) for the full startup flow, component registration windows, worked example, and troubleshooting guide.

### Implement the JIT wrapper

Subclass `AscendTileLangJitKernel` from `vllm_ascend.ops.tilelang.ascend_jit_warmup` and implement:

| Method | Purpose |
| --- | --- |
| `kernel(key)` | Return the selected TileLang JIT implementation. Import TileLang lazily and retain the JIT instance for runtime cache reuse. |
| `get_warmup_keys(...)` | Return the compile keys for the registered warmup inputs. |
| `warmup_inputs(key)` | Supply every `__call__` argument using upstream `TileLangWarmupTensor` metadata where tensors are required. |
| `__call__` | Use upstream `@kernel_launcher` to describe kernel selection and launch arguments. |

Use upstream TileLang's `tilelang.ascend.language` dialect. Configure the JIT implementation with `target="ascend"` and `execution_backend="tvm_ffi"`, together with the operator's compiler options. Keep the warmup path free of tensor-data access, device allocations and kernel execution.

### Register warmup and reuse the wrapper

Create one wrapper per worker device. Call `register_warmup(...)` inside the model runner's active `JitWarmupRegistry` window and register all reachable graph buckets. Registration outside an active registry window is a no-op. Call the same wrapper with real tensors for runtime execution.

The worker compiles registered TileLang kernels before ACL Graph capture. Upstream `compile(key)` reuses the wrapper's launch specification to compile without executing the operator and populates TileLang's native call cache. The Ascend adapter checks device ownership and rejects a compilation miss during ACL Graph capture.

### Integrate execution

TileLang's TVM FFI adapter installs the PyTorch NPU stream callback automatically and reads the current PyTorch NPU stream for each invocation. Validate non-default streams and changing inputs across graph replay.

Allocate persistent workspaces through `current_workspace_manager()` before memory profiling and graph capture, and retain their storage across replay. Test workspace reuse, output addresses and write boundaries, including first execution during capture when supported.

## Dependencies

Use the pinned TileLang and TVM FFI wheels from `Dockerfile.a5`, `Dockerfile.a5.openEuler`, and the selected-test workflow; the pins are listed in [Dependency version management](dependency_version_management.md). TileLang bundles TVM; do not install a separate `apache-tvm` package.

Keep the CANN environment, BiSheng compiler, CCE-capable linker, headers and runtime libraries available for worker-side JIT compilation. SHMEM communication support is tracked separately in the RFC.

## Testing { #testing }

From the repository root, run the wrapper and warmup unit tests:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/model_executor/warmup/test_ascend_tilelang_jit_warmup.py tests/ut/model_executor/warmup/test_kernel_warmup.py
```

In a 950PR&950DT Products image with a visible NPU, run the infrastructure smoke test:

```bash
pytest -q tests/e2e/pull_request/ops/tilelang/test_tilelang_integration.py
```

These tests cover compilation, cache reuse, device ownership, stream and graph execution, workspace reuse, and FakeTensor integration. The smoke test in the PR suite uses example kernels to exercise the infrastructure. Validate each production operator with its own single-card accuracy tests and the model coverage described above.

Single-card accuracy tests belong in `tests/e2e/nightly/single_node/ops/tilelang/`, deliberately outside the shared `singlecard_ops/` directory that the A3 and A5 nightly jobs both collect. The directory is reserved for TileLang operator tests and is not collected by any nightly job; register it as an A5-only nightly target when the first operator test lands. See [Testing](testing.md) for PR coverage requirements and runner selection.
