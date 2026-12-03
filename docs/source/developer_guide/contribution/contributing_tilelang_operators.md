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
- [ ] Kernel source and a public Python wrapper under `vllm_ascend/ops/tilelang/`. Update the [operator inventory](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/tilelang/README.md) with the production caller and operator document.
- [ ] Operator document: add or update `vllm_ascend/ops/tilelang/docs/<operator>.md` in the same PR, following the [operator documentation template](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md) to describe the algorithm, interface, constraints, origin, and tests.
- [ ] Single-card NPU accuracy tests under `tests/e2e/nightly/single_node/ops/tilelang/`. See [Testing](#testing) for placement, collection and guards.
- [ ] CPU tests for operator logic under `tests/ut/ops/tilelang/` and for shared warmup behavior under `tests/ut/model_executor/warmup/`, as applicable. Cover dispatch at the model or attention entry point that selects the implementation.
- [ ] Repository-wide deliverables: see the [contribution guide](index.md) and [release note guide](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/README.md).

## CustomOp and torch.compile registration

Reuse the existing CustomOp or attention entry point when it already owns the graph boundary. Document which code runs during capture, on replay, or eagerly between captured segments. Keep the public signature and output ownership compatible with the fallback.

For a new or changed graph-visible operator, keep its schema, FakeTensor implementation and `mutates_args` consistent with the real outputs, aliases and writes. An internal helper can rely on the existing boundary if it already accounts for all observable effects, including writes to persistent state.

## TileLang operator coding guidelines { #tilelang-operator-coding-guidelines }

The shared [clean code baseline](operator_quality_bar.md#clean-code-baseline)
applies. In addition:

### Operator layout

A standalone operator can live directly under `vllm_ascend/ops/tilelang/`. Group related implementations by function or algorithm family.

This illustrative layout shows two operators used by the same model. RMSNorm fits in a single module, `rms_norm.py`. The prefill and decode kernels for recurrent attention share the helpers in `_state_layout.py`. Both operator documents live under `docs/`.

```text
vllm_ascend/ops/tilelang/
├── README.md
├── __init__.py
├── docs/
│   ├── rms_norm.md
│   └── recurrent_attention.md
├── rms_norm.py
└── recurrent_attention/
    ├── __init__.py
    ├── _state_layout.py
    ├── prefill.py
    └── decode.py
```

A single production caller does not justify a model-specific directory. List the caller in the operator inventory and keep model-specific orchestration in the model layer or attention backend.

### Public interface and integration

Model layers and attention backends call the operator's public Python wrapper. The wrapper handles input validation, output allocation, compile-key construction and tiling. Callers must not compile a `PrimFunc` or launch the compiled kernel directly.

The caller chooses the algorithm and coordinates communication and state management. For example, an attention backend can choose packed sparse attention and supply a logical cache view and a block table. The TileLang operator owns the supported head counts, packed widths, strides and tiling choices. Adding support for a new head count should normally change only the operator and its tests.

Keep batch preparation with the component that owns the data. For example, when filtering out empty requests, apply the same row mapping to offsets, state indices, and initial-state flags. Refresh batch-dependent metadata in persistent buffers before each execution.

### Operator eligibility

Evaluate a condition when its inputs become available. Give each rule one owner. The following stages describe when to check conditions. They do not require separate classes or a common registry.

| When | What to decide | Where |
| --- | --- | --- |
| Layer construction | Can this implementation serve the configured role, parallel layout, model dimensions and dtypes on this worker? | A lightweight initializer in the operator package. Use the [hardware profile](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/device/hardware_profile.py) for device capabilities. `HAS_TILELANG` only checks package discovery. Defer compiler imports until needed. |
| Cache binding | Does the allocated state have a supported dtype, page stride and layout? | The operator's binding code. Register reachable keys when the required fields are final. Invalidate any previous binding when the cache changes. |
| Batch preparation | Which requests are active and how are they laid out? | The metadata builder prepares facts shared across layers. The operator decides whether it supports that batch and whether to use the fast path. |
| Launch | Are the actual views, offsets, devices, execution mode and selected specialization usable? | The public wrapper. Check the actual operands before copying, allocating temporary outputs or writing state. Use host metadata without reading device tensor values back to the CPU. |

Give each fallback one owner. If switching implementations changes input preparation, communication or state management, the model layer or attention backend selects the path before that work begins. When both implementations accept the same inputs and preserve the same output and state semantics, the public wrapper can call the fallback directly. Keep selection among compatible TileLang specializations inside the operator.

For caller-managed fallback, the initializer can return a callable or `None`. The callable can decline a valid but unsupported batch before changing caller-visible state. The caller then invokes the existing implementation exactly once. Use an explicit status if `None` already means a successful in-place update. If the wrapper has already performed the fallback, return success to the caller. Preserve diagnostics for invalid public inputs and unexpected compilation or execution failures.

In this example the attention backend owns the fallback. It resolves the logical cache and any block-table override for both implementations.

```python
if self.fast_attention is not None:
    result = self.fast_attention(query, cache, indices, table, metadata)
    if result is not None:
        return result
return native_attention(query, cache, indices, table, metadata)
```

Pass the facts the operator needs through existing typed inputs. Avoid passing the entire attention implementation or runner to a predicate. If a decision changes earlier work, such as how a convolution packs its output, expose a small compiler-free predicate from the operator package and reuse it at both sites. Check actual views again when the earlier decision cannot guarantee their layout.

Separate correctness constraints from performance thresholds. For a threshold, document the workload and test both sides. A small batch can be legal for a kernel and still run faster on the native path. Keep tuning constants with the code that makes that choice.

### TileLang DSL requirements

Write new kernels and new device logic in existing kernels entirely in the public TileLang Ascend DSL (`tilelang.ascend.language`). You may use any public DSL primitive, including `T.simd.*` in a `T.SimdVF` region.

Do not embed, import or call handwritten device code, including PTO, CCE intrinsics and Ascend C. You may inspect compiler output such as `kernel_source` for debugging or profiling, but never patch it. If the DSL lacks a required operation, report the gap upstream in TileLang.

Phase out existing handwritten helpers and source patches. Do not extend them or introduce new dependencies on them. Track their removal or replacement with DSL code separately.

### 950PR&950DT Products kernel design

- Document how `T.Kernel` distributes work across blocks and how each block owns its output tiles. Test partial tiles, padding and the write boundaries of any in-place updates.
- Describe the Cube and Vector split, including why Vector work uses SIMT (`T.SimtVF`) or SIMD (`T.SimdVF`) regions, as `T.Parallel` inside `T.SimtVF` does not auto-tensorize to SIMD instructions. By default, TileLang handles AIC/AIV assignment and Cube/Vector synchronization within one `T.Kernel`; explain any explicit synchronization and verify buffer reuse across iterations when using `T.Pipelined`.
- For mixed Cube/Vector kernels, state whether Cube results pass directly from L0C to paired AIV UB via `T.dual_copy` or stage through global memory/workspace. Document the corresponding 1:2 AIC/AIV tile split, UB capacity limits, or workspace memory costs.
- Record on-chip buffer layouts, accumulator dtype, alignment or tile-size constraints, and the target-shape assumptions behind any custom cache hints (such as `l2_cache_ctrl`).

See [Writing Ascend Kernels](https://github.com/tile-ai/tilelang/blob/v0.1.15/tilelang/ascend/README.md#writing-ascend-kernels) for the Ascend dialect and scheduling model.

## JIT specialization and recompilation { #jit-specialization-and-recompilation }

`AscendTileLangJitKernel` reuses the upstream `VllmTileLangJitKernel`. Use a frozen, hashable `CompileKey` and one `dispatch(...)` method to map runtime inputs to that key. In `get_warmup_keys(...)`, prefer `self._trace_dispatch(self.dispatch)(...)` with the reachable choices. The registry deduplicates keys per wrapper. The key must distinguish all choices that change the PrimFunc or compilation settings for a given wrapper.

| Input or configuration | Compile-key requirement |
| --- | --- |
| Tensor shape, dtype or stride | Include values used to construct buffer types, indexing or generated code. |
| Tiling and algorithm choices | Include choices that change generated code. |
| Optional arguments | Include presence or mode when it changes the PrimFunc interface or implementation. |
| Compiler options | Include choices affecting pass configuration, compiler flags or the executor interface, such as `out_idx`. |

Classify a field by how the kernel uses it. A page stride embedded in indexing belongs in the key. A stride passed through `T.StridedTensor` as a dynamic scalar can vary between calls. Likewise, a core count that changes tiling or generated code belongs in the key or the immutable wrapper layout. A runtime grid size alone does not. Keep tensor contents and addresses out of the key unless the generated program embeds them.

Keep request counts and token rows as runtime inputs when the operator and backend support them. If they must affect code generation, document the bounded set of compile keys, how inputs map to them, and what happens outside that set.

Validate key coverage against observed production inputs. After reducing variants, repeat accuracy and performance checks, then warm the required keys. Verify cold compilation and reuse from a second process with the same persistent cache when changing the compiler integration or dependencies.

## Operator integration { #operator-integration }

See [TileLang JIT warmup on Ascend](../Design_Documents/tilelang_jit_warmup.md) for the full startup flow, component registration windows, worked example, and troubleshooting guide.

### Implement the JIT wrapper

For registry warmup, subclass `AscendTileLangJitKernel` from `vllm_ascend.ops.tilelang.ascend_jit_warmup`. The worker drops TileLang registrations that do not use this base class, even if the wrapper compiles a `PrimFunc` directly. Use `tilelang.ascend.language`, `target="ascend"` and `execution_backend="tvm_ffi"`. Keep warmup free of tensor-data access, device allocations and kernel execution.

- **Standard launcher.** For both eager `@tilelang.jit` functions and lazy factories that return a `PrimFunc`, implement `dispatch`, `get_warmup_keys`, `warmup_inputs`, `kernel` and a `__call__` decorated with `@kernel_launcher`. Reuse the inherited compile and warmup methods. See the [launcher examples](../Design_Documents/tilelang_jit_warmup.md#launcher-forms).
- **Explicit compilation.** If the wrapper calls `tilelang.compile(prim_func, ...)` directly, implement `compile(key)` to prepare and retain the executable that runtime dispatch will use. See [Custom launchers and caches](../Design_Documents/tilelang_jit_warmup.md#custom-launchers-and-caches).

### Register warmup and reuse the wrapper

Share a wrapper across equivalent layers on one worker device. Use separate wrappers for incompatible immutable layouts or roles.

For `@tilelang.jit`, reuse one JIT object per implementation within the wrapper and let TileLang cache its specializations. If a key selects among different algorithms, return the existing JIT object for the selected algorithm. Document why any additional objects are needed.

Register the selected wrapper inside an active `JitWarmupRegistry` window once the inputs to dispatch are known. For strides determined by the allocated cache, register at cache binding. Registration outside a window is a no-op.

Verify that runtime dispatch reuses the executable prepared for each warmed key. Cover every reachable graph bucket with a warmed specialization or a compatible fallback. During capture, select the fallback before changing state. The default Ascend launcher raises an error on a cache miss.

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

For new single-card accuracy tests, use `tests/e2e/nightly/single_node/ops/tilelang/test_<operator>.py`. Extend an existing operator test in place. Use a module-level `pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")`, check any additional dependencies, and defer compiler imports until the test or fixture runs.

Before claiming scheduled coverage, check [nightly test selection](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/configs/nightly_config.yaml) and the test's skip guards. A job selecting `singlecard_ops/` does not collect tests in its sibling `tilelang/` directory. Report which tests actually ran.

In addition, verify the following behaviors:

- **Registration and dispatch**: A statically unsupported layer registers no keys. Exercise an accepted call, a declined batch, and a missing specialization. Use call counts or a trace to verify which implementation ran. When fallback is expected, check that it ran exactly once. See the [CopyKernel example](../Design_Documents/tilelang_jit_warmup.md#example-copykernel).
- **State and boundary integrity**: A declined path leaves inputs and state intact. Verify valid outputs and padding against the operator contract. Confirm that state slots outside the write range remain unchanged.
- **Graph replay**: Vary input data and metadata across replays, confirming which backend ran and that no new compilation occurred.
- **Performance reporting**: Report cold compilation, persistent-cache loading, and steady execution separately.
