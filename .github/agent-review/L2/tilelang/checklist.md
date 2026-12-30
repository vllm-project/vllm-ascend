# TileLang Operator Review Checklist

Use the [TileLang operator contribution guide](../../../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md)
when reviewing kernels, their public wrappers, callers and tests. Trace each
finding to a changed line and a concrete input or execution path.

- `L2-tilelang#dispatch-contract` [Default: MUST-FIX]: Trace an accepted and a declined call
  through the changed selector and wrapper. Check device, configuration, cache
  layout, batch and actual tensor views. Identify whether the caller or the
  wrapper owns fallback. Verify that the selected fallback consumes compatible
  inputs exactly once and cannot repeat a caller-visible write after a partial launch.
  For graph-visible changes, check the schema, FakeTensor behavior and mutation
  declarations at the owning boundary. Report a correctness defect only with
  a concrete input or execution path.
- `L2-tilelang#eligibility-ownership` [Default: SHOULD-FIX]: Verify that model layers
  and attention backends use the public wrapper. Flag any caller that bypasses
  it to compile a `PrimFunc` or launch the compiled kernel directly.
  For TileLang-only layout constants or tuning thresholds duplicated in a
  shared backend, identify the affected sites and how a change could cause drift.
  A shared predicate needed before input preparation and a later check of a
  dynamic view can both be necessary. Do not prescribe helper names or flag a
  condition solely because it appears in the caller.
- `L2-tilelang#kernel-design` [Default: MUST-FIX]: Check `T.Kernel` block ownership, partial tiles,
  padding and write boundaries. Verify Cube vs Vector (`T.SimtVF` / `T.SimdVF`)
  division (noting `T.Parallel` inside `T.SimtVF` does not auto-tensorize to
  SIMD). For mixed Cube/Vector kernels, verify whether Cube outputs pass
  directly from L0C to paired AIV UB via `T.dual_copy` (checking the 1:2
  AIC/AIV split and UB capacity) or stage through global memory/workspace.
  Check explicit synchronization and `T.Pipelined` buffer reuse across
  iterations. Trace new device logic through its helpers. Flag new or expanded
  use of handwritten device code (including PTO, CCE intrinsics and Ascend C)
  or patches to generated `kernel_source`. For `T.import_source` or
  `T.call_extern`, identify the imported source or callee and the path that
  uses it. Do not flag public DSL primitives such as `T.simd.*`, inspection
  of compiler output or unchanged legacy uses.
- `L2-tilelang#write-ownership` [Default: MUST-FIX]: For in-place updates or persistent workspaces
  allocated via `current_workspace_manager()`, verify storage is retained across
  ACL Graph replay, output addresses stay stable, and writes stay within
  allocated bounds without clobbering adjacent slots across non-default streams
  or repeated invocations. For recurrent updates, trace a subsequent call
  that consumes the written state. Check that a test reset does not hide
  incorrect writeback.
- `L2-tilelang#numerics` [Default: MUST-FIX]: Compare accumulator dtype, reductions, casts and
  rounding points against an independent reference implementation. When
  several operations share an accumulator, check which one initializes it
  and which must preserve earlier contributions. For data movement or
  integer/index outputs, require exact comparison.
- `L2-tilelang#warmup-and-specialization` [Default: SHOULD-FIX]: Check that `tilelang` is imported
  lazily inside worker-side methods and package detection uses `HAS_TILELANG`.
  Check `target="ascend"` and `execution_backend="tvm_ffi"`. For registry
  warmup, verify that the wrapper subclasses `AscendTileLangJitKernel` and
  registers inside an active `JitWarmupRegistry` window.
  Verify that the compile key covers changes to shapes, dtypes, strides,
  tiling choices, optional arguments and compiler options that affect code
  generation. Check that request counts and token rows stay dynamic where
  supported. Otherwise, verify that the variants are bounded and documented.
  For each reachable graph bucket, verify a warmed key or a safe fallback.
  Trace a runtime call to the executable prepared during warmup.
  Check that tests use compilation counts or traces to show that calls with
  warmed keys trigger no new compilation. Include ACL Graph replay where
  applicable.
  With the standard launcher, check that eager functions and lazy factories
  reuse the same JIT object and native cache entry as warmup. If the wrapper
  creates a JIT object per key, check whether each key selects a distinct
  implementation or only specializes one implementation.
  For [custom launchers and caches](../../../../docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md#custom-launchers-and-caches),
  trace the runtime lookup. If the wrapper calls `_get_or_compile(key)`,
  verify that `compile(key)` populates `self._compiled_cache[key]`.
  Check device ownership even on hits. During capture, a miss must lead to
  a safe fallback or a clear error before compilation or state changes.
- `L2-tilelang#performance-evidence` [Default: SHOULD-FIX]: Match each speedup claim to its baseline,
  shapes, device and measurement methodology. Check that cold compilation,
  cache restoration and steady execution are separated, and persistent workspace
  or graph-buffer memory costs are accounted for.
- `L2-tilelang#delivery-evidence` [Default: SHOULD-FIX]: Allow standalone operators
  at the package root. Check that new subdirectories group implementations by
  function or algorithm family, even when only one model uses them.
  Check that new or moved operators include an
  operator document following `vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md`,
  update the inventory in `vllm_ascend/ops/tilelang/README.md`, and place
  new single-card accuracy tests under
  `tests/e2e/nightly/single_node/ops/tilelang/test_<operator>.py`. Extend existing
  operator tests in place. Check module-level `HAS_TILELANG` and `is_950()`
  skip guards and lazy `tilelang` imports. For CPU coverage, check eligibility,
  specialization and input validation under `tests/ut/ops/tilelang/`, shared
  warmup behavior under `tests/ut/model_executor/warmup/` and caller dispatch
  and fallback in the corresponding model or attention tests, as applicable.
  For optional paths, look for call counts or trace events that distinguish
  a kernel launch from a fallback. Both paths may produce identical outputs.
  Record missing runtime evidence in the review summary.
