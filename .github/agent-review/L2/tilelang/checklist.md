# TileLang Operator Review Checklist

Use the [TileLang operator contribution guide](../../../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md)
when reviewing kernels, their public wrappers, callers and tests. Trace each
finding to a changed line and a concrete input or execution path.

- `L2-tilelang#dispatch-contract` [Default: MUST-FIX]: Trace an accepted and a declined call
  through the changed selector and wrapper. Check device, configuration, cache
  layout, batch and actual tensor views. Verify that fallback accepts the same
  logical inputs and cannot repeat a caller-visible write after a partial launch.
  For graph-visible changes, check the schema, FakeTensor behavior and mutation
  declarations at the owning boundary. Report a correctness defect only with
  a concrete input or execution path.
- `L2-tilelang#eligibility-ownership` [Default: SHOULD-FIX]: Check for TileLang-only
  layout constants or tuning thresholds duplicated in a shared backend. Identify
  the rule, the affected sites and how a parameter change could cause drift.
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
  iterations. Check that kernels start with the high-level Python DSL and use
  TileLang Ascend primitives such as `T.simd.*` only where the DSL cannot express
  the computation. For embedded Ascend C or changes to generated `kernel_source`,
  check that profiling demonstrates the need, the DSL gap is reported upstream
  in TileLang, and the PR description and operator document include a migration
  or removal plan.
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
  For the standard launcher, verify the wrapper subclasses
  `AscendTileLangJitKernel` and configures
  `target="ascend"` with `execution_backend="tvm_ffi"`.
  Trace changing shapes, dtypes, strides, tiling choices, optional arguments and
  compiler options into the compile key and verify request counts or token rows
  stay dynamic where supported (or bounded and documented). For registry
  warmup, check registration inside an active `JitWarmupRegistry` window
  and wrapper reuse at runtime. For each reachable graph bucket, verify a
  warmed key or a safe fallback. For [custom launchers and caches](../../../../docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md#custom-launchers-and-caches),
  check which cache the launcher actually uses and how it handles a miss.
- `L2-tilelang#performance-evidence` [Default: SHOULD-FIX]: Match each speedup claim to its baseline,
  shapes, device and measurement methodology. Check that cold compilation,
  cache restoration and steady execution are separated, and persistent workspace
  or graph-buffer memory costs are accounted for.
- `L2-tilelang#delivery-evidence` [Default: SHOULD-FIX]: Check that new or moved operators include an
  operator document following `vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md`,
  update the inventory in `vllm_ascend/ops/tilelang/README.md`, and place
  single-card accuracy tests under
  `tests/e2e/nightly/single_node/ops/tilelang/test_<operator>.py`, outside the
  shared `singlecard_ops/` suite. Check module-level `HAS_TILELANG` and
  `is_950()` skip guards and lazy `tilelang` imports. Include CPU unit tests
  under `tests/ut/model_executor/warmup/` when applicable.
  Record missing runtime evidence in the review summary.
