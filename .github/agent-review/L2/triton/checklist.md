# Triton Operator Review Checklist

Use the [Triton operator contribution guide](../../../../docs/source/developer_guide/contribution/triton_operators.md)
when reviewing kernels, their public wrappers, callers and tests. Trace each
finding to a changed line and a concrete input or execution path.
For changes under `tests/ut/ops/`, apply these rules only to tests that
exercise a Triton operator or its callers.

- `L2-triton#dispatch-contract` [Default: MUST-FIX]: When a PR optimizes an existing kernel, prefer
  a direct replacement across its supported inputs. If the PR adds a branch
  to retain the old kernel for some inputs, ask what prevents one implementation
  from serving both paths. If benchmarks show a regression on part of the
  workload, ask the author to explain its cause and generalize the optimization.
  To justify keeping both kernels, look for a concrete constraint or experiments
  showing why a single implementation cannot reasonably cover both cases. Then
  check that the routing predicate matches that constraint and that the evidence
  covers representative inputs on both sides of the boundary.

  Follow each changed dispatch branch into its
  wrapper. For a valid input outside the fast path's supported dtype, shape or
  layout, verify the documented fallback can consume the same input. Check
  optional arguments, output allocation and mutations against the caller.
  For a fused replacement, distinguish the caller's algorithm choice from
  implementation eligibility and trace which existing implementation still runs.
- `L2-triton#indexing` [Default: MUST-FIX]: Trace program IDs, tile indices and masks to each
  load and store. Check tails, padding, sentinels and empty inputs where
  supported. Verify stride units and the integer width of offset products
  before pointer addition. If independent buffers share a grid sized by their
  maximum length, derive the elements covered per program and verify each
  mask when either buffer is longer.
- `L2-triton#write-ownership` [Default: MUST-FIX]: For in-place or cache updates, identify which
  program owns each destination and which readers need its previous value.
  Check for overlapping stores, clobbered history or writes to padded slots
  under the declared input and stream contract.
- `L2-triton#numerics` [Default: MUST-FIX]: Compare reductions, casts and rounding points with
  the reference for the changed path. For a data-movement output, check exact
  values. For fused arithmetic, distinguish tests against an independent
  reference from tests comparing two modes that share the same computation.
- `L2-triton#specialization` [Default: SHOULD-FIX]: Trace changing token counts, strides, optional
  pointers and launch options into the JIT signature. Identify which concrete
  inputs can create distinct variants. Compare that analysis with reported
  compilation counts during startup and serving. Where warmup is used, compare its
  registered variants and wrapper calls with those used at runtime.
- `L2-triton#performance-evidence` [Default: SHOULD-FIX]: Match each speedup claim to its baseline,
  shapes, device and timing scope. Inspect the grid for the claimed workload
  (for example, a token-only grid at single-token decode). Record missing
  measurements in the review summary. A small grid or a possible compiler
  optimization alone does not establish a regression.
- `L2-triton#delivery-evidence` [Default: SHOULD-FIX]: For an operator contribution, use the guide
  to check the operator document, production integration and tests. Within
  each test suite, keep one file per operator, named `test_<operator>.py`
  after the operator it exercises. When adding cases, extend that file.
  Use test functions or parameters for scenarios such as tile sizing and tails.
  Map the supported contract to representative test cases, including boundaries
  and fallbacks. Identify the path each test exercises and what it asserts. Keep
  CPU-runnable unit tests for host-side behavior such as dispatch and argument
  handling. When an NPU end-to-end test exercises the same case and checks the
  same behavior, trim duplicate CPU cases while retaining distinct assertions
  and coverage of the supported range. A model smoke test that never checks
  the operator's result cannot replace a focused accuracy assertion.
  Identify the devices actually validated. Check the reported operator and
  model accuracy and performance against their respective baselines.
  Record missing runtime evidence in the summary, identifying the device,
  path or comparison still unverified.
