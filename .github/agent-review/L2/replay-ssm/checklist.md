# L2 ReplaySSM Review Checklist

Review ReplaySSM and RecoverSSM operators, integration, warmup and dispatch.
Apply the `code-change-principles` checklist alongside these domain checks.

## 1. Establish the baseline

- `L2-replay-ssm#pinned-upstream` [Default: SHOULD-FIX]: Inspect the reviewed
  revision, any companion operator revision, and the vLLM revision selected by
  the runtime or pinned CI dependency. Trace the active caller and state
  contract from speculative Verify to grouped Commit and the next decode step.
- `L2-replay-ssm#reuse-operator-interface` [Default: SHOULD-FIX]: Compare the
  pinned upstream caller and compatible Ascend operator paths. Trace model
  forward, metadata construction, state commit, worker setup, and warmup.
  Verify common input, output, and state semantics and preserve upstream group
  scheduling. Reuse the existing entry point when it satisfies the contract.
  Trace each changed condition to the actual kernel launch. Check imports,
  arguments and fallback through each backend before recommending a shared
  entry point. Identify sketches that cover only the caller.

## 2. Judge the smallest correct change

- `L2-replay-ssm#operator-ownership` [Default: MUST-FIX]: Require removal of
  backend selection, fallback, layout adaptation, and backend-specific setup
  from callers. Reject caller ownership of kernel instances, caches, or
  dispatch callbacks, including indirect ownership through context or
  descriptors. Follow reads and writes through setup, warmup, Verify, and
  grouped Commit. Keep kernel selection, caching, and lifetime in the operator.
  Trace layer attributes, context lookups and forwarded callbacks. Reject
  callers inferring a backend from provider type, flags or workspace presence
  to select QKV strides, output buffers or warmup. Allow workspace data when
  the algorithm consumes its contents. Cite the offending reads and writes.
- `L2-replay-ssm#state-contract` [Default: MUST-FIX]: Trace accepted prefixes,
  zero acceptance, rejected tails, exact block boundaries, request remapping,
  and page reuse as applicable. Verify address, dtype, stride, ownership,
  lifetime, and which state must remain local during disaggregated execution.
  Check transfer descriptors against convolution state, checkpoints and replay
  buffers. Select tests for affected behavior without imposing a full matrix.
  Separate fixed geometry from live offsets, strides and performance thresholds.
- `L2-replay-ssm#algorithm-selection` [Default: MUST-FIX]: Trace the selection
  at the owning operator and distinguish configured speculative length from
  the live Verify window. Flag a proven violation of correctness or supported
  fallback. Separate feature enablement, legal kernel inputs and measured
  performance. Require direct evidence for new thresholds. Deployment stage,
  a flag, a layout constraint, another model's threshold or one measurement
  cannot justify them. Describe missing evidence without claiming a slowdown.
- `L2-replay-ssm#added-complexity` [Default: MUST-FIX]: Trace graph pools,
  buckets, memory reservations, and lifecycle hooks to the operation they
  change. Require the measured bottleneck and compare with the simplest viable
  fix under identical inputs. Review active warmup registration, final KV
  strides, cache reuse, and serving-time JIT. Request removal when the source
  or measurements show that the mechanism duplicates an existing path or
  adds no independently demonstrated benefit after the root cause is fixed.
  Quantify the cost in memory, startup time and synchronization. Verify reuse
  of warmed keys and instances. Require separate justification for retained
  machinery even when aggregate throughput improves or CI passes.
- `L2-replay-ssm#terminology` [Default: MUST-FIX]: Use established upstream
  names for the algorithm, including `chunked verify` when the verified
  computation is chunked. Keep algorithm names, hardware execution, and backend
  implementation terminology distinct throughout code, tests, and documents.
  Check predicates, configuration, benchmarks and logs for aliases. Require
  a verifiable semantic difference for each new term.

## 3. Check the PR description, evidence, and regression coverage

- `L2-replay-ssm#performance-evidence` [Default: SHOULD-FIX]: Check that any
  recurrent versus chunked Verify comparison uses matched hardware, precision,
  topology, warmup, and live input lengths. Require a sweep around any proposed
  crossover, including short windows. Vary per-rank batch size and local head
  count where relevant. Compare the algorithms directly. A disabled-feature
  baseline measures the whole feature. Report numerical parity, warm latency,
  throughput, time per output token, tail latency, unsupported shapes and
  the tested range if no crossover appears. For a dispatch stall, follow a
  slow step from forward and sampling through accepted lengths to Commit.
  Count participating groups, calls per group and launches per call. Reconcile
  host dispatch, device execution, idle gaps, synchronization and startup
  versus serving JIT counts with the measured end-to-end regression. Record
  missing runtime measurements as coverage gaps and keep conclusions scoped to
  the tested workload and revisions.
- `L2-replay-ssm#test-reuse` [Default: MUST-FIX]: Require a distinct observable
  failure per retained case across unit, operator and nightly coverage.
  Flag private-wiring assertions, duplicate guarantees and parameter
  combinations with equivalent behavior. Exercise actual selection boundaries.

## 4. Report and follow up

Attribute each finding to the operator or integration PR that owns the change.
Cite the responsible revision, affected state, measured range and any missing
runtime evidence.
