# L2 ReplaySSM Review Checklist

Apply this checklist to ReplaySSM and RecoverSSM operators, their integration,
and changes to speculative Verify, state Commit, or their warmup and dispatch.
Treat the PR's implementation as an unproven proposal. Start with the necessary
behavior in the base and its production caller.

## 1. Establish the baseline

- `L2-replay-ssm#pinned-upstream` [Default: SHOULD-FIX]: Inspect the reviewed
  revision, any companion operator revision, and the vLLM revision selected by
  the runtime or pinned CI dependency. Trace the active caller and state
  contract from speculative Verify to grouped Commit and the next decode step.

- `L2-replay-ssm#change-scope` [Default: SHOULD-FIX]: Confirm the requested
  behavior and review scope. Identify the base production entry point,
  reachable trigger, participating components, and first observable effect.
  Attribute each finding to its owning operator or integration PR in a stack.

- `L2-replay-ssm#reuse-operator-interface` [Default: SHOULD-FIX]: Compare the
  pinned upstream caller and compatible Ascend operator paths. Trace model
  forward, metadata construction, state commit, worker setup, and warmup.
  Verify common input, output, and state semantics and preserve upstream group
  scheduling. Reuse the existing entry point when it satisfies the contract.

## 2. Judge the smallest correct change

Use the baseline to decide whether the proposed mechanism is needed before
checking its individual branches and state. Verify the smallest viable change
through the actual caller on each affected path.

- `L2-replay-ssm#operator-ownership` [Default: MUST-FIX]: Require removal of
  backend selection, fallback, layout adaptation, and backend-specific setup
  from callers. Reject caller ownership of kernel instances, caches, or
  dispatch callbacks, including indirect ownership through context or
  descriptors. Follow reads and writes through setup, warmup, Verify, and
  grouped Commit. Keep kernel selection, caching, and lifetime in the operator.
- `L2-replay-ssm#oversized-conditional` [Default: MUST-FIX]: Require removal of
  each oversized conditional that bundles separate decisions or obscures what
  it protects. Identify every such conditional separately, including predicates
  nested in helpers or compound assignments and returns. Trace each predicate
  to its owner, reachable input, and first failure it prevents.
  Reject attempts to split an oversized `if` into smaller `if` statements, early
  returns, or helpers that still implement the same bundled decision. Trace the
  predicates together even on the first review. Keep the finding open until the
  bundled decision is removed. Preserve independent guards that prevent distinct
  reachable failures at their owning boundaries.
- `L2-replay-ssm#configuration-specific-optimization` [Default: MUST-FIX]:
  Require removal of fast paths tailored to a single configuration value, input
  shape, or benchmark workload. Trace dispatch to its owner and check neighboring
  supported inputs. Use the existing path or a parameterized implementation that
  covers the supported range. Keep guards required for correctness or kernel
  compatibility. Require matched measurements across representative supported
  inputs before using performance to select an algorithm.
- `L2-replay-ssm#redundant-validation` [Default: MUST-FIX]: Remove duplicate
  predicates, equivalent branches, and per-step checks of established
  guarantees. Validate stable invariants at their owning boundary. Keep
  necessary dynamic guards with their short-circuit ordering and fallback.
  Distinguish stable geometry, live offsets and strides, and performance
  thresholds. Require a separate reachable failure for every retained check.
- `L2-replay-ssm#state-contract` [Default: MUST-FIX]: Trace accepted prefixes,
  zero acceptance, rejected tails, exact block boundaries, request remapping,
  and page reuse as applicable. Verify address, dtype, stride, ownership,
  lifetime, and which state must remain local during disaggregated execution.
- `L2-replay-ssm#algorithm-selection` [Default: MUST-FIX]: Trace the selection
  at the owning operator and distinguish configured speculative length from
  the live Verify window. Flag a proven violation of correctness or supported
  fallback. Treat unsupported performance thresholds as a request for
  evidence and avoid inferring a performance defect from source alone.
- `L2-replay-ssm#added-complexity` [Default: SHOULD-FIX]: Trace graph pools,
  buckets, memory reservations, and lifecycle hooks to the operation they
  change. Require the measured bottleneck and compare with the simplest viable
  fix under identical inputs. Review active warmup registration, final KV
  strides, cache reuse, and serving-time JIT. Request removal when the source
  or measurements show that the mechanism duplicates an existing path or
  adds no independently demonstrated benefit after the root cause is fixed.
- `L2-replay-ssm#terminology` [Default: SHOULD-FIX]: Use established upstream
  names for the algorithm, including `chunked verify` when the verified
  computation is chunked. Keep algorithm names, hardware execution, and backend
  implementation terminology distinct throughout code, tests, and documents.

## 3. Check the PR description, evidence, and regression coverage

- `L2-replay-ssm#performance-evidence` [Default: SHOULD-FIX]: Check that any
  recurrent versus chunked Verify comparison uses matched hardware, precision,
  topology, warmup, and live input lengths. Require a sweep around any proposed
  crossover. For a dispatch stall, check the host and device evidence for
  participating groups, launches per Commit, synchronization, and JIT. Record
  missing runtime measurements as coverage gaps and keep conclusions scoped to
  the tested workload and revisions.
- `L2-replay-ssm#test-reuse` [Default: SHOULD-FIX]: Inspect existing test cases,
  fixtures, and helpers first and extend the closest existing test. Require a
  distinct observable failure per retained case across unit, operator, and
  nightly coverage, counting parameterized variants individually. Flag
  private-wiring assertions, duplicate guarantees, and parameter combinations
  with equivalent behavior. Verify that CI selects the affected execution path.

## 4. Report and follow up

Sort findings by severity and anchor each issue to the relevant diff line. Give
separate findings for separate oversized conditionals. State the reachable
trigger, observable impact, rule ID, and smallest correction. Verify previous
findings against the current head. Summarize upstream alignment, comparable
Ascend paths, correctness coverage, and what was actually measured.
