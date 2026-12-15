# L2 Speculative Decoding Review Checklist

Apply this checklist when a change affects draft proposal, target verification,
rejection sampling, or the execution and state they depend on. Treat the PR's
implementation as an unproven proposal. Derive the necessary behavior from the
base and its production caller before evaluating the proposed changes.

## 1. Establish the baseline

- `L2-speculative-decoding#pinned-upstream` [Default: SHOULD-FIX]: Confirm the
  revision in `.github/vllm-main-verified.commit` and the version used by the
  affected runtime. Trace the active upstream caller and implementation for the
  relevant configuration. Record which contract was verified and identify
  any version-dependent behavior that remains unverified.

- `L2-speculative-decoding#change-scope` [Default: SHOULD-FIX]: Read the PR goal
  and requested review scope. Reconstruct the problem from the Ascend base
  entry point. Identify the reachable trigger, affected caller, execution
  context, and first observable result. Group the changed code by behavior and
  flag unrelated changes that belong in a separate PR.

- `L2-speculative-decoding#upstream-hook-reuse` [Default: SHOULD-FIX]: Trace the
  pinned upstream hook and the equivalent Ascend path. Compare their inputs,
  outputs, model role, execution mode, and call order. Reuse a compatible hook
  directly and remove superseded local copies. Check the method resolution
  order and preserve existing initialization and validation. For split flows,
  identify the precise operation that requires an Ascend adaptation.

## 2. Judge the smallest correct change

Use the baseline to decide whether the proposed mechanism is needed before
checking its individual branches and state. Verify the smallest viable change
through the actual caller on each affected path.

- `L2-speculative-decoding#unnecessary-mechanism` [Default: MUST-FIX]: Require
  removal of a duplicate proposal, input preparation, capture, verification,
  or sampling path when the existing owner can implement the required behavior.
  Locate the narrowest existing point that already has the required guarantees.
  Check the actual caller and which consumers still use shared state before
  moving work across a context boundary.
- `L2-speculative-decoding#cross-layer-ownership` [Default: MUST-FIX]: Require
  removal of caller logic that reads or mutates private state or reimplements
  another component's policy. Pay particular attention to eligibility shortcuts
  that reconstruct sampler or verifier policy from flags, processor lists, or
  per-request state. Use the owning interface when its contract is sufficient.
  Run the normal path when the contract does not establish eligibility.
- `L2-speculative-decoding#oversized-conditional` [Default: MUST-FIX]: Require
  removal of every oversized conditional that bundles separate decisions or
  obscures what its predicates protect. Identify each one separately, including
  nested branches and compound expressions in helpers, assignments, or return
  values. For each predicate, trace the owner, reachable input, and first
  failure it prevents.
  Reject attempts to split an oversized `if` into smaller `if` statements, early
  returns, or helpers that still implement the same bundled decision. Trace the
  predicates together even on the first review. Keep the finding open until the
  bundled decision is removed. Preserve independent guards that prevent distinct
  reachable failures at their owning boundaries.
- `L2-speculative-decoding#configuration-specific-optimization` [Default: MUST-FIX]:
  Require removal of fast paths tailored to a single configuration value, input
  shape, or benchmark workload. Trace dispatch to its owner and check neighboring
  supported inputs. Use the existing path or a parameterized implementation that
  covers the supported range. Keep guards required for correctness or kernel
  compatibility. Require matched measurements across representative supported
  inputs before using performance to select an algorithm.
- `L2-speculative-decoding#redundant-validation` [Default: MUST-FIX]: Remove a
  guard, fallback, allowlist, field, helper, or forwarded argument when the
  caller already establishes the guarantee or the addition prevents no
  reachable failure. Keep necessary checks at the owning boundary. Trace skip
  and fallback paths and preserve required ordering and restoration on error.
- `L2-speculative-decoding#dispatch-eligibility` [Default: MUST-FIX]: Compare the
  actual base and head paths for affected dispatch and supported modes. Follow
  the real collective participants and ordering, including idle ranks. Check
  live request rows, replay buffer ownership, and metadata refresh. Report a
  supported path whose dispatch or execution contract the change breaks.

## 3. Check the PR description, evidence, and regression coverage

- `L2-speculative-decoding#reproducible-evidence` [Default: SHOULD-FIX]: Match the
  stated symptom, launch and test commands, and base/head claims to the
  reviewed revisions and changed path. For serving or performance claims,
  check the reported output agreement, draft acceptance, and relevant latency
  or throughput from a matched workload. Record missing execution or hardware
  evidence as a coverage gap. Check prior findings against the current head.
- `L2-speculative-decoding#regression-assertion` [Default: SHOULD-FIX]: Start
  with existing unit tests, fixtures, and helpers. Extend the closest test
  before requesting a new one. Use one representative unit test per critical
  feature and one end-to-end case per new kernel across PR and nightly suites
  combined. Count parameterized variants and subtests separately. Preserve
  unrelated existing coverage. Assert the observable regression through the
  production path and keep internal contracts in focused unit or operator
  tests. Use serving results, acceptance, or performance for end-to-end checks.
- `L2-speculative-decoding#ci-selection` [Default: SHOULD-FIX]: Trace workflow
  selection, configuration, and skips for the affected modes. Record whether the
  applicable PR or nightly job selects the test and which results were verified.

## 4. Report and follow up

Report findings from highest to lowest severity. Anchor each issue to its
changed line, with a distinct finding for each oversized conditional. Include
the reachable trigger, observable impact, rule ID, and smallest correction.
Record description or evidence issues in the appropriate PR discussion. Summarize
pinned vLLM alignment, comparable Ascend paths, and verified E2E or nightly
coverage. Distinguish source findings, author reports, and unverified results.
