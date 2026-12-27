# L2 Shared Speculative Decoding Review Workflow

Use this workflow once per review, including changes that span multiple domains.
At each step, apply the relevant checks from all matching domain checklists.
Combine their findings into one report.

## 1. Establish the baseline

- `L2-speculative-decoding-common#baseline` [Default: SHOULD-FIX]: Treat the patch
  as an unproven proposal. Confirm the requested scope, base, head and pinned
  upstream revision. Derive the expected behavior from the base production
  caller and first affected consumer. Compare the pinned implementation and
  equivalent Ascend paths. Flag unrelated changes separately.

## 2. Judge the smallest correct change

- `L2-speculative-decoding-common#minimal-change` [Default: SHOULD-FIX]: Apply the same
  checks to the patch and each suggested fix. First ask whether the whole
  mechanism can be removed. Prefer the pinned upstream implementation, then
  a compatible Ascend helper. Verify width, signedness and per-item semantics
  at the consumer. Keep backend conversions there. Preserve names, signatures
  and defaults unless the requested behavior requires a contract change.
  For each caller, find the narrowest point where the owner has the required
  guarantees. Put work that depends on a successful mutation on its success
  path. Check temporary contexts, aliases and remaining consumers before
  moving work or releasing state. Share code only across compatible lifecycles.
  Require a reachable failure to justify each added guard, fallback, allowlist,
  field, helper or forwarded argument.
- `L2-speculative-decoding-common#ownership` [Default: MUST-FIX]: Keep dispatch,
  eligibility and state with their owner. Remove callers' dependencies on
  private state or duplicated policy. Use the existing interface when it
  establishes eligibility and the normal path otherwise.
- `L2-speculative-decoding-common#oversized-conditional` [Default: MUST-FIX]: Require
  removal of every oversized conditional that bundles separate decisions or
  obscures what its predicates protect. Identify each one separately, including
  nested branches and compound expressions in helpers, assignments, or return
  values. For each predicate, trace the owner, reachable input, and first
  failure it prevents.
  Reject attempts to split an oversized `if` into smaller `if` statements, early
  returns, or helpers that still implement the same bundled decision. Trace the
  predicates together even on the first review. Expand chained comparisons,
  inverted returns and Boolean flags across files and layers. On re-review,
  account for each previous predicate. Identify its new location, removal or
  verified guarantee from the owner. Check both ends of forwarded flags for
  duplication. Cite surviving restrictions and keep the finding open until
  the bundled decision is removed. Preserve independent guards that prevent
  distinct reachable failures at their owning boundaries.
- `L2-speculative-decoding-common#configuration-specific-optimization` [Default: MUST-FIX]:
  Require removal of fast paths tailored to a single configuration value, input
  shape, or benchmark workload. Trace dispatch to its owner and check neighboring
  supported inputs. Use the existing path or a parameterized implementation that
  covers the supported range. Keep guards required for correctness or kernel
  compatibility. Require matched measurements across representative supported
  inputs before using performance to select an algorithm.
- `L2-speculative-decoding-common#redundant-validation` [Default: MUST-FIX]: Remove a
  guard, fallback, allowlist, field, helper, or forwarded argument when the
  caller already establishes the guarantee or the addition prevents no
  reachable failure. Keep necessary checks at the owning boundary. Trace skip
  and fallback paths and preserve required ordering and restoration on error.
  Remove equivalent branches and repeated validation of stable invariants.
  Keep live checks that protect distinct failure modes.

## 3. Check the PR description, evidence, and regression coverage

- `L2-speculative-decoding-common#validation` [Default: SHOULD-FIX]: Match claims to
  the reviewed revisions. Trace the same supported input through base and
  head, including skip and no-op paths. Check compiler and runtime claims
  against a focused reproducer and compiled output or runtime evidence.
  Limit microbenchmark conclusions to the measured operation.
- `L2-speculative-decoding-common#test-reuse` [Default: SHOULD-FIX]: Inspect existing
  tests, fixtures and helpers first. Extend the nearest production-path test
  before adding one. Prefer a case that fails on base and passes on head.
  Require a distinct observable failure for each case. Count parameterized
  variants and subtests separately and preserve unrelated coverage. Verify
  actual CI selection and skips for affected paths.

## 4. Report and follow up

Order findings by severity. Anchor each issue to its changed line, including
each oversized conditional separately. Give the trigger, observable impact,
rule ID, smallest correction and evidence needed to verify it. Recheck earlier
findings on the current head. Summarize upstream alignment, comparable Ascend
paths and E2E or nightly coverage. Distinguish source inspection, reported
results and independent runs.
