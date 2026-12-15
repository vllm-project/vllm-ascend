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
  Follow normal sampling and dummy execution from the runner through draft
  proposal, attention and sampling. Inspect parent calls for skipped checks
  or reconstructed arguments. Check draft configuration after validation,
  isolation from nested target state and restoration on failure. Verify each
  supported vLLM revision. Prefer direct calls or a proven version split via
  `vllm_version_is`. Flag broad import catches and probes hiding broken APIs.

## 2. Judge the smallest correct change

- `L2-speculative-decoding#minimal-change` [Default: SHOULD-FIX]: Apply the same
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

- `L2-speculative-decoding#unnecessary-mechanism` [Default: MUST-FIX]: Require
  removal of a duplicate proposal, input preparation, capture, verification,
  or sampling path when the existing owner can implement the required behavior.
- `L2-speculative-decoding#cross-layer-ownership` [Default: MUST-FIX]: Require
  removal of caller logic that reads or mutates private state or reimplements
  another component's policy. Pay particular attention to eligibility shortcuts
  that reconstruct sampler or verifier policy from flags, processor lists, or
  per-request state. Use the owning interface when its contract is sufficient.
  Run the normal path when the contract does not establish eligibility.
- `L2-speculative-decoding#target-kv-reuse` [Default: MUST-FIX]: Keep logical
  query preparation in the speculator. The reuse adapter binds target layers,
  validates storage and maintains Top-K snapshots and index updates. Reject
  callbacks that return these decisions to the speculator. Trace BF16/C8 page
  tables, packing, index buffers and temporary causal draft KV through the
  attention backend and metadata builder. Verify replay preserves target
  history. Charge mirror bytes per physical block and fixed scratch once.
  Check explicit budgets and block overrides. Identify the missing planner
  capability before adding worker hooks. Keep weight mapping, model math and
  kernel launches in their owning modules.
- `L2-speculative-decoding#oversized-conditional` [Default: MUST-FIX]: Require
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
  Trace embedding, LM head and expert groups separately, including partial
  vocabulary sharing. Inspect how `dp_sync_state` was produced. Distinguish
  exchanged metadata, replicated local values, a group-wide skip and a local
  zero-work return. Trace an uneven batch through dummy inputs, masks and
  output slicing. Bound target reads by live rows and derive draft token counts
  from query width. Check existing runner and sampling mixins before proposing
  more synchronization or padding. Treat extraction alone as a suggestion.
- `L2-speculative-decoding#graph-stream` [Default: SHOULD-FIX]: Prefer upstream
  pools and streams. For private pools, identify the live tensor, replay order
  and conflicting write. For a stream override, locate the divergence from
  the capture stream. Check bucket selection, eager fallback and restoration
  after exceptions. Request a reproducer for an unverified hazard.

## 3. Check the PR description, evidence, and regression coverage

Trace the same supported input through base and head, including skip and no-op
paths. Prefer an existing production-path test that fails on base and passes on
head. Require a distinct observable failure for each additional case. Check
claims about compiler or runtime behavior against a focused reproducer and its
compiled output or runtime result. Limit microbenchmark conclusions to the
measured operation. Distinguish source inspection, reported results and
independent runs. State what evidence would verify each proposed correction.

- `L2-speculative-decoding#reproducible-evidence` [Default: SHOULD-FIX]: Match the
  stated symptom, launch and test commands, and base/head claims to the
  reviewed revisions and changed path. For serving or performance claims,
  check the reported output agreement, draft acceptance, and relevant latency
  or throughput from a matched workload. Record missing execution or hardware
  evidence as a coverage gap. Check prior findings against the current head.
- `L2-speculative-decoding#regression-assertion` [Default: SHOULD-FIX]: Start
  with existing unit tests, fixtures, and helpers. Extend the closest test
  before requesting a new one. Use exactly one unit test per critical
  feature and one end-to-end case per new kernel across PR and nightly suites
  combined. Report counts by feature and kernel across moves and renames.
  Count parameterized variants and subtests separately. Preserve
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
