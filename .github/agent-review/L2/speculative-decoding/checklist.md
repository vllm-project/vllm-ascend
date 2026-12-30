# L2 Speculative Decoding Review Checklist

Review draft proposal, target verification, rejection sampling and their state.
The [shared review workflow](../speculative-decoding-common/checklist.md)
is mandatory. Apply the checks below at the relevant steps of that workflow.

## Upstream adapters

- `L2-speculative-decoding#pinned-upstream` [Default: SHOULD-FIX]: Confirm the
  revision in `.github/vllm-main-verified.commit` and the version used by the
  affected runtime. Trace the active upstream caller and implementation for the
  relevant configuration. Record which contract was verified and identify
  any version-dependent behavior that remains unverified. Cite the upstream
  guarantee or missing extension point.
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

## Proposal, verification and target KV reuse

- `L2-speculative-decoding#unnecessary-mechanism` [Default: MUST-FIX]: Require
  removal of a duplicate proposal, input preparation, capture, verification,
  or sampling path when the existing owner can implement the required behavior.
- `L2-speculative-decoding#cross-layer-ownership` [Default: MUST-FIX]: Remove
  eligibility shortcuts that reconstruct sampler or verifier policy from
  flags, processor lists or per-request state. Check the runner's existing
  sampling contract.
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

## Distributed execution and graph capture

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
  Distinguish demonstrated failures from unverified distributed execution risks.
- `L2-speculative-decoding#graph-stream` [Default: SHOULD-FIX]: Prefer upstream
  pools and streams. For private pools, identify the live tensor, replay order
  and conflicting write. For a stream override, locate the divergence from
  the capture stream. Check bucket selection, eager fallback and restoration
  after exceptions. Request a reproducer for an unverified hazard.

## Serving evidence and test budgets

- `L2-speculative-decoding#reproducible-evidence` [Default: SHOULD-FIX]: Match the
  stated symptom, launch and test commands, and base/head claims to the
  reviewed revisions and changed path. For serving or performance claims,
  check the reported output agreement, draft acceptance, and relevant latency
  or throughput from a matched workload. Record missing execution or hardware
  evidence as a coverage gap. Check prior findings against the current head.
- `L2-speculative-decoding#regression-assertion` [Default: SHOULD-FIX]:
  Use exactly one unit test per critical feature and one end-to-end case per
  new kernel across PR and nightly suites combined. Report coverage by feature
  and kernel, including moved and renamed tests. Assert observable behavior
  through the production path. Keep internal contracts in focused unit or operator
  tests. Use serving results, acceptance or performance for end-to-end checks.
- `L2-speculative-decoding#ci-selection` [Default: SHOULD-FIX]: Trace workflow
  selection, configuration, and skips for the affected modes. Record whether the
  applicable PR or nightly job selects the test and which results were verified.
