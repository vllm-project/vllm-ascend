# L2 Reinforcement Learning (RL) Checklist

Apply each rule only when the change reaches the corresponding rollout path.
For shared workers, attention or MoE code, identify the active configuration
and caller first. Use `docs/source/user_guide/feature_guide/rl.md` for the
supported workflows and the pinned vLLM source for inherited behavior.

## Common engineering quality

Check the applicable `AGENTS.md` and contribution guidelines. Use
`L1#release-note` and the release-note checklist for fragment decisions.
Ground each finding in a changed line, a reachable trigger and its impact.
Keep optional simplifications separate from confirmed defects.

- `L2-rl#pr-scope` [Default: SHOULD-FIX]: Map each change to the stated
  rollout goal. Identify independent fixes, features, optimizations or
  refactors that can ship separately. Split independent prerequisites
  and document the dependency. Keep a trainer, worker and test change
  together when all three implement the same transfer contract.
- `L2-rl#upstream-reuse` [Default: SHOULD-FIX]: Compare new overrides with
  the target branch's pinned vLLM transfer, sleep or replay hooks. Flag
  duplicated lifecycle logic when an existing hook preserves call order,
  ownership and error handling. Identify the exact hook. Keep adaptations
  needed for NPU semantics or a supported version missing that hook.
  When upstream main already provides a missing hook, look for an inline
  `TODO` identifying the limitation, verified upstream PR and commit or
  version, and removal condition. Check the pins for all supported target
  branches before recommending removal.
- `L2-rl#workaround` [Default: SHOULD-FIX]: Revisit the original failure
  path. Flag a claimed fix that only forces a fallback, skips an update
  or swallows an error. For a necessary temporary workaround, look for a
  separate PR tracking the underlying issue, rationale, affected modes,
  behavior and performance costs, and a removal condition. Allow explicit
  rejection of an unsupported configuration.
- `L2-rl#shared-responsibility` [Default: SHOULD-FIX]: Before adding a
  module, trace its callers and check existing loaders and adapters.
  Flag shared transfer logic copied into model files or a second model
  forced to import the first model's adapter. Use a role-based module name
  for shared code and keep model-specific behavior local. Require concrete
  callers before proposing a new abstraction.
- `L2-rl#targeted-change` [Default: SHOULD-FIX]: For a fix targeting one
  weight or layer, compare exact lookup with any new scan, regex or fuzzy
  match. Show which other names match or how often redundant work repeats.
  Check whether wrappers or defensive branches duplicate an existing
  guarantee. Preserve necessary small loops and compatibility guards.
- `L2-rl#lifecycle-comments` [Default: NIT]: Check changed comments and
  PR claims against actual ownership, stream ordering and reload behavior.
  Flag stale guidance that would lead a caller to reuse a buffer too soon
  or skip a required step. Keep explanations of non-obvious constraints
  and avoid findings based on wording alone.
- `L2-rl#feature-scope` [Default: MUST-FIX]: Follow `rl_config.enabled` and
  each changed option from its default to worker initialization and dispatch.
  Check independent switches such as routed-expert capture separately.
  Report a fallback that silently disables a supported feature or a workaround
  for one model or parameter that changes another caller's results.

## Weight updates

- `L2-rl#transfer-contract` [Default: MUST-FIX]: Match trainer metadata to
  worker loads by name, shape, dtype and shard. For IPC, check that each
  worker imports the handle for its physical device. For HCCL, compare
  source rank, collective order and payload size on all participating ranks.
  For sparse updates, verify that untouched entries retain their prior values.
- `L2-rl#packed-lifetime` [Default: MUST-FIX]: Follow each packed chunk
  through offset calculation, unpacking and the last asynchronous reader.
  Check the final partial chunk and buffer reuse across streams and rounds.
  Flag a view retained after its slot is overwritten or an IPC handle
  released before the consumer finishes, including on failure.
- `L2-rl#update-visibility` [Default: MUST-FIX]: Trace start, load and finish
  through the next forward pass. Check which target or draft parameters
  and derived scales are refreshed. For direct reload, verify that captured
  graphs still read the updated storage. Flag success after a partial load
  or a retry that consumes stale state from a failed round.

## Pause, sleep and wake-up

- `L2-rl#pause-boundary` [Default: MUST-FIX]: Trace in-flight requests
  across pause, update and resume. Check that wait drains and abort cancels
  before a caller relies on a clean weight boundary. Keep mode deliberately
  preserves requests and can span weight versions. Flag a caller that relies
  on cache clearing in `keep` mode to isolate versions.
- `L2-rl#sleep-ownership` [Default: MUST-FIX]: For level 1, check that
  offloaded weights survive wake-up. For level 2, trace discarded storage
  to its reload before use. Check mixed allocations and non-parameter
  buffers that reload does not rewrite. A KV-only discard must leave live
  weights intact.
- `L2-rl#staged-wake` [Default: MUST-FIX]: Follow tags through a full wake
  and a weights-only wake followed by a KV-cache wake. Check outstanding
  work and KV registrations before freeing memory. With extra cleanup,
  restore communicators before use and recapture graphs only after the
  required pools return. Check a second cycle and partial teardown failures
  for stale registrations or lost pending work.

## Rollout consistency and replay

- `L2-rl#batch-invariance` [Default: MUST-FIX]: With batch invariance
  enabled, trace the same request alone and in a reordered or padded batch.
  Check kernel selection, reduction order and collective settings at shape
  thresholds. Identify a supported shape that bypasses the invariant path
  or lets padding or another request affect the result.
- `L2-rl#training-consistency` [Default: MUST-FIX]: For changes to training
  consistency, check FA3 eligibility independently of batch invariance.
  Trace sequence boundaries, causal masks and positions through mixed
  prefill and decode. Report a supported request that takes an incompatible
  backend or attends to the wrong tokens.
- `L2-rl#routing-replay` [Default: MUST-FIX]: Trace top-k expert IDs from
  the active router through capture to the correct request, layer and token.
  Account for TP sharding and per-shard padding when selecting local DP rows.
  Check uneven rank counts and fused paths that can bypass capture. For
  ordinary non-streaming generation, the final sampled token has no forward
  pass and therefore no routing row.
- `L2-rl#sampling-mask` [Default: MUST-FIX]: Match each returned sampling
  mask to the retained token IDs after the active filters and to the
  processed logprob for that step. Flag a support set that includes padding,
  drops the sampled token or comes from a different request.
- `L2-rl#trace-replay` [Default: MUST-FIX]: Follow request indices and
  decode positions through batch reordering and trace exhaustion. A forced
  token must carry its own logprob from the model distribution. Check that
  neighboring requests without a trace keep normal sampling behavior.

## Regression coverage and performance

- `L2-rl#test-scope` [Default: SHOULD-FIX]: Identify the production trigger
  and distinct regression each case catches. Cite the pinned upstream test
  and matching execution path before suggesting removal. Retain Ascend
  wiring, compatibility and NPU checks. Flag shared tests hidden by a
  model-specific dependency, `importorskip` or autouse fixture. Consolidate
  redundant model loads and device configurations only when coverage is
  equivalent. Keep consecutive lifecycle steps in one scenario.
- `L2-rl#regression-signal` [Default: SHOULD-FIX]: Flag an update test that
  would pass if loading were a no-op, such as replaying identical weights
  and checking only RPC success. Look for distinct updates and subsequent
  inference against a reference. For batch invariance, align tokens and
  per-step logprobs by request. For routing, use known expert IDs to detect
  row permutations that shape checks miss.
- `L2-rl#shared-path-cost` [Default: SHOULD-FIX]: Trace new synchronization,
  copies, collectives or allocations to their frequency on existing paths.
  Flag demonstrably redundant work, such as a per-parameter barrier already
  covered by the same stream dependency. Exclude work confined to a new
  opt-in path from claims about existing workloads.

## Author self-check and runtime evidence

These checks guide human review. Distinguish source inspection, author
reports and CI results. Record missing runtime evidence in `runtime_gaps`.
Missing measurements alone do not establish a defect or a slowdown.

- **Author review.** For AI-assisted changes, review each diff and explain
  its purpose, affected callers, shared state and defaults. Remove unrelated
  edits and unnecessary abstractions. Keep useful design rationale and
  update stale comments and PR descriptions. A passing test cannot establish
  that the author understands the change.
- **WeightTransfer behavior changes.** Before merge, check the PR description
  or comments for local model runs covering supported IPC and HCCL paths
  with and without packing. Explain unsupported combinations and identify
  untested ones. Record the commit, software versions, NPU, model, parallelism,
  commands and results or logs. Use distinguishable weights across rounds
  and verify subsequent inference consumes them. Rerun affected cases on
  the latest commit after relevant production changes. Unit tests, mocks
  and CI status alone leave this local validation outstanding.
- **Existing workloads.** For added synchronization, copies, collectives or
  hot-path allocations, compare end-to-end model runs at the base and head
  commits with matching hardware, model, software, parallelism and load.
  Report the affected phase, metric, repetitions and variation. Quantify
  any regression and explain why the operation is needed and how to address
  the cost. Kernel timing alone cannot establish end-to-end impact.
