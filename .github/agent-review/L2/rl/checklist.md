# L2 Reinforcement Learning (RL) Checklist

Apply these rules only to changes that affect an RL rollout. For a shared
path, identify the rollout caller or test case that reaches the change.
A reload hook can serve both ordinary inference and online weight updates.

Use [L0](../../L0/general.md) for general defects, test validity and
misleading comments, and [L1](../../L1/checklist.md) for project-wide
configuration, test and hot-path rules. Report each root cause once under
the most specific rule. If an implementation choice causes a demonstrated
correctness failure, report that failure instead of a second design finding.

For each applicable rule, trace a supported rollout through the changed
code to its consumer. Record the decisive call order, state or assertion
in `checked`. If a link is missing, identify the gap instead of assuming
success. Separate pre-existing upstream behavior from changes introduced
or newly exposed by the PR.

## Configuration and dispatch

- `L2-rl#feature-scope` [Default: MUST-FIX]: Trace each changed RL option
  from `RlConfig` to its consumer. Check omitted, disabled and enabled
  settings for `rl_config.enabled` and independent switches such as routed
  expert capture. Check new imports at worker startup with RL off. If an
  optional NPU op is unavailable, verify the fallback still accepts the
  selected weight layout.

## Weight update implementation

- `L2-rl#update-lifecycle-reuse` [Default: SHOULD-FIX]: Compare `NPUWorker`
  with the pinned upstream worker and engine, including supported release
  branches. Where available, verify NPU preflight runs before
  `super()._start_weight_update()` and refresh only after
  `super().finish_weight_update()` succeeds. Identify duplicated
  transitions, metadata checks or obsolete compatibility branches by naming
  the upstream owner. For a local fallback, identify the missing hook or
  device constraint and when the fallback can be removed.
- `L2-rl#weight-processing` [Default: SHOULD-FIX]: Trace cold load and
  reload through the pinned parent hook, subclass overrides and model
  finalization. Verify required parent work runs once. For
  `skip_weight_nz_conversion`, locate both the assignment and Linear's first
  read in `process_weights_after_loading`. Follow the upstream dispatcher
  into `finalize_model_weights` where present. A flag set there is too late
  if Linear already converted the weight. Check `replace_parameter`
  restrictions on ties and preserve loader metadata. Prefer `refill_derived`
  for independent plain tensor attributes, never parameters or registered
  buffers. Identify redundant allocations where matching shape, dtype and
  device permit in-place refill. For stacked experts, size temporary copies
  using the actual slice cloned. Allow equivalent updates and late
  refreshes needing cross-layer inputs.
- `L2-rl#model-adaptation` [Default: SHOULD-FIX]: Trace a model's
  checkpoint layout or host staging decision from its reload adapter
  to IPC or HCCL. Flag a second model-name check in the engine when
  it overrides the adapter's decision for a supported variant. Allow
  the engine to enforce device, packing and transport constraints.

## Weight update correctness

- `L2-rl#targeted-change` [Default: SHOULD-FIX]: Map aliases and fused
  shards to their layerwise load records. Check that a tied parameter has
  one owner, each required shard or expert contributes once and duplicate
  callbacks cannot hide a missing contribution. Identify the module left
  waiting or finalized early.
- `L2-rl#transfer-contract` [Default: MUST-FIX]: Match name, shape, dtype
  and logical shard at both ends. With multiple DP replicas, verify list
  payloads use the global worker rank even when local ranks repeat. Check
  IPC handles against the physical device and rollout instance. For HCCL,
  compare packing mode, buffer capacity and wire bytes per rank, including
  casts to byte views.
- `L2-rl#transfer-order` [Default: MUST-FIX]: Compare ordered sends and
  receives per peer, slice and replica across supported meshes and protocol
  versions. Equal counts can hide reversed equal-size weights or different
  chunk boundaries. Advance the cursor only after consuming the entire
  range, including fallback tensors. At a full chunk, trace a loader raising
  `StopIteration` into the enclosing iterator loop, including upstream
  helpers. Count receives after the exception against remaining sends.
  Allow independent named requests.
- `L2-rl#sparse-update` [Default: MUST-FIX]: Check flat indices against
  the full checkpoint shape before mapping them to local or transposed
  storage. With int32 indices, check that the bounds comparison can
  represent a limit of `2**31` elements. Trace an empty patch and a patch
  touching one entry. Flag rejected valid indices, writes to untouched
  entries or a loader view left active after failure.
- `L2-rl#packed-lifetime` [Default: MUST-FIX]: Trace mixed dtypes (three
  BF16 values then INT64) through byte offsets and alignment before `view`,
  including the last short chunk. Follow views and copies to the last reader
  before slot reuse. For one IPC export across chunks, count imports and
  releases against the backend contract. After a failed wait, check other
  slots drain and outstanding storage and mappings stay live until safe
  release. Establish the actual stream dependency before reporting a race.
- `L2-rl#transfer-staging` [Default: SHOULD-FIX]: Compare bytes and packed
  batches per sender across uneven shards and DP replicas. Check for
  repeated packing of identical ordered slices, rotation that fragments
  batches without improving balance, or full allocations for empty patches.
  Trace two slots on producer and consumer. Can packing the next slot
  overlap a broadcast if the producer waits immediately after posting it?
  Account for offsets, strides, distinct write destinations and required
  synchronization.
- `L2-rl#reload-equivalence` [Default: MUST-FIX]: Compare cold-loading B
  with reloading A to B on direct, layerwise or shared disk paths. Trace
  checkpoint views, sharding and processed flags through subclass overrides.
  Omit a permitted frozen layer and its scale. Trace the views set up by
  `begin_direct_reload` through guard resets in `finish_direct_reload`.
  Check for repacking untouched bytes. For fused QKV, trace Q and its scale
  alone through the active completeness check (e.g. `_check_update_complete`).
  Verify rejection or preservation of K/V through repacking. A parameter
  name cannot prove shard completeness.
- `L2-rl#quantized-update` [Default: MUST-FIX]: Trace packed weights, scales
  and zero points through the same shard and expert mapping. Establish the
  operator's actual output shape before flattening or trimming padding.
  Check already quantized inputs and skipped conversions. If NZ conversion
  depends on storage dimensions, check the underlying layout after parameter
  replacement even when the logical shape matches. Follow temporary layers
  through detach or offload if kernels depend on custom tensor attributes.
- `L2-rl#derived-refresh` [Default: MUST-FIX]: Trace each derived reader,
  including fused views, biases, embeddings and cached V scales, after
  direct or disk reload. Check source bytes before overwriting aliased
  storage, then verify both `data_ptr()` with view offset and updated bytes
  at every captured kernel input, including secondary ND views. A stable
  `Parameter` alone proves neither. Allow verified rebinding of all readers
  or recapture before replay. If KV sleeps, trace the CPU backup through
  wake-up.
- `L2-rl#target-draft-isolation` [Default: MUST-FIX]: Trace target then
  draft and the reverse order through start, load and finish. Verify the
  selected model's hooks run once, target-only invalidation skips draft
  updates and the next session resets its role. Account for shared
  embeddings and output heads while preserving the other model's private
  weights.
- `L2-rl#update-visibility` [Default: MUST-FIX]: Trace failures at start,
  mid-layer and finish. Follow public readiness, resume and retry across
  workers. After loading one shard, retry with that shard repeated and
  another missing. Check counters, temporary views and pending callbacks
  cannot carry over. If `initialize_layerwise_reload` skips a layer with
  `info.can_load()`, check for writes to leftover meta tensors on retry.
  Clearing a flag or synchronizing cannot restore weights.
  Block inference until the worker recovers a known-good state.
- `L2-rl#weight-checker` [Default: SHOULD-FIX]: Check that checksum, reset
  and comparison cover the same parameters on each rank and that a missing
  shard cannot pass comparison. A reset followed by restoring the original
  checkpoint tests recovery. Flag claims that this alone verifies a new
  training step or covers repacked weights stored only in buffers.

## Pause, sleep and wake-up

- `L2-rl#pause-boundary` [Default: MUST-FIX]: Trace in-flight requests
  across pause, update and resume. Check that wait drains and abort cancels
  before a caller relies on a clean weight boundary. Keep mode deliberately
  preserves requests and can span weight versions. Flag a caller that relies
  on cache clearing in `keep` mode to isolate versions.
- `L2-rl#sleep-ownership` [Default: MUST-FIX]: Trace level-1 offload and
  level-2 discard by storage, including parameters sharing a buffer.
  Check frozen weights against `sleep_preserve_parameter_names` or reload
  before use. Keep parameter identity separate from retention policy.
  Distinguish recomputed values from static state such as PLE offsets.
  Check `register_buffer` for module movement and backup, `persistent=False`
  for state excluded from `state_dict()`, and old keys on checkpoint load.
  Verify restored bytes and aliases, including failed copies that could
  lose the last good backup. KV-only discard must preserve live weights.
- `L2-rl#staged-wake` [Default: MUST-FIX]: Trace full wake, both orders of
  weights and KV, and sleep again after a partial wake where supported.
  Validate tags and backend support before teardown. Check repeated tags,
  outstanding work and KV registrations before release. With extra cleanup,
  match communicator teardown and restore across ranks even when captured
  graphs differ. Restore HCCL before use. Defer recapture until the pools
  used by target, draft or encoder graphs are ready. Trace pending work
  through partial failure to the scheduler. On in-process restart, check
  who releases graph pools after their last user exits.

## Rollout consistency and replay

For changes to `triton_kernel_overrides.py`, trace each affected upstream
sampling or replay call to its registered NPU implementation.

- `L2-rl#batch-invariance` [Default: MUST-FIX]: With batch invariance
  enabled, compare one request alone and in reordered or padded batches.
  Check kernel selection, reduction order and collectives across shape
  thresholds. For mixed adapters, follow adapter IDs and base-model rows
  through prefill and decode. Check idle ranks and differing local slots.
  Identify where another request or padding changes a result.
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
- `L2-rl#sampling-mask` [Default: MUST-FIX]: Match each returned support set
  to the retained token IDs and processed logprob after filtering. Check
  padding, sampled-token membership and request boundaries. If masks are
  streamed, join two chunks and a trailing empty chunk. Verify offsets span
  exactly the returned steps and partial masks cannot silently shift later
  rows.
- `L2-rl#trace-replay` [Default: MUST-FIX]: Follow request indices and
  decode positions through reordering, a short trace and exhaustion. Check
  interactions with minimum length and stop handling. A forced token must
  carry its own model logprob. Neighbors without traces must keep normal
  sampling behavior.

## Adding a model to weight transfer E2E tests

Shared helpers live under `tests/e2e/common/rlhf/weight_transfer/`.

- `L2-rl#e2e-model-registration` [Default: SHOULD-FIX]: Start with
  `WeightUpdateModelCase` in `case.py` for prompts, overrides and server
  arguments. Keep checkpoint aliases, shape fixes and fused expansion in
  `checkpoint_adapters.py`. When `FixedRandomWeightSource` cannot supply the
  payload, trace `weight_source_factory` through `make_weight_source` in
  `weight_source.py`. Flag model branches bypassing these hooks or reusable
  payload logic embedded in test entry points. Allow isolated cases using
  the same interfaces.
- `L2-rl#e2e-transaction-reuse` [Default: SHOULD-FIX]: Compare the actual
  test and CI parameters with the model's supported backend and reload
  modes. Reuse a parameterized entry for matching sequences. Trace
  `run_npu_ipc_weight_transfer_transaction` in `npu_ipc.py`,
  `run_hccl_weight_transfer_transaction` in `hccl.py` and shared draft steps
  in `draft.py`. Identify duplicated sequencing or lost pause, failure and
  role-switch steps. Allow distinct protocols.

## Rollout regression tests

- `L2-rl#weight-source` [Default: SHOULD-FIX]: Compare live and checkpoint
  tensors, names, dtypes, logical shapes and padding for the same version.
  Verify quantization uses original values and exports matching scales.
  Identify duplicated asset selection, shard writers or index generation
  across sources. For shared writer changes, check single-file and sharded
  round trips, missing assets and the parameter and buffer sets of existing
  models.
- `L2-rl#update-reference` [Default: SHOULD-FIX]: Trace `reference_check.py`
  from each payload to a cold load with equivalent prompts and settings. For
  claims of fresh updates, confirm A and B differ at the affected tensor and
  a skipped B fails. Check reference keys distinguish payloads. If the
  default rollout enables prefix caching, check why tests disable it and
  where a warmed prefix is reused. Inspect draft proposals when target
  verification can mask stale weights.
- `L2-rl#regression-signal` [Default: SHOULD-FIX]: For graph reuse, check
  graph identity, capture count and replay count independently of format
  assertions across A to B to A. Verify input addresses, updated values
  and required contiguity. After wake, check preserved bytes before the
  next request overwrites them. Check rejection of unsupported draft or
  overlapping starts and recovery after session failure. For batch
  invariance align tokens and per-step logprobs by request. Use known expert
  IDs to expose routing row permutations.
