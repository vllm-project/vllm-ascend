# L2 Reinforcement Learning (RL) Checklist

Apply these rules only to changes that affect an RL rollout. For shared
configuration, worker and kernel dispatch files, first identify the active
RL option and a caller that reaches the change.

Use [L0](../../L0/general.md) for general defects, test validity and
misleading comments, and [L1](../../L1/checklist.md) for project-wide
configuration, test and hot-path rules. Report each root cause once.

## Configuration and dispatch

- `L2-rl#feature-scope` [Default: MUST-FIX]: Trace `rl_config.enabled` and
  each changed option from `RlConfig` to the worker or platform selector.
  Check omitted and disabled settings as well as explicit opt-ins.
  Flag an RL setting that leaks into ordinary inference or a supported
  rollout that silently loses its requested mode. Check independent options
  such as routed-expert capture against their own switches.

## Weight update implementation

- `L2-rl#update-lifecycle-reuse` [Default: SHOULD-FIX]: When changing
  `NPUWorker`, trace how it delegates session state, target or draft
  selection and per-rank payload dispatch to the upstream worker. Place
  NPU preflight checks before `super()._start_weight_update(is_draft=...)`
  and refresh derived state after `super().finish_weight_update()` succeeds.
  Compare HCCL with the pinned NCCL engines and NPU IPC with the IPC
  engines. Reuse their trainer and worker flows and metadata types when
  compatible. For extended update metadata, check whether the subclass
  retains the parent's validation, for example via `super().__post_init__()`.
  Identify the hook and behavior a local copy misses. Allow overrides
  for device operations or missing upstream hooks.
- `L2-rl#weight-processing` [Default: SHOULD-FIX]: Separate parameters
  owned by the checkpoint loader from tensors derived for NPU kernels.
  Set layout flags before the affected layer's first conversion. For
  example, set `skip_weight_nz_conversion` during layer construction.
  Rebuild derived tensors in `process_weights_after_loading` when that
  hook runs on the affected reload path. Prefer `refill_derived` where
  supported. Allow equivalent in-place refresh or a later hook for
  cross-layer state. Name the parameter and the phase that transforms
  it twice, creates a redundant copy or replaces storage used by a graph.
- `L2-rl#model-adaptation` [Default: SHOULD-FIX]: For model-specific
  checkpoint layouts or host staging, trace the decision from the model
  or reload adapter to the transfer engine. The adapter can declare
  which tensors need staging. IPC and HCCL handle device mappings,
  packing and transport. Flag a model-name check in a shared engine
  when it misclassifies a supported variant or duplicates an existing
  adapter decision. Keep checks on transport capabilities in the engine.

## Weight update correctness

- `L2-rl#targeted-change` [Default: SHOULD-FIX]: Map each checkpoint key
  through aliases and fused shards to the module that records the load
  and the parameter read by forward. In layerwise reload, check whether
  a second registration leaves a module waiting for a weight already
  loaded by its owner. Allow intentional ties. Identify the missing or
  unintended write, including writes to sibling experts or scales.
- `L2-rl#transfer-contract` [Default: MUST-FIX]: Match trainer metadata
  to each worker's payload by name, shape, dtype and shard. Check the
  global rank used to select per-worker updates and the physical device
  used to import IPC handles. For HCCL, compare the negotiated packing
  settings, source rank, collective order and byte counts on both sides.
- `L2-rl#transfer-order` [Default: MUST-FIX]: For transfers between
  different trainer and rollout meshes, match the sender and receiver
  for each slice and replica. For ordered manifests, trace two equal-sized
  weights requested in reverse order. Check that both sides agree on
  the range and packed batch boundaries before posting receives. Verify
  that the cursor advances only after the loader consumes the entire
  range, including any fallback tensor. Flag a mismatched route, a
  misplaced weight or a false completion. Allow independent requests
  when the protocol addresses weights by name.
- `L2-rl#sparse-update` [Default: MUST-FIX]: Check flat indices against
  the full checkpoint shape before mapping them to local or transposed
  storage. With int32 indices, check that the bounds comparison can
  represent a limit of `2**31` elements. Trace an empty patch and a patch
  touching one entry. Flag rejected valid indices, writes to untouched
  entries or a loader view left active after failure.
- `L2-rl#packed-lifetime` [Default: MUST-FIX]: Follow each packed chunk
  through offset calculation, unpacking and the last asynchronous reader.
  Check the final partial chunk and reuse across streams and rounds.
  If replicas share a send buffer, compare the ordered slices, including
  offsets and strides. Keep distinct receive destinations separate.
  On a failed wait, check that other slots drain and outstanding readers
  retain their storage and IPC mappings until safe release.
- `L2-rl#transfer-staging` [Default: SHOULD-FIX]: For a changed transfer
  plan, count distinct slices, peers and staged bytes per trainer rank.
  Equal send counts can hide uneven shard sizes. Identify a supported
  layout where sender rotation fragments a packed batch without improving
  balance, identical replicas trigger redundant packing, or an empty
  patch allocates a full checkpoint tensor. Account for required rank
  participation, independent writes and overlapping transfers.
- `L2-rl#reload-equivalence` [Default: MUST-FIX]: Compare the code paths
  for a fresh load of checkpoint B and a reload from A to B on the same rank.
  Follow the supported layerwise or direct path through sharding, fusion
  and post-processing. Trace who clears the processed flag and restores
  checkpoint views when reload bypasses a manual restore hook.
  Flag a skipped or repeated transform that changes the values consumed
  by the next forward pass. Allow different storage layouts when they
  produce the same effective weights.
- `L2-rl#quantized-update` [Default: MUST-FIX]: For a supported quantization
  scheme, trace packed weights and their scales, zero points or other
  metadata through the same logical shard and expert mapping. Check which
  inputs are already quantized. Flag double packing, a stale scale paired
  with new values or a layout incompatible with the active NPU kernel.
- `L2-rl#derived-refresh` [Default: MUST-FIX]: Follow updated parameters
  to the views actually read by the next kernel or embedding lookup.
  Check whether repacking overwrites a source before all fused views,
  recurrent gate biases or cached V scales refresh. Follow both online
  updates and disk reload where supported, including fusions enabled
  only on one path. If the KV pool is asleep, follow the saved CPU copy
  through wake-up. Flag a restored stale value or a captured graph that
  still reads the previous weights.
- `L2-rl#target-draft-isolation` [Default: MUST-FIX]: Trace the selected
  role from the start of each update session through the loader and finish
  hooks. Check successive target-only and draft-only updates against the
  intended checkpoint pair. Preserve private weights of the other model
  and account for intentionally shared embeddings and output heads.
- `L2-rl#update-visibility` [Default: MUST-FIX]: Trace a partial load or
  failed finish through retry and resume. Flag a path that reports success
  or allows inference with an incomplete update. For direct reload, check
  that writes reach the storage referenced by captured decode graphs.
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

For changes to `triton_kernel_overrides.py`, trace each affected upstream
sampling or replay call to its registered NPU implementation.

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

## Adding a model to weight transfer E2E tests

Shared helpers live under `tests/e2e/common/rlhf/weight_transfer/`.

- `L2-rl#e2e-model-registration` [Default: SHOULD-FIX]: Start with a
  `WeightUpdateModelCase` in `case.py` for the model, overrides, prompts
  and server arguments. Use `checkpoint_adapters.py` for checkpoint name
  mappings and fused parameter expansion. Where `FixedRandomWeightSource`
  cannot produce the payload, select a custom source in `weight_source.py`
  through the case's `weight_source_factory`. Trace `make_weight_source`
  for both startup and live updates. Check whether the source can reuse
  the checkpoint asset and shard writers. Flag a second registry or
  model branch that bypasses a case setting or drops required assets.
- `L2-rl#e2e-transaction-reuse` [Default: SHOULD-FIX]: For a new model
  using an existing update sequence, parameterize the test entry point
  with the case and supported modes. Follow it to
  `run_npu_ipc_weight_transfer_transaction` in `npu_ipc.py` or
  `run_hccl_weight_transfer_transaction` in `hccl.py`. Check `draft.py`
  for shared draft sequencing and `reference_check.py` for server setup
  and cold-load comparisons. Identify a duplicated step and the behavior
  it loses, such as resuming after a failed send or skipping a reference
  round. Allow a separate runner for a genuinely different protocol or
  sequence of updates.

## Rollout regression tests

- `L2-rl#weight-source` [Default: SHOULD-FIX]: For a changed
  `WeightSource`, follow the case factory through checkpoint generation
  and live transfer. Check that quantization consumes the original
  tensors and exports matching metadata, including scales. Flag a
  bypassed model adapter, sharding that drops required tokenizer assets,
  or an unintended change to another model's parameter or buffer set.
- `L2-rl#update-reference` [Default: SHOULD-FIX]: Trace how a test pairs
  each update with its cold-load reference. Check that cached results
  distinguish different payloads and that both runs use equivalent
  prompts and model settings. For claims about prefix invalidation,
  check that the test warms and reuses a prefix with caching enabled.
  For role switches, check draft proposals directly when target
  verification can hide a stale draft. Flag a test that would accept
  a skipped update or the wrong checkpoint pair.
- `L2-rl#regression-signal` [Default: SHOULD-FIX]: Check the result that
  distinguishes a correct rollout from a silent failure. For claimed
  graph reuse across updates, check graph identity and capture and replay
  counts independently of any format-specific weight or scale snapshots.
  For batch invariance, align tokens and per-step logprobs by request.
  For routing replay, use known expert IDs to catch row permutations
  that shape checks miss.
