# L2 Reinforcement Learning (RL) Checklist

Apply these rules only to changes that affect an RL rollout. For a shared
path, identify the rollout caller or test case that reaches the change.
A reload hook can serve both ordinary inference and online weight updates.

Use [L0](../../L0/general.md) for general defects, test validity and
misleading comments, and [L1](../../L1/checklist.md) for project-wide
configuration, test and hot-path rules. Report each root cause once under
the most specific rule. If an implementation choice causes a demonstrated
correctness failure, report that failure instead of a second design finding.

## Configuration and dispatch

- `L2-rl#feature-scope` [Default: MUST-FIX]: Trace `rl_config.enabled` and
  each changed option from `RlConfig` to the worker or platform selector.
  Check omitted and disabled settings as well as explicit opt-ins.
  Flag an RL setting that leaks into ordinary inference or a supported
  rollout that silently loses its requested mode. Check independent options
  such as routed-expert capture against their own switches.

## Weight update implementation

- `L2-rl#update-lifecycle-reuse` [Default: SHOULD-FIX]: Check that
  `NPUWorker` runs NPU preflight before `super()._start_weight_update()`
  and refreshes state only after `super().finish_weight_update()` succeeds.
  Trace which worker or engine owns each session transition. Identify
  a transition or metadata check repeated by both the Ascend override
  and the corresponding upstream worker, NCCL or IPC engine. Allow
  device-specific checks and versions without the hook.
- `L2-rl#weight-processing` [Default: SHOULD-FIX]: Compare the override with
  the pinned upstream loader and parent `process_weights_after_loading`
  hook. Check that required parent work runs exactly once. Verify that
  `skip_weight_nz_conversion` is set before Linear first reads it on
  cold load and reload. For loader-owned parameters, preserve loader
  metadata and aliases. Check the pinned `replace_parameter` contract
  and its restrictions on tied weights. Reserve `refill_derived` for
  plain tensor attributes with independent storage. Exclude parameters
  and registered buffers. When shape, dtype and device match, check
  for in-place refill or an equivalent update.
  Name the redundant conversion, allocation or duplicated hook. Allow
  device-specific handling and later refreshes with cross-layer inputs.
- `L2-rl#model-adaptation` [Default: SHOULD-FIX]: Trace a model's
  checkpoint layout or host staging decision from its reload adapter
  to IPC or HCCL. Flag a second model-name check in the engine when
  it overrides the adapter's decision for a supported variant. Allow
  the engine to enforce device, packing and transport constraints.

## Weight update correctness

- `L2-rl#targeted-change` [Default: SHOULD-FIX]: Map checkpoint aliases
  and fused shards to the module that records each layerwise load.
  Identify a missing load record or a duplicate registration that leaves
  a module waiting for a parameter already loaded by its owner. Allow
  intentional ties when every required load is accounted for.
- `L2-rl#transfer-contract` [Default: MUST-FIX]: Match trainer metadata
  to each worker's payload by name, shape, dtype and shard. Check the
  global rank used to select per-worker updates and the physical device
  used to import IPC handles. For HCCL, verify that the worker decodes
  the advertised packing mode, buffer sizes and byte counts for its rank.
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
- `L2-rl#reload-equivalence` [Default: MUST-FIX]: Compare the parameters
  produced by loading B from scratch and reloading A to B on the same
  rank. Trace checkpoint view restoration, sharding, fusion and reset of
  the processed flag on the active direct or layerwise path. Identify a
  missing, unintended or repeated write that changes effective weights.
  Allow equivalent layouts. Use `quantized-update` for packing and scale
  errors specific to quantization.
- `L2-rl#quantized-update` [Default: MUST-FIX]: For a supported quantization
  scheme, trace packed weights and their scales, zero points or other
  metadata through the same logical shard and expert mapping. Check which
  inputs are already quantized. Flag double packing, a stale scale paired
  with new values or a layout incompatible with the active NPU kernel.
- `L2-rl#derived-refresh` [Default: MUST-FIX]: After a weight update, trace
  the effective weight, scale or derived view to its next reader. For
  reused graphs, verify the captured address (`data_ptr()` including
  view offset) stays valid and the bytes there reflect the update.
  Keeping a `Parameter` object does not prove its storage is unchanged.
  Check aliases after rebinding, format conversion or slice replacement.
  Allow changed addresses after a verified rebind of all affected
  readers or graph recapture before replay. Include fused views, biases,
  embedding lookups and cached V scales on direct and disk reloads.
  If the KV pool sleeps, follow the CPU backup through wake-up.
- `L2-rl#target-draft-isolation` [Default: MUST-FIX]: Trace the selected
  role from the start of each update session through the loader and finish
  hooks. Check successive target-only and draft-only updates against the
  intended checkpoint pair. Preserve private weights of the other model
  and account for intentionally shared embeddings and output heads.
- `L2-rl#update-visibility` [Default: MUST-FIX]: Trace a partial load or
  failed finish through readiness checks, retry and resume. Flag success
  or admission of inference before all required workers have completed
  the update or recovered a known-good checkpoint.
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
- `L2-rl#sleep-ownership` [Default: MUST-FIX]: For level 1, check offloaded
  weights survive wake-up. At level 2, distinguish checkpoint parameters,
  recomputed tensors and static state. Trace the active allocator's
  discard and restore decisions for shared and mixed storage. For static
  module state that reload does not rewrite, verify preservation or
  reconstruction before use. Check whether `register_buffer` is needed
  for module ownership or movement. Use `persistent=False` for state
  that must stay out of `state_dict()`. Registration alone cannot
  guarantee recovery. Flag a lost value or stale alias. A KV-only
  discard must leave live weights intact.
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
  through the case's `weight_source_factory`. Identify a registration
  or dispatch branch that bypasses the declared factory or adapter
  when `make_weight_source` builds the source.
- `L2-rl#e2e-transaction-reuse` [Default: SHOULD-FIX]: For a new model
  using an existing update sequence, parameterize the test entry point
  with the case and supported modes. Follow it to
  `run_npu_ipc_weight_transfer_transaction` in `npu_ipc.py` or
  `run_hccl_weight_transfer_transaction` in `hccl.py`. Check `draft.py`
  for shared draft sequencing. Identify where a copied runner loses
  a transaction step, such as pausing before a send, keeping generation
  paused on failure or switching roles between rounds. Allow a separate
  runner for a different protocol or update sequence.

## Rollout regression tests

- `L2-rl#weight-source` [Default: SHOULD-FIX]: For the selected
  `WeightSource`, compare checkpoint and live transfer outputs for the
  same weight version. Check that quantization consumes the original
  tensors and exports matching metadata and scales. Flag sharding that
  drops required tokenizer assets or changes to shared writers that
  unintentionally alter another model's parameter or buffer set.
- `L2-rl#update-reference` [Default: SHOULD-FIX]: Trace how
  `reference_check.py` pairs each update with its cold-load reference.
  Check that cached results distinguish different payloads and that
  both runs use equivalent prompts and model settings. For prefix cache
  invalidation, check that the test warms and reuses a prefix with
  caching enabled.
  For role switches, check draft proposals directly when target
  verification can hide a stale draft. Flag a test that would accept
  a skipped update or the wrong checkpoint pair.
- `L2-rl#regression-signal` [Default: SHOULD-FIX]: For claims of graph reuse,
  check graph identity and capture and replay counts independently of
  format-specific weight snapshots. Where address stability matters, check
  affected kernel input addresses and updated values across rounds.
  Output equality alone can hide eager fallback or recapture. For batch
  invariance, align tokens and per-step logprobs by request. For routing
  replay, use known expert IDs to catch row permutations that shape
  checks miss.
