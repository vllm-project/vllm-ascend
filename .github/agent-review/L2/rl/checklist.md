# L2 Reinforcement Learning (RL) Checklist

Apply these rules only to changes that affect an RL rollout. For shared
configuration, worker and kernel dispatch files, first identify the active
RL option and a caller that reaches the change.

Use [L0](../../L0/general.md) for general defects, test validity and
misleading comments, and [L1](../../L1/checklist.md) for project-wide
configuration, test and hot-path rules. Report each root cause once.
See the [RL validation guide](validation.md) for human review and NPU runs.

## Configuration and dispatch

- `L2-rl#feature-scope` [Default: MUST-FIX]: Trace `rl_config.enabled` and
  each changed option from `RlConfig` to the worker or platform selector.
  Check omitted and disabled settings as well as explicit opt-ins.
  Flag an RL setting that leaks into ordinary inference or a supported
  rollout that silently loses its requested mode. Check independent options
  such as routed-expert capture against their own switches.

## Weight updates

- `L2-rl#targeted-change` [Default: SHOULD-FIX]: Trace checkpoint names
  through aliases, fused parameter mappings and shard selection. For a
  targeted update, identify any missing or unintended write, including a
  prefix match that also selects a sibling expert or quantization scale.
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
- `L2-rl#reload-equivalence` [Default: MUST-FIX]: Compare the code paths
  for a fresh load of checkpoint B and a reload from A to B on the same rank.
  Follow the supported layerwise or direct path through sharding, fusion
  and post-processing. Flag a skipped or repeated transform that changes
  the values consumed by the next forward pass. Allow different storage
  layouts when they produce the same effective weights.
- `L2-rl#quantized-update` [Default: MUST-FIX]: For a supported quantization
  scheme, trace packed weights and their scales, zero points or other
  metadata through the same logical shard and expert mapping. Check which
  inputs are already quantized. Flag double packing, a stale scale paired
  with new values or a layout incompatible with the active NPU kernel.
- `L2-rl#derived-refresh` [Default: MUST-FIX]: Follow updated parameters
  to derived state such as recurrent gate biases and cached V scales.
  Check online update completion and disk reload where supported. If the KV
  pool is asleep, follow the saved CPU copy through wake-up. Flag any path
  that restores an old value or leaves graph replay reading stale storage.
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

## Rollout regression tests

- `L2-rl#regression-signal` [Default: SHOULD-FIX]: Check the result that
  distinguishes a correct rollout from a silent failure. For a new weight
  version, look for subsequent inference against a fresh-load reference.
  For batch invariance, align tokens and per-step logprobs by request.
  For routing replay, use known expert IDs to catch row permutations
  that shape checks miss.
