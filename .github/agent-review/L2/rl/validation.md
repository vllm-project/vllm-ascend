# RL validation for authors and reviewers

Use this guide for human review of the affected rollout paths. Keep
hardware results distinct from the [static checks](checklist.md).

## Evidence for the reviewed revision

Record the tested commit, software versions, NPU model and count, model
checkpoint, parallelism, commands and results or log links in the PR.
When local hardware is unavailable, equivalent real-NPU CI runs are
acceptable. Link the job and show that it exercised the affected paths
on the reviewed code. A green status alone cannot establish coverage.
Identify skipped or untested cases separately from unsupported combinations.
Rerun affected cases after relevant production changes.

## Weight updates

- For changes to WeightTransfer behavior, cover the supported combinations
  of IPC and HCCL with and without packing that the change affects.
- Use distinguishable weights across rounds. Compare inference after an
  update with a fresh load of the intended checkpoint. For speculative
  models, verify the target and draft outputs for the intended pair.
- For a Weight Checker round trip, pause generation, save per-rank checksums,
  reset, restore the original weights and compare before resuming. Check
  buffers outside the checksum set separately. Keep generation paused if
  recovery fails. See the [RL guide](../../../../docs/source/user_guide/feature_guide/rl.md#weight-checker).

## Existing workloads

When an update adds synchronization, copies, collectives or hot-path
allocations to an existing workload, compare end-to-end runs at the base
and head commits with matching hardware, model, software, parallelism
and load. Report the affected phase, metric, repetitions and variation.
Quantify any regression, explain the need for the operation and describe
how to address the cost.

## Author self-review

Review each change, including AI-assisted edits. Explain its purpose,
the callers it affects and any changes to shared state or defaults.
Remove unrelated edits and update stale comments and PR descriptions.
