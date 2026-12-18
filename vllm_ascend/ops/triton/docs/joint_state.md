# Joint GDN state store

## Description

Write active recurrent states and selected prefill checkpoints in one launch.

## Parameters

The inputs are packed QKV, convolution and recurrent caches, FLA snapshots,
final states, cumulative lengths, checkpoint metadata, snapshot rows,
active pages and convolution history length.

## Constraints

The scheduler reserves disjoint writable pages. Live offsets are aligned to
32 tokens. The BF16 state pages can be padded between rows. Unsupported
layouts return False so the caller can use separate writes.

## Origin and Differences

Ascend Triton implementation. The FLA recurrence stays unchanged.

## Test Cases

See test_joint_state_store_with_masked_checkpoint in test_mamba_state_index.py.

## Example

See export_fla_checkpoint_states in vllm_ascend/ops/gdn_checkpoint.py.
