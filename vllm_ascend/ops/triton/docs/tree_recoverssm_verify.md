# tree_recoverssm_verify

## Description

- **Function**: [`tree_recoverssm_verify`](../spec_decode/tree/recover_ssm.py) verifies packed nodes against read-only recurrent checkpoints, writes one FP32 replay record per live node and returns the attention output.
- **Formula**: Let `a = exp(g)`, `A = a * parent_state`, `u = beta * (v - A @ k)` and `H = A + outer(u,k)`. Write `[u,k,a]` to the original slot and `H @ (scale * q)` to the packed token row.
- **Algorithm flow**: Scan slots in parent-first order. Carry the previous state, restore a cached branch snapshot or replay ancestor records to recover the parent. Test the original slot against the live width on every visit.
- **Supported modes**: Ascend NPU, BF16 [MegaTree](../../../../docs/source/user_guide/configuration/additional_config.md#dflash2-megatree) with synchronous RecoverSSM in eager execution and ACL graph replay.

## Parameters

`R` rows have `S` slots including the root and `T` packed tokens. `HK` and `HV` are local head counts, `K` and `V` are head dimensions, `P` counts pages and `C` is the snapshot capacity.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `g` | Input | Log decay per value head | FP32 | `[T,HV]` |
| `beta` | Input | Gated update weight | BF16 or FP32 | `[T,HV]` |
| `q`, `k` | Input | Query and key vectors | BF16 | `[T,HK,K]` each |
| `v` | Input | Value vectors | BF16 | `[T,HV,V]` |
| `checkpoint_state` | Input | Committed page pool, read-only | FP32 or BF16 | `[P,HV,V,K]` |
| `replay_cache` | Output | Layer-private correction, key and decay | FP32 | `[R,HV,S,V+K+1]` |
| `query_start_loc` | Input | Cumulative token offsets | INT32 | `[R+1]` |
| `root_state_indices` | Input | Checkpoint page per request | INT32 | `[R]` |
| `parent_slots` | Input | Local parent IDs, root parent `-1` | INT32 or INT64 | `[R,S]` |
| `scale` | Attribute | Optional query multiplier, default `K**-0.5` | float | Scalar |
| `use_qk_l2norm_in_kernel` | Attribute | Normalize Q and K before the recurrence, default `True` | bool | Scalar |
| `visit_order` | Input | Optional parent-first permutation | INT32 or INT64 | `[R,S]` |
| `chain_scratch` | Input/Output | Required per-program ancestor stack | INT32 or INT64 | `[R,HV,V/BV,S]` |
| `branch_index` | Input | Optional compact rank per slot | INT32 or INT64 | Contiguous `[R,S]` |
| `snapshot_state` | Input/Output | Optional reusable branch states | FP32 | Contiguous `[at least R,C,HV,V,K]` |
| `out` | Output | Returned packed output, optionally supplied by caller | Same as `v` | `[T,HV,V]` |

## Constraints

- Use unit inner strides on one NPU, power-of-two `K` and `HV` divisible by `HK`. `BV` is the largest power of two up to 64 dividing `V`.
- Use cumulative offsets with widths from zero through `S`. Every live child needs a live parent. Even a zero-width row needs an addressable checkpoint page. Slots outside the live width leave replay entries untouched even if visited early.
- Supply both snapshot arguments together or omit both. [Visit order generation](build_tree_visit_order.md) assigns ranks for up to eight branches per row by default.
- Disable in-kernel normalization for [already normalized Q/K](prepare_tree_qkv.md). Otherwise normalize with epsilon `1e-6` and round to BF16 before the FP32 recurrence.
- Serial layers may share scratch and snapshots. Keep each layer’s replay storage alive through [commit](tree_recoverssm_commit.md), with stable addresses during graph replay.

## Origin and Differences

- **Origin**: Extends [GDN RecoverSSM verification](gdn_recoverssm_verify.md) to tree-shaped proposals.
- **Differences**: The traversal can jump to a different parent. Records remain indexed by slot regardless of visit order and no committed page is updated during verification.

## Test Cases

Compare outputs and records with a CPU FP64 recurrence using both tolerances set to `1e-2` for outputs and `1e-3` for records. Check immutable pages, padding sentinels and bitwise equality with and without snapshots.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_recoverssm_verify.py
```

## Example

For live width 3 and visit order `[0,1,3,4,2]`, the verifier skips slots 3 and 4 and still evaluates slot 2. If `query_start_loc[r]=10`, its output goes to token 12 and its record to `replay_cache[r,:,2,:]`.
