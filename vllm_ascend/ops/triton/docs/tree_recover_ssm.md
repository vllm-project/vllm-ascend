# MegaTree GDN verification and checkpoint replay

## Description

**Function.** `tree_recoverssm_verify` computes Gated DeltaNet outputs for
a packed candidate tree. It records the update for each node without writing
the live checkpoint. `tree_recoverssm_commit` updates the checkpoint once
per accepted path across all bound target layers. These operators use the
MRV2 tree state and the original sampler path.

**Formula.** For normalized query and key vectors, the verifier computes

```text
a = exp(g)
H = a * S_parent
r = beta * (v - H @ k)
S = H + outer(r, k)
o = S @ (q / sqrt(K))
```

**Algorithm flow.** Each program owns one request, value head and value
tile. The [tree traversal](tree_visit_order.md) restores a retained parent
or a snapshot on a branch switch. The verifier writes `(r, k, a)` at the
original slot. Commit replays `S = a * S + outer(r, k)` from root to leaf,
rounding each step in FP32. Composing decays in reverse changes the
floating-point result. When storing BF16 checkpoints, the verifier and
commit reproduce the paged kernel's BF16 reload at a nonadjacent parent
in the original slot order.

**Supported modes.** MRV2 tree verification with greedy or sampled paths.
Graph replay uses fixed buffers for verification. Commit runs after sampling.
The same Triton path is used across Ascend devices. The new path was
tested on Ascend 910 and Ascend 950PR.

## Parameters

Let `R` be packed rows, `T` live tokens, `S` slots including the root,
`L` layers, `P` cache pages, `HK` key heads and `HV` value heads.
`K` and `V` here are head dimensions.

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| q, k | Input | Normalized queries and keys | BF16 | T, HK, K |
| v | Input | Values | BF16 | T, HV, V |
| g, beta | Input | Log decay and correction weight | FP32, BF16 | T, HV after reshape |
| checkpoint_state | Input / output | Read in verify, updated in commit | FP32 or BF16 | P, HV, V, K |
| replay_cache | Output / input | Records indexed by original slot | FP32 | R, HV, S, V+K+1 or R, HK, S, 520 |
| query_start_loc | Input | Packed token offsets | int32 or int64 | R+1 |
| parent_slots, visit_order, branch_index | Input | Tree topology and traversal | int32 | R, S |
| snapshot_state | Workspace | Temporary outer forks shared across layers | FP32 | capacity, 3, HV, V, K |
| source_pages, active_rows | Optional input / output | Single-page source and live mask | int32 | R, 1 and R |
| out | Optional output | Allocated when omitted | BF16 | T, HV, V |
| root_state_indices | Input / output | Resolved page per row | int32 | R |
| state_pages | Input | Per-row destination mapping | int32 | R, S or R, 1 |
| path_node_ids, accepted_records | Input | Root-inclusive slots and valid lengths | int32 | R, path width and R |
| tree_rows | Input | Enabled rows in a layer | int32 | R |
| state_base_addrs, replay_base_addrs, state_page_base_addrs, root_index_base_addrs, tree_row_base_addrs | Input | Bound device addresses per layer | int64 | L |
| state_block_strides | Input | Padded layer page strides in elements | int64 | L |

## Constraints

- One to 33 slots including root. The sampler supplies valid slot indices
  and excludes the trailing bonus token. All page IDs belong to the bound
  layer's cache. Empty rows do not commit.
- Use contiguous head dimensions and a power-of-two key dimension.
  The grouped layout requires three value heads per key head and
  `K = V = 128`. Three corrections, one key and three decays occupy
  515 elements, padded to 520 for 32-byte alignment.
- The single-page path uses the request checkpoint as both source and
  destination. The multi-page path preserves the previous accepted cursor
  and writes the selected node's page. Prefix caching must be disabled.

## Origin and Differences

This adapts [Qwen GDN RecoverSSM](https://github.com/vllm-project/vllm-ascend/pull/22045)
to [DFlash2 tree decoding](https://github.com/vllm-project/vllm-ascend/pull/23324).
It extends the two-state comb traversal from
[@aeytkn's tree verifier](https://github.com/vllm-project/vllm-ascend/pull/23879)
to nested branches using a shared traversal order and three snapshot slots.

The verifier implements the recurrence in
[the paged GDN tree operator](../../gdn_tree_triton.py). Only the accepted
path changes persistent state. The convolution and transformer KV commit
remain on MegaTree's existing paths.

## Test Cases

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_tree_recoverssm_npu.py
```

## Example

The workspace binds layer buffers before graph capture. For each batch
it prepares one visit order shared across layers, then verifies each layer
before sampling.

```python
workspace.bind(states, grouped=True)
workspace.prepare(columns, counts, packed_rows(counts))
out = workspace.verify(q, k, v, g, beta, states[i], offsets, pages, layer_index=i)
# After all layers and the tree sampler have finished:
workspace.commit(path, num_sampled)
```
