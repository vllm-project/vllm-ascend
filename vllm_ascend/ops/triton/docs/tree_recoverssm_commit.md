# tree_recoverssm_commit

## Description

- **Function**: [`tree_recoverssm_commit`](../spec_decode/tree/recover_ssm.py) composes the accepted path into one destination checkpoint per active row and layer. It updates the layer pools in place.
- **Formula**: Starting from the previous checkpoint, apply `H = a * H + outer(u,k)` for the root followed by the accepted children. Store the final state in `state_pages[row,last_slot]`.
- **Algorithm flow**: Select each layer’s address tables and skip inactive rows. Walk the accepted records backwards, accumulating decay products and weighted corrections in FP32. Combine them with the checkpoint and store the destination tile once.
- **Supported modes**: Ascend NPU, synchronous tree RecoverSSM after eager or graph verification. The launch spans all participating GDN layers.

## Parameters

`L` counts layers, `R` speculative rows, `S` slots including the root, `D` path capacity and `P` pages. Each local value head has a `V` by `K` state. The reference tensors describe the layouts of the buffers selected by the tables.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `checkpoint_state` | Input/Output | Reference checkpoint pool and destination storage | FP32 or BF16 | `[P,HV,V,K]` |
| `replay_cache` | Input | Reference layer’s verification records | FP32 | `[R,HV,S,V+K+1]` |
| `state_pages` | Input | Reference destination pages indexed by slot | INT32 | `[R,S]` |
| `root_state_indices` | Input | Prior checkpoint pages from the accepted cursor | INT32 | `[R]` |
| `path_node_ids` | Input | One-based child slots, excluding the root | INT32 or INT64 | `[R,D]` |
| `accepted_records` | Input | Number of records including the root | INT32 | `[R]` |
| `tree_rows` | Input | Reference live-row mask | BOOL | `[R]` |
| `state_base_addrs` | Input | Addresses of per-layer checkpoint pools | INT64 | `[L]` |
| `state_block_strides` | Input | Per-layer page strides in elements | INT64 | `[L]` |
| `replay_base_addrs` | Input | Addresses of layer-private records | INT64 | `[L]` |
| `state_page_base_addrs` | Input | Group-specific destination table addresses | INT64 | `[L]` |
| `root_index_base_addrs` | Input | Group-specific checkpoint index addresses | INT64 | `[L]` |
| `tree_row_base_addrs` | Input | Group-specific live-row mask addresses | INT64 | `[L]` |

## Constraints

- Complete [verification](tree_recoverssm_verify.md) before commit. Keep all referenced tensors alive on one NPU. Layers share head geometry, dtypes and inner strides. Page strides can differ.
- Use `1 <= accepted_records <= min(S,D+1)` for live rows. A root-only acceptance consumes one record. The last sampled target becomes the next root and contributes no record to this step.
- Align paths and counts with speculative rows when a prefill shares the batch. Each writable destination must be private to its row. Skipped rows leave all pages unchanged.
- Keep storage stable through replay. Refresh cached address tables after a layer reorder, a group change or a buffer rebind.

## Origin and Differences

- **Origin**: Extends [GDN RecoverSSM commit](gdn_recoverssm_commit.md) to accepted tree paths.
- **Differences**: The endpoint selects the destination independently of path length. Layers select their own cache-group routes in a single launch.

## Test Cases

Compare full page pools with a forward CPU FP64 recurrence at `rtol=atol=1e-3`. Cover one and two cache groups, root-only acceptance, inactive rows, a clipped sibling and mixed prefill with distinct layer records.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_recoverssm_commit.py
```

## Example

With `root_state_indices=[20]`, `state_pages=[[22,0,1,2]]`, `path_node_ids=[[1,3]]` and `accepted_records=[3]`, load page 20, apply records 0, 1 and 3, and write only page 2. With count 1 the destination is page 22.
