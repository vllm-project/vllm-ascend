# refresh_gdn_tree_state_page_indices

## Description

- **Function**: [`refresh_gdn_tree_state_page_indices`](../spec_decode/tree/tree_conv.py) refreshes all compatible cache groups’ private destination and initial-state page tables through `GDNTreePageBatch.finish` and `GDNTreePagePointers.refresh`.
- **Formula**: For each group `g` and slot `i`, write `dst[g,i] = src[g,i]` and `init[g,i] = src[g,columns[i]]`.
- **Algorithm flow**: Register compatible groups with `add`. Cache each source and output address triple, launch one program per group, then finalize metadata after the page writes.
- **Supported modes**: Ascend NPU, one complete verification row per group during eager preparation or before ACL graph replay.

## Parameters

`S` is the number of slots including the root. The [page batch](../spec_decode/tree/tree_conv.py) supplies one `(src,dst,init)` triple per group to `refresh(columns, rows)`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `columns` | Input | Logical parent columns shared across groups | INT32 or INT64 | `[1,S]` |
| `rows` | Input | Source and output triples held alive through the launch | Python sequence | One triple per group |
| `src` | Input | Source page IDs from the group block table | INT32 | `[1,N]`, `N >= S` |
| `dst` | Output | Private `spec_state_indices_tensor` | INT32 | `[1,S]` |
| `init` | Output | Private `init_state_indices` | INT32 | `[1,S]` |

## Constraints

- Use `S >= 2` and unit inner strides on one NPU. All columns must index valid source entries. Incompatible groups are declined by `add`.
- Each output needs distinct storage disjoint from all sources. A changed address signature rebuilds the pointer table. Values are refreshed even when addresses remain stable.
- Complete the refresh and metadata finalization before graph replay.

## Origin and Differences

- **Origin**: Developed for the GDN tree metadata builder.
- **Differences**: A single launch combines the page copy and the parent gather across cache groups while preserving private graph inputs.

## Test Cases

Compare both outputs for two groups to a CPU copy and gather for 2, 17, 33 and 129 slots. Check that the source pages stay intact and all groups reach metadata finalization.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_refresh_gdn_tree_state_page_indices.py
```

## Example

For `columns=[2,0,0]` and a block table `[10,20,30,40]`, the destination is `[10,20,30]` and the initial pages are `[30,10,10]`. Both siblings read the root page.
