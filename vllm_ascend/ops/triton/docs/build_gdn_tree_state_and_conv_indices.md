# build_gdn_tree_state_and_conv_indices

## Description

- **Function**: [`build_gdn_tree_state_and_conv_indices`](../spec_decode/tree/tree_conv.py) builds logical initial-state columns, convolution windows and history source columns for uniform GDN verification rows.
- **Formula**: The root reads `max(accepted-1,0)` and each draft reads its parent column. For width `W`, the window is the last `W` entries of the committed history followed by the path through the current node.
- **Algorithm flow**: Resolve the previous accepted path for the history taps. Walk the current parent links for up to `W-1` taps, then append the current activation. Rows with zero draft count use consecutive parents.
- **Supported modes**: Ascend NPU, uniform tree and linear rows during eager or graph metadata preparation.

## Parameters

`R` counts requests, `B` is the draft budget, `S=B+1` includes the root and `D` is the saved path capacity.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `parents`, `depths` | Input | Parent node IDs and depths without the root | INT32 or INT64 | `[R,B]` each |
| `num_nodes` | Input | Positive for tree rows, zero for linear rows | INT32 | `[R]` |
| `accepted` | Input | Previous recurrent cursor, one past the last accepted node ID | INT32 | `[R]` |
| `previous_path` | Input | Previously accepted node IDs without the root | INT32 or INT64 | `[R,D]` |
| `sampled` | Input | Number of previous records including the root, zero to retain history | INT32 | `[R]` |
| `width` | Attribute | Number of convolution taps `W` | int | Scalar |
| `init_state_columns` | Output | Logical read columns before page lookup | INT64 | `[R,S]` |
| `conv_window_rows` | Output | History and activation row indices | INT32 | `[R*S,W]` |
| `conv_prefix_source_rows` | Output | Cache columns for the next history, oldest first | INT32 | `[R,W-1]` |

## Constraints

- Use one device and `2 <= W <= 5`. A uniform row has `S` slots even when it uses linear ancestry. Each tree parent precedes its child.
- The first `R*(W-1)` virtual rows contain the requests’ histories. Packed activations begin after all histories.
- Keep `sampled <= D+1` and valid cursor and path indices. The caller selects this path for complete rows and refreshes the metadata before graph replay.

## Origin and Differences

- **Origin**: Developed for [tree state rollback](../../../worker/v2/spec_decode/tree/state_rollback.py) in Model Runner V2.
- **Differences**: The logical topology is independent of physical pages and can be reused by multiple GDN cache groups.

## Test Cases

Check all three outputs for a tree and a linear row in one batch, widths 2 through 5, a nonconsecutive prior path and a cleared history. The host builds windows from explicit paths.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_gdn_tree_state_and_conv_indices.py
```

## Example

For `W=4`, a prior root followed by nodes 2 and 3 selects cache columns `[3,5,6]`. With `accepted=4` and current parents `[0,0,1]`, the initial state columns are `[3,0,0,1]`.
