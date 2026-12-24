# update_tree_acceptance_history_

## Description

- **Function**: [`update_tree_acceptance_history_`](../spec_decode/tree/tree_commit.py) updates the saved path and sampled count for every valid request slot.
- **Formula**: For mapped slot `s`, write `previous_sampled[s] = num_sampled[r]` when a path is present and the row is a tree. Otherwise write zero. Invalid slots keep their previous contents.
- **Algorithm flow**: Resolve the request ID and mask out padding. Copy the supplied path prefix, apply the optional row flag to the count and store that count.
- **Supported modes**: Ascend NPU, postprocessing for tree and linear steps with device-resident batch mappings.

## Parameters

`M` counts persistent slots, `R` batch rows, `D` saved columns and `W` supplied path columns.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `previous_path` | Input/Output | Persistent accepted node IDs | INT32 | `[M,D]` |
| `previous_sampled` | Input/Output | Persistent counts | INT32 | `[M]` |
| `idx_mapping` | Input | Batch row to persistent slot | INT32 or INT64 | `[R]` |
| `path` | Input | Optional accepted node IDs | INT32 or INT64 | `[R,W]` |
| `num_sampled` | Input | Optional sampled counts paired with `path` | INT32 | `[R]` |
| `is_tree_row` | Input | Optional flag to clear counts for linear rows | BOOL or INT32 | `[R]` |

## Constraints

- Use one NPU and `W <= D`. Valid slot IDs must be unique within a launch. Negative and out-of-capacity slots are ignored.
- Passing neither path nor count leaves all path entries intact. With both supplied the function copies the path even for linear rows. A zero count invalidates that history.
- Preserve persistent storage across steps and graph replay. An empty mapping performs no work.

## Origin and Differences

- **Origin**: Developed for the V2 hybrid model state’s tree history buffers.
- **Differences**: Updates the history in slot order independently of the recurrent state cursor. A prefill step can invalidate old paths without a host read.

## Test Cases

Check reordered requests, a linear row, a negative padding slot and a path-free prefill reset against explicit host buffers. Check the unused path suffix as well.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_update_tree_acceptance_history.py
```

## Example

For mapping `[2,0,-1]`, counts `[3,1,3]`, tree flags `[1,0,0]` and previous counts `[7,7,7]`, the new counts are `[0,7,3]`. The next call with mapping `[2]` and no path changes them to `[0,7,0]`.
