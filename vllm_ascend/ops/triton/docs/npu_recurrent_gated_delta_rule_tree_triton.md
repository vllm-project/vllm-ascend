# npu_recurrent_gated_delta_rule_tree_triton

## Description

- **Function**: [`npu_recurrent_gated_delta_rule_tree_triton`](../../gdn_tree_triton.py) evaluates the gated delta rule for each verified node and writes its new state to the selected page.
- **Formula**: With `A = exp(g) * parent_state` and `u = beta * (v - A @ k)`, compute `H = A + outer(u,k)` and `out = H @ (scale * q)`. Omitting `g` gives unit decay.
- **Algorithm flow**: Scan each row in parent-first order. Carry the previous state if it is the parent, otherwise reload the specified page. Use FP32 accumulation, cast on store and skip zero-length rows.
- **Supported modes**: Ascend NPU, direct packed verification and indexed verification with fixed-width metadata in eager and ACL graph execution.

## Parameters

`R` rows contain `T` packed tokens. `HK` and `HV` count local heads, `K` and `V` are head widths and `P` is the number of physical pages. `M` counts token metadata cells. `S` is the page capacity per request.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query`, `key` | Input | Normalized query and key heads | BF16 | `[T,HK,K]` each |
| `value` | Input | Value heads | BF16 | `[T,HV,V]` |
| `state` | Input/Output | Initial and destination pages | FP32 or BF16 | `[P,HV,V,K]` |
| `beta` | Input | Update weights | BF16 | `[T,HV]` |
| `scale` | Attribute | Query multiplier | float | Scalar |
| `actual_seq_lengths` | Input | Base followed by individual row lengths | INT32 | `[R+1]` |
| `ssm_state_indices` | Input | Physical page IDs in request and node order | INT32 | `[R,S]` |
| `init_state_columns` | Input | Previous accepted column for the root and parent column for each child | INT32 or INT64 | `[R,S]` |
| `g` | Input | Optional log decay | FP32 or `None` | `[T,HV]` |
| `token_indices`, `out_indices` | Input | Optional packed input and output row maps | INT32 or INT64 | Dense arrays of `M` entries |
| `out` | Output | Returned output, caller-provided for indexed mode | BF16 | Contiguous `[output_rows,HV,V]` |
| `BLOCK_V`, `BLOCK_B` | Attribute | Value tile and batch reduction block sizes | int | Powers of two, default 64 |
| `SYNC_RELOAD` | Attribute | Synchronize a branch reload | bool | Default `True` |
| `metadata_row_stride` | Attribute | Cells per request, zero for packed offsets | int | Nonnegative scalar |

## Constraints

- Use one NPU, `HV` divisible by `HK`, and dense, non-overlapping state pages. Only the page stride can include padding.
- The V2 length vector is `[0,len0,len1,...]`. A positive stride `S` requires `R*S` metadata cells and each live length at most `S`. Supply both maps together and enough output space for every mapped row.
- For replay, preserve storage and refresh the row metadata. The [indexed caller](../../../attention/tree_attention/gdn_tree.py) uses a grid of `budget+1` cells per request for wide trees.

## Origin and Differences

- **Origin**: Adapts the recurrent gated delta rule to GDN tree verification.
- **Differences**: The kernel resolves both reads and writes against the full request page table. A truncated row can resume from any previously accepted column. Index maps let padded metadata address packed input and output directly.

## Test Cases

Compare all outputs and state pages exactly against a CPU recurrence with dyadic inputs. Direct cases use budgets 1, 3, 16, 32 and 128. Indexed cases combine truncated, full and zero-length rows for budgets 16 and 32.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_npu_recurrent_gated_delta_rule_tree_triton.py
```

## Example

Given lengths `[0,3,17,0]` and stride 17, the second row begins at metadata cell 17. Its first input and output map to packed token 3. The final padded row writes no pages.
