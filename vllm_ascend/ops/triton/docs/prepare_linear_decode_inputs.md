# prepare_linear_decode_inputs

## Description

[`prepare_linear_decode_inputs`](../spec_decode/tree/input_prep.py) prepares a sparse tree decode batch in one launch.
For a request with prefix length `p` and packed query interval `[a,b)`, token `i` has linear position
`x = p + i` and the new length is `p + b - a`. A row with `n` logits selects tokens `[b-n,b)`.
For manager page size `P` and request state `r`, group `g` uses physical slot
`table[g][r, x // P] * P + x % P`.

Each program handles one live request. It writes linear positions, expands logit indices, copies generated
tokens after the prompt boundary and optionally resolves physical KV slots. The final program clears unused
lengths and fills the slot buffer tail with `PAD_SLOT_ID`. The runner gathers the block tables and then
applies the shared parent pass to compute RoPE positions. Siblings can therefore share a RoPE position
while writing different slots. This preparation runs outside graph replay on Ascend 950.

## Parameters

The batch has `R` requests, `M` request states, `S` draft columns, `L` logits and token capacity `T`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `idx_mapping` | Input | Live request state indices | int64 | [R] |
| `cu_num_logits`, `query_start_loc` | Input | Packed logit and token offsets | int32 | [R+1] or longer |
| `num_computed_tokens`, `prefill_len` | Input | Prefix and prompt lengths by state | int32 | [M] |
| `last_sampled_tokens`, `draft_tokens` | Input | Generated IDs by state | int64 | [M,1], [M,S] |
| `positions`, `input_ids` | Output | Linear positions and token IDs written in place | int64, int32 | [T] |
| `seq_lens` | Output | Lengths in batch order with zero padding | int32 | [M] or longer |
| `total_num_logits`, `num_new_sampled_tokens`, `block_t` | Attribute | Logit count, sampled tokens per row and power-of-two tile width | int | Scalars |
| `slot_tables` | Optional input/output | Persistent manager table pointers, row strides and in-place slot buffer | uint64, int64, int32 | [G], [G], [G,T] |
| Return values | Output | Expanded state indices, local logit offsets and packed token indices | int64, int32, int64 | [L] each |

## Constraints

Only live decode batches with drafts and branch visibility use this wrapper. Offsets start at zero and
increase monotonically. The last live token offset must fit the output buffers. Each row contains zero
or one sampled token and at most `S` draft IDs. The runner passes the manager tables only for one or two
enabled, unsharded groups with 128-token pages, a contiguous slot buffer and a tile no wider than a page.
Other layouts retain separate slot mapping. Real table writes must be staged before preparation.

## Origin and Differences

This operator combines vLLM's `expand_idx_mapping`, `prepare_pos_seq_lens` and
`combine_sampled_and_draft_tokens`. Optional slot resolution uses at most two physical page IDs per
tile and preserves the Ascend slot buffer across steps. The shared tree pass owns visibility and RoPE.

## Test Cases

Integer outputs must match exactly. Coverage includes reordered requests, short logit rows, cross-page
W16 batches and a reduction from eight requests to one with graph padding.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_prepare_tree_decode_inputs.py
```
