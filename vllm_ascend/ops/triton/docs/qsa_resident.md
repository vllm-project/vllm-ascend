# QSA resident decode gather

## Description

- **Function**: Expand QSA top-k groups, map the selected tokens to resident pages, and gather BF16 keys and values for fused infer attention.
- **Formula**: A group ID `g` selects `g * ratio + offset`. An absolute token ID `t` reads row `t % page_rows` from the resident block at logical page `t // page_rows`.
- **Algorithm flow**: Translate each query's request ID to its persistent state ID. Read the resident page table, gather keys and values, and mask padded or unmapped positions.
- **Supported modes**: Ascend A3 BF16 QSA in the V2 runner. The operator is used with `FULL_DECODE_ONLY`, DP, PP, PCP, and DCP set to one, and speculative decoding disabled.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| Packed resident cache | Input | Resident pages with K and V adjacent for each head | BF16 | `[blocks, page_rows, kv_heads * 2 * head_dim]` |
| Compact selection | Input | QSA groups followed by the causal tail token IDs | INT32 | [queries, groups + ratio - 1] |
| Resident block table | Input | Maps state IDs and logical pages to resident physical blocks | INT32 | [states, logical_pages] |
| State and request IDs | Input | Current state ID per request and request ID per query | INT32 | 1D |
| Query extent | Input | Cumulative query endpoint, which may include graph padding | INT32 | One element |
| Head dimension | Attribute | Width of each key and value head | Integer | Scalar |
| Ratio | Attribute | Tokens represented by each compact group | Integer | Scalar |
| Keys and values | Output | Gathered K/V, with masked lanes zeroed | BF16 | [queries, kv_heads, width, head_dim] |
| Mask | Output | True for missing pages and padded rows | Bool | [queries, width] |

## Constraints

Packed KV, compact selections, the resident block table and both ID vectors require unit stride in the last dimension. Block zero is reserved for unmapped pages. The current QSA integration uses a ratio of 4 and a power-of-two head width. The gather is graph-capturable. Batches with nonresident context use the standard eager swap-in path.

## Origin and Differences

The fused gather combines QSA index expansion and resident KV reads into one Triton launch before FIA.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py -k 'fused_resident_attention or bf16_indexer_remaps'
```
