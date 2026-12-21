# QSA HiSparse index expansion

## Description

`expand_qsa_decode_indices` expands each valid group ID `g` into the token IDs from `g * ratio` through `(g + 1) * ratio - 1`. Negative group IDs produce `-1` for all tokens in the group. The final `ratio - 1` slots already contain absolute token IDs or padding and are copied unchanged.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| Compact selection | Input | Group IDs followed by residual token IDs | INT32 | [queries, groups + ratio - 1] |
| Ratio | Attribute | Tokens per group | Integer | Positive scalar |
| Logical indices | Output | Expanded token IDs in the caller's buffer | INT32 | [queries, groups * ratio + ratio - 1] |

## Constraints

Input and output must be on the same device with unit column stride. Each row must contain at least one group. For Qwen3.8-Flash-Next, 512 groups of four plus three residual slots expand to 2,051 token IDs. Graph replay supports input row strides of 515 and 2,051.

## Origin and Differences

This kernel writes directly into the HiSparse index buffer, avoiding the Torch reference’s intermediate tensors.

## Test Cases

Check both input strides against Torch and verify that the next row stays untouched.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py -k test_qsa_decode_indices_replay
```
