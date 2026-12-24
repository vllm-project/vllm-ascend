# prepare_tree_qkv

## Description

- **Function**: [`prepare_tree_qkv`](../mamba/gdn_tree_qkv.py) splits the packed GDN convolution output into dense Q, K and V tensors. It normalizes each query and key head and copies values unchanged.
- **Formula**: For each query or key vector `x`, compute `BF16(x * rsqrt(sum(x*x) + eps))` with an FP32 reduction.
- **Algorithm flow**: Read blocks of 32 head vectors using the input row stride. Separate programs write Q, K and V without overlapping stores. An empty input returns three correctly shaped empty tensors.
- **Supported modes**: Ascend NPU, BF16 tree verification in eager and ACL graph execution with the default FLA normalization.

## Parameters

`T` denotes tokens. `HK` and `HV` are local head counts and `K` and `V` are the corresponding head dimensions.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `mixed_qkv` | Input | Row ordered as all queries, keys, then values | BF16 | `[T,2*HK*K+HV*V]` |
| `num_key_heads`, `num_value_heads` | Attribute | Local head counts `HK` and `HV` | int | Positive scalars |
| `head_key_dim`, `head_value_dim` | Attribute | Per-head widths `K` and `V` | int | Positive scalars |
| `eps` | Attribute | Stabilizer inside the square root, default `1e-6` | float | Positive scalar |
| `query`, `key` | Output | Normalized head vectors | BF16 | Contiguous `[1,T,HK,K]` each |
| `value` | Output | Unmodified value vectors | BF16 | Contiguous `[1,T,HV,V]` |

## Constraints

- The input must have unit inner stride and non-overlapping rows. Padding between rows is allowed.
- The caller selects the ordinary path when the optional alternative FLA normalization is enabled. Use fixed head geometry during capture and replay.

## Origin and Differences

- **Origin**: Matches the default vLLM FLA `l2norm_fwd_kernel2` reduction layout and rounding.
- **Differences**: Reads Q and K directly from the packed input and materializes dense V in the same launch.

## Test Cases

Check Q and K bit for bit against FLA. Compare them separately with an independent CPU FP32 reduction using `rtol=torch.finfo(torch.bfloat16).eps` and `atol=1e-6` to account for BF16 conversion. Check V exactly for strided inputs with 0, 1, 16, 17 and 33 tokens, including zero and near-zero heads. Head widths `(K,V)` cover `(64,32)` and `(128,128)`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_prepare_tree_qkv.py
```

## Example

```python
import torch

from vllm_ascend.ops.triton.mamba.gdn_tree_qkv import prepare_tree_qkv

packed = torch.zeros((17, 384), dtype=torch.bfloat16, device="npu")
q, k, v = prepare_tree_qkv(packed, 2, 4, 64, 32)
assert q.shape == k.shape == (1, 17, 2, 64)
assert v.shape == (1, 17, 4, 32)
```
