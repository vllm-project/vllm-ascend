# Fast QKV and beta concat

## Operation

This kernel packs the BF16 QKV and beta projections for the Kimi KDA input-TP
all-to-all. Each output row is the corresponding QKV row followed by its beta
values. The A5 kernel uses two-dimensional copies to place both inputs directly
in the packed rows in unified buffer (UB).

## Torch interface

```python
packed = torch.ops._C_ascend.fast_concat_qkv_beta(qkv, beta)
```

| Tensor | Shape | Requirements |
| --- | --- | --- |
| `qkv` | `[N, Q]` | BF16, with positive `Q` divisible by 16 |
| `beta` | `[N, B]` | BF16, with even `B` of at least 12 |
| `packed` | `[N, Q + B]` | Contiguous BF16 result |

The inputs must be on the same NPU, and the total width must be at most 7680
elements. The host adapter makes contiguous inputs when needed. A zero row
count returns an empty result.

## Build and dispatch

The Ascend 950 branch of `csrc/build_aclnn.sh` includes this operator. The package build
compiles the kernel in `op_kernel/` and its shape and tiling rules in `op_host/`.
The Torch adapter passes the current AIV budget to ACLNN. The host tiling uses
the minimum of the row count, the platform AIV count and this budget. The
`[384, 4608]` and `[384, 12]` input pair selects the BS12 tiling key. All other
supported shapes use the generic tiling key.

## Validation

The [single-card test](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_fast_concat_qkv_beta.py)
covers bitwise agreement with `torch.cat`, empty inputs, wide rows, and rejected
inputs and ACL Graph replay. The Decode BS12 benchmark uses `N=384`, `Q=4608`, and `B=12`.
