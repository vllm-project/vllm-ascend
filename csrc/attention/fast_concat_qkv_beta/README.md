# Fast QKV and beta concat

## Operation

This operator replaces `torch.cat((qkv, beta), dim=-1)` on the BF16 projections
before the Kimi KDA input-TP all-to-all. Each output row contains the QKV row
followed by its beta values. The caller performs the all-to-all separately.

For each tile, the kernel uses one two-dimensional `DataCopy` to place the QKV
rows in unified buffer (UB) and one two-dimensional `DataCopyPad` to append the
beta rows at their final offsets. The rows in UB are aligned to 32 bytes. One
two-dimensional `DataCopyPad` writes the packed rows to global memory, dropping
the alignment padding so the output is contiguous.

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
elements. The kernel reads a 12-column beta view with stride `(16, 1)`
directly, skipping four BF16 elements between rows. The host adapter makes
contiguous inputs for other strided layouts. A zero row count returns an empty
result.

Other two-dimensional row packing paths on Atlas A3 and Ascend 950 can reuse this operator
when both inputs have the same number of rows and meet the dtype, device and
width requirements above.

## Build and dispatch

The Atlas A3 (`ascend910_93`) and Ascend 950 branches of `csrc/build_aclnn.sh`
include this operator. The package build
compiles the kernel in `op_kernel/` and its shape and tiling rules in `op_host/`.
The Torch adapter passes the current AIV budget to ACLNN. The host tiling uses
the minimum of the row count, the platform AIV count and this budget. The
`[384, 4608]` and `[384, 12]` input pair selects a BS12 tiling key for either
compact or padded beta rows. Other supported shapes use the generic tiling
keys. The A3 kernel binds its input and output queues to the same UB tile.
Atlas A3 also accepts six logical beta columns in compact rows or in a view
with stride `(16, 1)`.

## Validation

The [single-card test](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_fast_concat_qkv_beta.py)
covers bitwise agreement with `torch.cat`, empty inputs, wide rows, and rejected
inputs and ACL Graph replay. The Decode BS12 benchmark uses `N=384`, `Q=4608`, and `B=12`.
