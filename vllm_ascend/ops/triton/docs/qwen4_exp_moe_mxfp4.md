# Qwen routed expert MXFP4 packing

## Description

On Ascend 950, `pack_activation` packs BF16 expert inputs for Gate/Up or Down.
With expert counts it first computes SwiGLU for the valid prefix of a padded EP buffer.
Both modes use independent groups of 32 channels. For each group, the shared
exponent is `min(floor(log2(amax / 0.875 + eps)), 127) - 2`. ModelSlim rounds
`eps = 9.6e-7` to BF16 before addition and rounds each intermediate to BF16.
The kernel scales by the inverse power of two and rounds E2M1 ties away from zero.

## Parameters

| Parameter | Direction | Meaning | Dtype | Shape |
| --- | --- | --- | --- | --- |
| `x` | Input | Activation or concatenated Gate and Up | BF16 | `[N, W]` or `[N, 2W]` |
| `group_list` | Optional input | Device counts for EP SwiGLU | int32 or int64 | `[experts]` |
| `group_list_type` | Attribute | 0 for cumulative ends, 1 for counts | int | scalar |
| Packed values | Output | E2M1 pairs with the even channel in the low nibble | uint8 | `[N, W/2]` |
| Scales | Output | Paired E8M0 bytes | uint8 | `[N, W/64, 2]` |

## Constraints

Widths must be positive multiples of 64. Empty batches skip the launch.
For EP, only rows covered by the expert counts are defined. The following
grouped matmul consumes the same counts. Graph replay reads them on device.

## Expert parallelism

The Qwen4-35B and Qwen3.8-Flash-Next C4 recipes use the following paths on
Ascend 950 with TP2+EP, including compatible MTP layers.

| Execution path | Gate/Up input | Down input |
| --- | --- | --- |
| Standard MC2 or AllGather | ModelSlim | ModelSlim |
| MegaMoE with packed FP4 support and separate shared experts | ModelSlim | Native MegaMoE |
| MegaMoE with fused shared experts or an older wrapper | Native MegaMoE | Native MegaMoE |

Standard MC2 transports the packed bytes and scales together. With a compatible
MegaMoE wrapper the routed input uses the same packed bytes and flattened E8M0
scales. Dispatch mode 0 passes these through while retaining the FP4 activation
and weight types. The operator still computes SwiGLU and quantizes its result
internally. On CANN 9.3.0.P253, the A4W4 kernel uses MXFP8 E4M3 for Down.

`enable_fused_mc2=2` runs shared experts separately. With
`enable_fused_mc2=3`, the actual shared weight payload determines the input
format. A fused shared expert may use a different activation dtype and needs
the original BF16 input. If an output gate forces separate execution, the
routed experts can still consume prepacked MXFP4.

## Origin and Differences

The operator shares exponent calculation with QSA. MoE uses a BF16 scalar
epsilon and rounds E2M1 magnitudes by adding half a step before truncation.
QSA retains its original scalar precision and threshold comparisons.

The input kernel reads pairs of BF16 channels as 32-bit words. Tiles of
256 groups can span multiple rows. The separate EP SwiGLU kernel works
row by row to respect padding and expert counts.

## Test Cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py -k 'mxfp4_routed_expert or mxfp4_moe'
```
