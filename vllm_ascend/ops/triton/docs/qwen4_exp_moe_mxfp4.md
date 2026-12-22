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
Standard MC2 transports the bytes and scales together with quantization disabled.
Fused MegaMoE bypasses the packer and requires `enable_fused_mc2=0` for this recipe.

## Origin and Differences

The operator shares the E2M1 conversion and exponent calculation with the QSA
packer. MoE uses a BF16 scalar epsilon and handles padded expert rows.
QSA retains its original scalar precision.

## Test Cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py -k 'mxfp4_routed_expert or mxfp4_moe'
```
