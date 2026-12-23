# Qwen QSA INT4 indexer

## Description

`prepare_qli_int4_query` and `store_qli_int4_keys` prepare signed INT4 inputs for
CANN QuantLightningIndexerV2 on Atlas A3. The operator selects compressed groups
with `quant_mode=7`. QSA continues to use the configured main K/V format for GBSA.

For each token and head, compute `s = max(max(abs(x)) / 7, 2**-23)` in FP32.
Round `x / s` to nearest even, clamp to `[-7, 7]` and store two two's-complement
nibbles per byte, with even channels in the low nibble. Store one FP16 scale per
head. Query heads use weight `1 / sqrt(128)`. Padded heads have zero weight and code.

## Parameters

| Parameter | Direction | Meaning | Type | Layout |
| --- | --- | --- | --- | --- |
| query | Input | Normalized queries | BF16 | [T, H, 128] |
| rows | Input | Normalized compressed keys | BF16 | [T, 1, 128] |
| slots | Input | Physical slot per input row | INT32 or INT64 | [T], strided allowed |
| codes | Output | Packed queries | UINT8 | [T, Hpad, 64] |
| query scales, weights | Output | Per-head descales and weights | FP16 | [T, Hpad] |
| keys | In-place output | Packed key plane | UINT8 | [P, S, 1, 64] |
| scales | In-place output | Key descales | FP16 | [P, S, 1] |

## Constraints

Use the per-layer ModelSlim entry `<self_attn>.indexer.quant_type = QK_INT4_DYNAMIC`
to opt in. Leave the main attention recipe unchanged. Existing INT8 indexers
continue to use mode 2. Both ends of a KV transfer must use the same layout.
The integration requires PCP and DCP sizes of 1 and HiSparse disabled.
It requires CANN with signed INT4 support in the metadata and selection operators.

H is 1 to 64. Hpad is the smallest supported tile covering H (4, 8, 16, 32 or
64). Keys and scales occupy separate contiguous planes in a single allocation.
Each compressed key needs 66 bytes. CANN QuantLightningIndexerV2 tiling clears
`keyStride0` to zero in mode 7 when `key_dequant_scale` carries strides, which
misreads padded K page strides. The cache adapter rejects non-contiguous planes
before dispatch. The scatter skips negative and out-of-range slots. Valid slots
must be unique. The kernel uses device-side indexing and supports graph capture
and replay.

## Origin and Differences

This implementation shares the QSA INT8 rounding helper. It combines quantization
and byte packing in one Triton launch for each of the two operations. The
query and scatter variants specialize on head geometry and use runtime row counts.

## Test Cases

Run the single-card tests on A3 with a mode-7 CANN package.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py -k int4
```

The test compares packed bytes and scales with CPU calculations, exercises
non-contiguous slot mappings and checks selected groups against reference scores.
