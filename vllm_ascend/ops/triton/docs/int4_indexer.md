# Qwen QSA INT4 indexer

## Description

`prepare_qli_int4_query` packs queries for CANN QuantLightningIndexerV2 on Atlas A3.
`qsa_compress_groups_with_ratio` can write signed INT4 keys directly to the cache.
The standalone store uses `store_qli_int4_keys`. The operator selects compressed groups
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
| scales | In-place output | Key descales | FP16 | [P, S, 1, 1] in the cache, [P, S, 1] for CANN |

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

Query preparation and both key stores use the same row quantizer. It reads all
128 channels together, reduces once per head and splits adjacent rounded codes
into pairs. For unpadded 4- or 8-head queries, complete 16-head tiles can span
tokens. Each head keeps its own scale and weight. Other shapes retain token
boundaries to keep padding local.

For eligible BF16 D128 input with 64 rotary channels, the compression kernel
pools the group, applies RMSNorm and RoPE or interleaved [11, 11, 10] MRoPE,
then packs the result directly into the two cache planes. Each step preserves
the standalone BF16 rounding boundaries. The two grid axes cover groups and
offsets within a group. Programs without a valid destination exit before pooling.
The raw ring is updated separately after all readers finish. Incompatible rotary
layouts keep the standalone store.

## Test Cases

Run the single-card tests on A3 with a mode-7 CANN package.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py -k int4
```

The tests compare packed bytes, scales and weights with CPU calculations and
check selected groups against reference scores. Fused and standalone stores
must agree exactly across ring wraparound, page boundaries, strided slots and
invalid destinations, including untouched guard pages.
