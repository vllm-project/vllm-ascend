# minimax_dspark_qknorm_rope_cache

## Description

- **Function**. Prepare draft K and optionally Q after the MiniMax M3.1 Flash QKV projection. Write rotated K and unmodified V directly into paged caches.
- **Formula**. For each Q or K head compute `z = bf16(x * rsqrt(mean(x²) + 1e-6) * gamma)` with `gamma = 1 + weight`. For the first two 32-element slices a and b, return `bf16([a*cos - b*sin, b*cos + a*sin, z[64:]])`.
- **Algorithm flow**. One program handles four K/V heads per row. Query mode adds two groups of 32 query heads. Use a compensated FP32 reciprocal square root and preserve the BF16 rounding boundary before partial NeoX RoPE.
- **Supported modes**. Automatic for MiniMax M3.1 Flash on Ascend A5 with TP1 and full decode graphs, without a KV transfer connector or context parallelism. The quantized context projection uses the K/V path. The FlashAttention query path also produces Q.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Packed projection, N rows | BF16 | [N, 9216], unit inner stride |
| kg, qg | Input | Effective K and optional Q norm scales | BF16 | [128], contiguous |
| table | Input | Concatenated cosine and sine | BF16 or FP32 | [positions, 64], contiguous |
| pos, slots | Input | Position and flattened cache slot per token | int32 or int64 | At least N elements |
| kc, vc | In/out | Separate paged key and value caches | BF16 | [pages, page size, 4, 128], dense head dimensions |
| return value | Output | Rotated queries when qg is present, otherwise None | BF16 | [N, 8192], contiguous |
| EPS, TILE | Kernel constants | Norm epsilon and query heads per program | float, int | 1e-6, 32 |

## Constraints

All tensors must be on the same NPU. Supply valid positions and unique non-padding destination slots. Invalid positions or out-of-range slots suppress cache writes. Negative slots represent padding. The context writer falls back during Dynamo tracing. The query custom op resolves the current layer and attention plan at execution time and keeps the cache write ordered before the cache read. Dummy runs, padded query batches, BNSD caches, V scaling and shared KV use the original path. Explicit eager drafting uses the original model implementation.

## Origin and Differences

The Ascend kernel combines Gemma RMSNorm, partial RoPE and cache scatter for the DSpark layout. It skips the Q loads in context mode and consumes the original projection without unpacking it into separate contiguous buffers.

## Test Cases

```bash
pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_dspark_fusions.py -k "qknorm_rope_cache or query"
```

Compare against NPU RMSNorm, Triton RoPE and native cache scatter, including a page boundary, skipped slots and a single token.
