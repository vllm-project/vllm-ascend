# PoolKeyIndexer for GLM-5.3-Flash decode

## Description

- **Function** Select visible four-token pools from the FP8 indexer cache and expand them into token indices for sparse attention.
- **Formula** For each complete pool, sum `weight[h] * relu(dot(query[h], key))` across heads using the query and key descales. Keep up to 512 pools and append the incomplete causal tail.
- **Algorithm flow** A vector kernel combines query descales with head weights. The Score kernel divides request histories across 32 Cube cores. `T.dual_copy` transfers FP32 products from L0C to the two paired vector subcores for reduction. Select reads the FP32 scores from global memory, ranks pools and writes packed token IDs directly to the model buffer.
- **Supported products** Ascend 950PR and 950DT.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query`, `weights` | Input | Projected queries and per-head weights | BF16 or FP16 queries, weights cast to BF16 | [T, 32, 128], [T, 32] |
| `key`, `scale` | Input | Bound physical pages and per-pool scales | FP8 E4M3FN, FP32 | [P, S, 1, 128], [P, S] or [P, S, 1, 1] |
| `table`, `block_size` | Input, attribute | Request page IDs and pooled rows per table entry | INT32, integer | [B, C], scalar |
| `ends`, `positions` | Input | Cumulative query ends and absolute positions | INT64 | [B], [T] |
| `output` | Output | Caller-owned packed token IDs, valid until the next buffer update | INT32 | [T, 2056] or [T, 2176] |

## Constraints

[The backend](../../../attention/indexer_kpool.py) uses the existing cache writer for every step, including draft steps that reuse top-k. Only replicated decode with PCP and DCP sizes of one can use TileLang. Prefill, mixed batches, batch-invariant execution and disabled JIT warmup retain the native path.

The model uses 32 query heads of width 128, pool size 4 and token top-k 2048. All tensors share one device. Pages contain 16, 32, 64 or 128 pools with contiguous rows. K and scale pages can have different padded strides. Each physical page covers a whole number of consecutive table subpages. Negative page IDs are invalid. The selector fills unused columns and padded rows with `-1`. The logical result has 2051 columns. HiSparse keeps the full padded width.

A device-local wrapper registers at model construction. Warmup reads the bound K and scale strides. Score specializes on page size and the two page strides. Select specializes on page size, split count, histogram use and output pitch. A split selection also warms its merge kernel. Request counts, boundaries and positions stay dynamic during ACL graph replay. This path uses the existing attention graph boundary and adds no separate `torch.compile` operator.

The score workspace is bounded at 256 MiB and reused across chunks. At 128K context, 360 rows use 45 MiB. Short tables below 4096 pools use a streaming scan. A histogram tile holds 33280 scores. Longer rows may split over four or eight vector workers when there are enough idle workers and enough scores beyond the first tile to cover merging partial results.

On an unsupported layout or a missing specialization, `select_pools` returns false before writing any indices. The backend runs CANN selection once on the updated cache. No runtime compilation or second cache write is needed.

## Origin and Differences

The [native KeyPool implementation](../../keypool.py) owns the compressed cache and rollback state. TileLang replaces only the retrieval and packing steps. Ties and small floating-point differences near the cutoff can change selected pool IDs.

## Test Cases

[Dispatch tests](../../../../tests/ut/models/test_glm5next_kpool_model_backend.py) check write order, selection hits, fallback and shared top-k. [Warmup tests](../../../../tests/ut/ops/tilelang/test_pool_key_indexer.py) check executor reuse and misses. The [device tests](../../../../tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_pool_key_indexer.py) compare selected scores against FP32 ranking after quantization with `atol=3e-4` and `rtol=2e-5`. They check index expansion, tails, padding and guard rows exactly.

```bash
pytest -q tests/ut/ops/tilelang/test_pool_key_indexer.py tests/ut/models/test_glm5next_kpool_model_backend.py
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_pool_key_indexer.py
```

## Example

With 60 requests and five speculative tokens, the target scores 360 query rows. Each row can select 512 complete pools and append up to three tail tokens. A draft step that shares the existing indices updates the cache and skips retrieval.
