# DCP sharded indexer candidates and lengths

## Description

- **Function**: Pack local QLI candidates, select exact global Top-K or owner-local winners, and build local causal key lengths.
- **Formula**: For local ID x, global ID is `(x // I * P + r) * I + x % I`. Owner-local output keeps global winners satisfying `(id // I) % P == r`. Local prefix length is `L // (P*I)*I + clamp(L % (P*I) - r*I, 0, I)`.
- **Algorithm flow**: Mask invalid candidates; optionally sort by score descending and ID ascending; map IDs and pack score bits; AllGather one tile; merge globally or search the owner's exact winning prefix; write every output slot including -1 padding. Local lengths derive from global causal prefixes on device.
- **Supported modes**: NPU eager and NPUGraph. A3/A5 share the general implementation. Native INT8 sparse QLI also enables a bounded BF16 path on A3. Native FP32 and BF16 comparator inputs retain their original precision.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| indices, scores | Input | Native local QLI candidates `[T,1,K_local]`, positive strides | INT32; FP32/BF16 | ND |
| world_size, rank, interleave | Attribute | DCP group geometry and token stripe width | int | Scalar |
| sort_candidates, fuse_sort | Attribute | Establish comparator order; permit workload-based fused preparation | bool | Scalar |
| max_local_tokens | Optional attribute | Exclusive upper bound on unique valid local IDs from native QLI. Defaults to None. | int/None | Scalar |
| visible_lengths | Optional pack input | Per-query local causal prefix `[T]` or `[T,1]` on the candidate device. Zero masks the entire candidate row before reading it. Defaults to `None`. | INT32 | Contiguous ND |
| packed | Pack output / merge input | Exact global ID and FP32 score-bit pairs `[T,K_local,2]` per rank and `[P*T,K_local,2]` after gather | INT32 | Contiguous ND |
| rows, topk | Attribute | Query count and global winner count | int | Scalar |
| local_rank | Optional attribute | Owner-local output; None selects global coordinates | int/None | Scalar |
| presorted, owner_sharded | Attribute | Explicit sorted-order and per-source owner contracts | bool | Scalar |
| out | Optional output | Destination `[T,1,topk]`; may be a contiguous row slice | INT32 | ND |
| seq_lens, query_ends | Input | Global sequence lengths and cumulative query endpoints | INT32 | ND |
| key_lengths, visible_lengths | Output | Per-request local length and per-query local causal prefix | INT32 | ND |

## Constraints

- The current supported candidate input contract requires `0 <= local_idx < 2**20` for valid token IDs, for both BF16 and FP32 scores. `local_idx` is the token index within a rank before local-to-global mapping, not its position in the K-candidate array. Negative IDs remain invalid-candidate sentinels. Callers must guarantee this bound; the wrapper does not perform a runtime range validation. This local-ID requirement is separate from the backend's global model-length bound below.
- DCP/stripe sizes are positive; all ranks use identical collective tile boundaries. The owning backend requires complete replicated indexer heads and `max_model_len <= 2**24` for exact FP32 ID comparison.
- K2048 has fused preparation/merge. Other supported K values retain native stable sorting. General fused preparation uses an inline stable radix algorithm for BF16 and FP32, with 16 and 32 score-key bits respectively. The public wrapper rejects other score dtypes before allocation or launch; the kernel receives `SCORE_BITS` as a compile-time parameter. BF16 values widen exactly to FP32 for transport; FP32 scores retain all their bits.
- Local/global K16 also uses the merge kernel when all gathered candidates fit its 2048-entry bound. It sorts all ranks in one power-of-two tile, without device-name restrictions.
- Owner-prefix merge requires `presorted=True`, `owner_sharded=True`, `K_local=topk=2048`, and a valid local rank. Other calls use full selection.
- Native INT8 sparse QLI on A3 with T8, DCP16, K2048 and interleave 768 uses 128-candidate tiles for owner-prefix search. A tile contributes all 128 entries exactly when its last entry beats the pivot. Each iteration counts these tiles across peers and compares individual candidates only in the next tile. Fully better peers use a clamped last-tile address and contribute no residual. The owner contributes its pivot index once. The rank vector has 16 entries and needs no padded addresses for this shape. This adds a tile-size specialization and leaves collective sizes unchanged.
- For other shapes with up to 24 DCP ranks, owner-prefix merge skips peers whose first sorted candidate is invalid. The active-rank mask is exact in FP32 and is computed once per row. Candidate exchange and the comparison rules are unchanged.
- Non-power-of-two rank tiles clamp padded peer addresses before masked loads; this prevents A3 GM faults without changing any valid peer or selection result.
- Invalid/nonfinite candidates do not enter the valid output prefix. By default the native DCP QLI entry pre-fills graph-padding rows with -1 IDs and -inf scores. A3 may skip initialization when the pack wrapper receives valid `visible_lengths`. Zero-length rows are masked before candidate loads and packing writes -1 IDs and -inf scores for them. Positive lengths leave per-candidate filtering to the ID and score checks. With `None`, packing uses its existing row bounds and candidate validity checks. Plain packing, separate sorting and fused sorting read candidate inputs without modifying them and preserve the collective layout.
- Packing and sort-input kernels mark their runtime row count with `do_not_specialize`. K, topology, strides and sorting tiles are compile-time parameters. `None` and the INT32 pointer use separate specializations. Changing only length values on replay does not create another specialization, but row-slice pointer alignment can affect the cache key. Length-builder kernels keep row/request counts dynamic and specialize on power-of-two tiles and binary-search step counts. Black-box compilation counts and hardware/model validation belong in the PR evidence.

## Origin and Differences

- **Origin**: DCP candidate exchange developed for token-sharded QLI.
- **Differences**: Exchanges exact candidates rather than token-history KV. Owner-local output removes a later remap; occupancy-based preparation and grouped merge bound work without chip-model dispatch.

## Fused candidate sorting

For contiguous INT32 IDs and BF16 scores at K2048 with one to eight rows, native owner-local QLI can sort and pack each row in one program. For model length `L`, stripe width `I` and world size `P`, rank zero has the largest possible local prefix, `L // (P*I)*I + min(L % (P*I), I)`. The wrapper requires this bound to be at most 16384. A missing or larger bound keeps the original path. The launch uses host metadata only.

One ascending FP32 value sort orders the 14-bit local ID below a descending BF16 score code. An even bias moves every finite code into the positive normal FP32 range. Zero uses two adjacent codes, with the original sign as the bit below the ID. This preserves both the ID order of ties and the FP32 payload of each signed zero. Native QLI returns unique valid token IDs within a row. The kernel reconstructs the existing pair of INT32 words before the collective. Grid size follows the row count. K, rank, world size and stripe width specialize the kernel.

The radix key orders scores descending and local IDs ascending. The local-to-global ID map is strictly increasing within a rank, so mapping IDs after sorting preserves the tie order. Signed zeros share one sorting key while the original score payload is retained. Invalid candidates receive a negative-infinity score and are written with ID -1.

Each least-significant-digit pass extracts ID bits first, followed by the encoded score bits. A native FP32 value sort orders `digit * BLOCK + position`; the position tag makes the pass stable. With K2048, 11 position bits leave 13 digit bits within FP32's 24-bit significand. The resulting permutation gathers both scores and IDs before the next pass.

Local IDs use a fixed 20-bit field under the input contract above. The logical key is `[descending score key | ascending local ID]`: 36 bits for BF16 and 52 bits for FP32. With K2048, the shared compile-time radix loop therefore takes three passes for BF16 or four for FP32. No per-row maximum-ID reduction, ID-width selection or large-ID comparison fallback is needed. `SCORE_BITS` is supplied by the wrapper, so dtype selection adds no per-row branch.

The wrapper keeps grid selection and routing outside the kernel. Radix fusion requires K2048, at least 75% as many rows as vector cores, and enough downstream merge levels to amortize local sorting. Other workloads keep separate sorting and packing. Runtime `num_rows` does not specialize the fused kernel; score width, strides, topology and block size do. The single-sort path uses the same warmup shapes.

## Test Cases

The single-sort tests cover every BF16 bit pattern, signed zero, masked rows and the 14-bit ID limit. Actual K2048 deployment shapes include T8/DCP16, T48/DCP16 and T128/DCP8. Shared tests also cover generic K, partial tiles, non-power-of-two DCP, ties, near-ULP scores, invalid owners, strided input, exact score bits, the local-ID limit `2**20 - 1`, large mapped global IDs and changing-input graph replay. BF16 and FP32 tests poison empty-history and padding rows and change their visibility on graph replay. The QLI accuracy tests cover A3 BF16 output with initialization enabled and disabled.

```bash
pytest -q tests/ut/attention/test_sharded_indexer.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dcp_candidates.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_candidate_radix.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dcp_pre_post.py -k local_lengths
```
