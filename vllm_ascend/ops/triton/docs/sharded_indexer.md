# DCP sharded indexer candidates and lengths

## Description

- **Function**: Pack local QLI candidates, select exact global Top-K or owner-local winners, and build local causal key lengths.
- **Formula**: For local ID x, global ID is `(x // I * P + r) * I + x % I`. Owner-local output keeps global winners satisfying `(id // I) % P == r`. Local prefix length is `L // (P*I)*I + clamp(L % (P*I) - r*I, 0, I)`.
- **Algorithm flow**: Fuse score-descending/ID-ascending sorting, invalid masking and packing; AllGather one query tile; search the owner's exact winning prefix and directly write local indices. Qwen and Kimi use this shared path for every K. The global-output API merges sorted candidates instead. Both modes write every output slot including -1 padding. Local lengths derive from global causal prefixes on device.
- **Supported modes**: NPU eager and NPUGraph. A3/A5 share the implementation. Native FP32 and BF16 comparator inputs retain their original precision.

Kimi's sharded decode indexer and shared-index consumers use owner-local output
with PCP enabled as well. Prefill and mixed batches select from a complete KV
view and retain global indices; they bypass the decode output policy. The
producer, IndexCache and consuming layers must agree on coordinates for each
step, including MTP reuse.

QSA's bounded compressed-history loop also uses `pack_local_candidates` with
identity geometry (`world=1, rank=0, interleave=1`). It sorts at most 2K global
ID/score pairs and keeps K for the next chunk, without communication or AICPU
integer sorting. Identity geometry retains all nonnegative INT32 IDs through
bit-preserving payload gathers and a 31-bit radix key. Normal distributed
geometry retains its existing local-ID bound and specialization.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| indices, scores | Input | Native local QLI candidates `[T,1,K_local]`, positive strides | INT32; FP32/BF16 | ND |
| world_size, rank, interleave | Attribute | DCP group geometry and token stripe width | int | Scalar |
| sort_candidates | Attribute | Fuse sorting with packing to establish comparator order | bool | Scalar |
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
- K and K_local are independent nonnegative sizes. Non-power-of-two widths use masked padding; widths above the 2048-element sort tile use bounded sorted runs and pairwise merges. The tile size bounds on-chip state and does not limit the requested K. Empty candidate arrays produce -1 outputs.
- Fused preparation uses one inline stable radix algorithm for BF16 and FP32, with 16 and 32 score-key bits respectively. The public wrapper rejects other score dtypes before allocation or launch; the kernel receives `SCORE_BITS` as a compile-time parameter. BF16 values widen exactly to FP32 for transport; FP32 scores retain all their bits.
- Owner-prefix merge requires `presorted=True`, `owner_sharded=True` and a valid local rank. It supports unequal K_local and topk, and does not construct the global TopK result. Other calls use full selection, with bounded hierarchical merges for large output widths.
- Non-power-of-two rank tiles clamp padded peer addresses before masked loads; this prevents A3 GM faults without changing any valid peer or selection result.
- Invalid/nonfinite candidates do not enter the valid output prefix. By default the native DCP QLI entry pre-fills graph-padding rows with -1 IDs and -inf scores. A3 may skip initialization when the pack wrapper receives valid `visible_lengths`. Zero-length rows are masked before candidate loads and packing writes -1 IDs and -inf scores for them. Positive lengths leave per-candidate filtering to the ID and score checks. With `None`, packing uses its existing row bounds and candidate validity checks. Plain packing and fused sorting read candidate inputs without modifying them and preserve the collective layout.
- The two packing kernels mark their runtime row count with `do_not_specialize`. K, topology, strides and sorting tiles are compile-time parameters. `None` and the INT32 pointer use separate specializations. Changing only length values on replay does not create another specialization, but row-slice pointer alignment can affect the cache key. Length-builder kernels keep row/request counts dynamic and specialize on power-of-two tiles and binary-search step counts. Black-box compilation counts and hardware/model validation belong in the PR evidence.

## Origin and Differences

- **Origin**: DCP candidate exchange developed for token-sharded QLI.
- **Differences**: Exchanges exact candidates rather than token-history KV. Owner-local output removes a later remap; bounded sort tiles, owner-prefix search and grouped merge bound work without model, chip or K whitelists.

## Fused candidate sorting

The radix key orders scores descending and local IDs ascending. The local-to-global ID map is strictly increasing within a rank, so mapping IDs after sorting preserves the tie order. Signed zeros share one sorting key while the original score payload is retained. Invalid candidates receive a negative-infinity score and are written with ID -1.

Each least-significant-digit pass extracts ID bits first, followed by the encoded score bits. A native FP32 value sort orders `digit * BLOCK + position`; the position tag makes the pass stable. BLOCK is the next power of two up to 2048. A 2048-element tile uses 11 position bits, leaving 13 digit bits within FP32's 24-bit significand. The resulting permutation gathers both scores and IDs before the next pass. Padding is masked on input and output.

Local IDs use a fixed 20-bit field under the input contract above. The logical key is `[descending score key | ascending local ID]`: 36 bits for BF16 and 52 bits for FP32. With K2048, the shared compile-time radix loop therefore takes three passes for BF16 or four for FP32. No per-row maximum-ID reduction, ID-width selection or large-ID comparison fallback is needed. `SCORE_BITS` is supplied by the wrapper, so dtype selection adds no per-row branch.

The wrapper keeps grid selection outside the kernel. Every sorted pack uses fusion, including small batches and Top512. For wider inputs, stable binary searches find each candidate's position in a pair of sorted runs. Equal pairs in the left run precede the right run, so all scatter destinations are distinct and score payload order is preserved. Successive launches supply synchronization between merge levels. The same merge kernel supports row-major local runs and rank-major global runs. Unsorted global input is normalized with the same radix kernel, using 24 ID bits for already mapped global IDs.

The owner search considers at most min(topk, K_local) candidates per rank: a candidate below that prefix already has topk better candidates on its own rank. It finds the largest local prefix whose candidates have fewer than topk predecessors across all ranks. Large owners locate the invalid suffix and scan/output in bounded tiles. Runtime row counts do not specialize kernels; score width, strides, topology, tile size and fixed binary-search bounds do. There is no device-to-host query or rank-local decision about collective boundaries. This change adds no new warmup entry.

## Test Cases

Deployment shapes include Qwen Top512 at T1/T32 with DCP2/4, and Kimi Top2048 at T48/T128 with DCP8/16. Shared tests cover generic K, multiple sorted runs, unequal K_local, partial tiles, non-power-of-two DCP, ties, near-ULP scores, invalid owners, strided input, exact score bits, the local-ID limit `2**20 - 1`, large mapped global IDs and changing-input graph replay. Candidate indices and packed payloads must exactly match independent CPU stable sorting; model-level accuracy and throughput require separate evaluation. BF16 and FP32 tests poison empty-history and padding rows and change their visibility on graph replay. The QLI accuracy tests cover A3 BF16 output with initialization enabled and disabled.

```bash
pytest -q tests/ut/attention/test_sharded_indexer.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dcp_candidates.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_candidate_radix.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dcp_pre_post.py -k local_lengths
torchrun --nproc_per_node=4 -m pytest --noconftest -q tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_sfa_dcp.py -k distributed_topk
```
