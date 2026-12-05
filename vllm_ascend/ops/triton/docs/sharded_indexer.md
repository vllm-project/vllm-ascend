# DCP sharded indexer candidates and lengths

## Description

- **Function**: Pack local QLI candidates, select exact global Top-K or owner-local winners, and build local causal key lengths.
- **Formula**: For local ID x, global ID is `(x // I * P + r) * I + x % I`. Owner-local output keeps global winners satisfying `(id // I) % P == r`. Local prefix length is `L // (P*I)*I + clamp(L % (P*I) - r*I, 0, I)`.
- **Algorithm flow**: When both widths fit the sort tile, prepare score-descending/ID-ascending candidates; AllGather one query tile; then select global or owner-local winners. Global output with a non-power-of-two width above 512 skips presorting and uses native stable sorting: padded full-selection tiles increase graph latency. Larger shapes also normally use native sorting. A full 2048-element output retains bounded fused selection even with wider local inputs to avoid eager dispatch overhead. Both paths write every output slot including -1 padding. Local lengths derive from global causal prefixes on device.
- **Supported modes**: NPU eager and NPUGraph. A3/A5 share the implementation. Native FP32 and BF16 comparator inputs retain their original precision.

The shared API supports independent candidate and output widths without a model
name or device-model dispatch. Kimi is the current production caller; the input
and coordinate contracts also apply to future token-sharded indexers.

Kimi's sharded decode indexer and shared-index consumers use owner-local output
with PCP enabled as well. Prefill and mixed batches select from a complete KV
view and retain global indices; they bypass the decode output policy. The
producer, IndexCache and consuming layers must agree on coordinates for each
step, including MTP reuse.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| indices, scores | Input | Native local QLI candidates `[T,1,K_local]`, positive strides | INT32; FP32/BF16 | ND |
| world_size, rank, interleave | Attribute | DCP group geometry and token stripe width | int | Scalar |
| sort_candidates | Attribute | Establish comparator order before transport | bool | Scalar |
| fuse_sort | Attribute | Permit fused preparation for full FP32 tiles; global output retains native preparation. Other widths and BF16 use fusion. Defaults to True. | bool | Scalar |
| visible_lengths | Optional pack input | Per-query local causal prefix `[T]` or `[T,1]` on the candidate device. Zero masks the entire candidate row before reading it. Defaults to `None`. | INT32 | Contiguous ND |
| packed | Pack output / merge input | Exact global ID and FP32 score-bit pairs `[T,K_local,2]` per rank and `[P*T,K_local,2]` after gather | INT32 | Contiguous ND |
| rows, topk | Attribute | Query count and global winner count | int | Scalar |
| local_rank | Optional attribute | Owner-local output; None selects global coordinates | int/None | Scalar |
| presorted, owner_sharded | Attribute | Explicit sorted-order and per-source owner contracts | bool | Scalar |
| out | Optional output | Destination `[T,1,topk]`; may be a contiguous row slice | INT32 | ND |
| seq_lens, query_ends | Input | Global sequence lengths and cumulative query endpoints | INT32 | ND |
| key_lengths, visible_lengths | Output | Per-request local length and per-query local causal prefix | INT32 | ND |

## Constraints

- Sharded packing requires `0 <= local_idx < 2**20` for valid token IDs, for both BF16 and FP32 scores. Identity geometry (`world_size=1, rank=0, interleave=1`) supports every nonnegative INT32 ID, including `INT32_MAX`. `local_idx` is the token index within a rank before local-to-global mapping, not its position in the candidate array. Negative IDs remain invalid-candidate sentinels. Callers must guarantee this bound and that mapped global IDs fit INT32; the wrapper does not copy input values to the host for validation. This local-ID requirement is separate from the backend's global model-length bound below.
- DCP/stripe sizes are positive; all ranks use identical collective tile boundaries. The owning backend requires complete replicated indexer heads and `max_model_len <= 2**24` for exact FP32 ID comparison.
- K and K_local are independent nonnegative sizes. Non-power-of-two widths use masked padding. Distributed selection uses native stable sorting when either width exceeds the 2048-element sort tile, except for the full-output-tile case above; explicitly requested sorted packing merges bounded runs. The tile size bounds on-chip state and does not limit the requested K. Empty candidate arrays produce -1 outputs.
- Fused preparation uses one inline stable radix algorithm for BF16 and FP32, with 16 and 32 score-key bits respectively. The public wrapper rejects other score dtypes before allocation or launch; the kernel receives `SCORE_BITS` as a compile-time parameter. BF16 values widen exactly to FP32 for transport; FP32 scores retain all their bits.
- Owner-prefix merge requires `presorted=True`, `owner_sharded=True`, a valid local rank and widths fitting the sort tile. It supports unequal K_local and topk, and does not construct the global TopK result. Other calls use full selection. Native sorting uses reversible FP32 bit encodings of INT32 IDs and stable FP32 score sorting, followed by bounded output tiles for masking and owner compaction. The encoding preserves every nonnegative INT32 ID exactly and uses only normal finite FP32 values, avoiding numerical rounding and the slower native INT32 sort.
- Non-power-of-two rank tiles clamp padded peer addresses before masked loads; this prevents A3 GM faults without changing any valid peer or selection result.
- Invalid/nonfinite candidates do not enter the valid output prefix. By default the native DCP QLI entry pre-fills graph-padding rows with -1 IDs and -inf scores. A3 may skip initialization when the pack wrapper receives valid `visible_lengths`. Zero-length rows are masked before candidate loads and packing writes -1 IDs and -inf scores for them. Positive lengths leave per-candidate filtering to the ID and score checks. With `None`, packing uses its existing row bounds and candidate validity checks. Plain packing and fused sorting read candidate inputs without modifying them and preserve the collective layout.
- Packing writes a new contiguous buffer and never changes indices, scores or visibility inputs. Merge writes every element of `out` when supplied, or a newly allocated output otherwise; it does not mutate packed candidates. Length builders write their explicitly supplied metadata outputs.

## Origin and Differences

- **Origin**: DCP candidate exchange developed for token-sharded QLI.
- **Differences**: Exchanges exact candidates rather than token-history KV. Owner-local output removes a later remap; bounded sort tiles, owner-prefix search and grouped merge bound work without model, chip or K whitelists.

## Fused candidate sorting

The radix key orders scores descending and local IDs ascending. The local-to-global ID map is strictly increasing within a rank, so mapping IDs after sorting preserves the tie order. Signed zeros share one sorting key while the original score payload is retained. Invalid candidates receive a negative-infinity score and are written with ID -1.

Each least-significant-digit pass extracts ID bits first, followed by the encoded score bits. A native FP32 value sort orders a reversible bit encoding of `digit * BLOCK + position`; the position tag makes the pass stable. The encoding uses normal finite FP32 values to carry all 31 nonnegative INT32 bits without numerical rounding. BLOCK is the next power of two up to 2048. A 2048-element tile uses 11 position bits, leaving 20 digit bits. Decoding the sorted keys recovers the permutation, which gathers both scores and IDs before the next pass. Padding is masked on input and output.

Local IDs use a fixed 20-bit field under the input contract above. The logical key is `[descending score key | ascending local ID]`: 36 bits for BF16 and 52 bits for FP32. With K2048, the shared compile-time radix loop therefore takes two passes for BF16 or three for FP32. Identity geometry uses 31 ID bits. No per-row maximum-ID reduction or ID-width selection is needed. `SCORE_BITS` is supplied by the wrapper, so dtype selection adds no per-row branch.

The wrapper keeps grid selection outside the kernel. A single candidate uses plain packing. Full FP32 tiles retain native stable preparation for global output or when the existing 75% vector-core occupancy or merge-work threshold is unmet. The three-pass radix alternative increases graph latency for small batches and for large global-output batches; the owner-output route retains its established eager benefit. This preference applies only to non-identity local IDs, which fit exactly in numerical FP32; identity packing retains the 31-bit radix keys. BF16, Top512 and other sorted widths use fusion. The policy is shared across devices.

For wider inputs, Merge Path partitions the output into 256-element tiles. Two boundary searches identify each tile's input slices; contiguous pair loads bring those slices on chip, and per-output searches use resident buffers before a contiguous write. Equal pairs in the left run precede the right run, preserving score payload order, including signed zeros. Programs own disjoint output tiles, and successive launches supply synchronization between merge levels. Distributed selection skips this local presort for large shapes, avoiding its extra merge before native global selection. The presort decision depends on both host widths and output mode; full-output-tile selection has the exception described above. No device-model dispatch is added.

The full-selection merge disables V2 auto-vectorization for sub-2048 tiles in its loop-carried compare/exchange network. The default lowering produces incorrect values for 512/1024-element tiles on the tested A5 CANN 9.2.1 B201 and 9.3 runtimes; the standalone gather is correct. The shape-based compiler policy is shared across devices and applies to both grouped and final merge launches; 2048-element tiles retain the default lowering.

Native selection marks every invalid ID or nonfinite score with a +inf ID key before sorting. Selected keys therefore encode validity as well as the exact ID, so finalization needs no score buffer. Owner selection compacts full 2048-element output tiles and sizes the final tile to the remaining elements, with a minimum of eight INT32 lanes (32 bytes). Four-lane decoded compaction loses payloads on the tested A3 compiler even with V2 vectorization disabled; eight or more lanes preserve them. This avoids another full-width position sort at boundaries such as K2049 and K2051. Each tile initializes its output region before appending retained winners, preserving the compacted prefix and -1 padding on repeated graph replay.

After native score sorting, selected ID keys are gathered from contiguous source tiles of up to 16384 elements using on-chip gathers, with up to 2048 outputs per tile. Global output also decodes keys and writes padding in that launch. Owner output gathers each tile inside its compaction kernel, eliminating a separate launch and selected-key buffer. Every output tile scans its source row, so dispatch bounds the total padded source reads per row to 256 KiB for owner output or 1536 KiB for global output. Larger scans retain native gather; global finalization then uses independent 256-element column tiles. The bounds reflect the measured crossover on both tested devices: owner tiles process a row sequentially, while global tiles can run independently. They bound repeated traffic without restricting supported widths or identifying the chip model.

The owner search considers at most min(topk, K_local) candidates per rank: a candidate below that prefix already has topk better candidates on its own rank. It finds the largest local prefix whose candidates have fewer than topk predecessors across all ranks. Large owners locate the invalid suffix and scan/output in bounded tiles. Runtime row counts do not specialize kernels; score width, strides, topology, tile size and fixed binary-search bounds do. There is no device-to-host query or rank-local decision about collective boundaries. This change adds no new warmup entry.

## JIT specialization

The public wrappers own dispatch and launch geometry. Host shapes determine the
selected path identically on all ranks; candidate values do not select kernels.
`K_local` and `topk` are independent nonnegative host integers, not model presets.

| Kernel family | Compile-time domains and reasons | Runtime values |
| --- | --- | --- |
| Plain and sorted pack | Candidate width, positive input strides, positive world/interleave and rank, sort tile, radix bit/pass counts; these determine addresses, vector layouts and fixed sorting stages | Row count is `do_not_specialize`; scores, IDs and visibility contents are data |
| Sorted-run merge | Width, run width, 256-element output tile and derived search bounds; these determine bounded resident buffers and searches | Row count is `do_not_specialize` |
| Fused selection and owner-prefix merge | Candidate/output widths, topology, grouped/presorted mode, power-of-two vector/rank tiles and fixed search bounds | Row count is `do_not_specialize` |
| Native-path unpack, gather and finalization | Row widths, topology for owner remapping, bounded gather/output tiles; optional order pointer distinguishes fused and separate gathering | Explicit row counts are `do_not_specialize`; independent global tiles use the launch grid for rows |
| Length builders (unchanged by this optimization) | Topology, power-of-two request tiles and derived search bounds | Request/row counts are `do_not_specialize`; sequence lengths and query ends are data |

BF16/FP32 score pointers create separate signatures. Optional visibility/order
arguments create `None` and pointer variants. Pointer alignment classes and
compiler options can also create variants; in particular, the sub-2048 full
selection uses the vectorization setting described above. Changing only tensor
contents or a launch grid does not create a variant. Changing rows can still
change a wrapper's chosen path or a separately passed stride, so a dynamic row
count alone does not guarantee zero compilation during serving.

The fixed tile cap bounds resident state, not the number of possible widths.
New widths, strides, topology, dtype, optional-input mode, alignment, source or
compiler/target versions can require a new specialization. No model-specific
warmup or speculative width whitelist is added. The PR must report observed
shapes/signatures and actual compilation versus cache reuse separately for
startup and serving on a real model workload; operator replay tests alone do
not establish this model-level gate.

## Test Cases

Representative shapes include Top512 at T1/T32 with DCP2/4 and Kimi Top2048 at T48/T128 with DCP8/16. Top512 and other widths provide generic interface coverage. Shared tests cover multiple sorted runs, unequal K_local, partial tiles, non-power-of-two DCP, ties, near-ULP scores, invalid owners, strided input, exact score bits, the sharded local-ID limit `2**20 - 1`, full INT32 identity IDs across merge levels, wide native gathering/finalization and changing-input graph replay. Candidate indices and packed payloads must exactly match independent CPU stable sorting; model-level accuracy and throughput require separate evaluation. BF16 and FP32 tests poison empty-history and padding rows and change their visibility on graph replay. The QLI accuracy tests cover A3 BF16 output with initialization enabled and disabled.

```bash
pytest -q tests/ut/attention/test_sharded_indexer.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dcp_candidates.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_candidate_radix.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dcp_pre_post.py -k local_lengths
torchrun --nproc_per_node=4 -m pytest --noconftest -q tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_sfa_dcp.py -k distributed_topk
```
