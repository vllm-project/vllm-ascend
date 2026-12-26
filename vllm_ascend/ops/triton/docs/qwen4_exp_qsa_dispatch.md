# Qwen4Exp QSA dispatch support kernels

## Description

| Request | Attention path |
| --- | --- |
| BF16 prefill with a request plan | Union GBSA |
| INT8 C8 on a dedicated producer, D256 with FP16 or BF16 queries and outputs and no PCP | Read INT8 pages with Union GBSA mode 7 and static V and probability scales |
| MXFP8 prefill on a dedicated KV producer with a request plan | Read the original MXFP8 pages with Union GBSA mode 6 |
| MXFP4 prefill on a dedicated KV producer on Ascend 950 | Read the original packed MXFP4 pages with Union GBSA mode 4 |
| MXFP4 or MXFP8 on a consumer, combined role or standalone engine | Read packed pages directly with GBSA mode 4 or 6 respectively, including prompt tails and local prefill |
| Direct attention, including decode-only graph replay | Standard GBSA with BF16, [A5 MXFP8](qsa.md), or Ascend 950 MXFP4 inputs |

- **Packing**: the indexer selects 2048 tokens in groups of four. A compact row therefore contains 512 complete-group IDs followed by three residual-token slots. `pack_qsa_group_indices_npu` writes the complete groups and reconstructs up to three visible residual tokens. `-1` denotes an invalid lane.
- **Standard GBSA preparation**: `prepare_qsa_gbsa_inputs` compacts valid complete-group IDs, replicates them per KV head, and gathers the request block-table row. By default, padded group tiles of at least 32 lanes sort the valid prefix in ascending order; smaller tiles and `sort_complete_groups=False` preserve selection order. Sparse indices and counts describe complete groups only. GBSA uses `residual_block_mode=1` to include the residual tail implicitly.
- **Strided sorting input**: when sorting is enabled and compact-index columns are non-contiguous, `_copy_qsa_compact_rows_kernel` first copies the logical rows into a temporary contiguous device buffer. This avoids incorrect sort lowering for strided loads. Contiguous inputs and sorting-disabled calls retain the original single preparation launch. Inputs, dtype and device are unchanged; no persistent workspace or PyTorch computation fallback is introduced.
- **MTP selection reuse**: when `skip_topk=True`, the compact buffer supplies the complete-group IDs and residual-token positions saved at draft step 0. Standard GBSA preparation derives the effective visible length from these saved tail slots. The caller reuses the same compact buffer while query positions and sequence lengths advance.
- **Shared Union preparation.** After the worker builds the cache metadata, `AscendQSAMetadataBuilder.prepare_step_metadata()` prepares the query boundaries, KV lengths, block tables, and candidate scan counts once per Union batch. QSA layers reuse these values for the current step.
- **Multi-request batching.** Prefill requests with contiguous query rows can share one GBSA call. Groups contain up to eight query rows and stay within a single request.
- **Per-layer Union preparation.** Each QSA layer passes its candidate block IDs, the shared scan counts, and the Q/KV lengths to CANN `union_sparse_gen`. CANN returns the Union block IDs, block counts, and exact causal mask, including the visible tokens in a partial tail block.

## Parameters

The [GBSA input wrapper](../qwen4_exp/gbsa_input_preparation.py) takes tensors
on one NPU and a positive integer `num_kv_heads`. The table describes the
default per-query outputs. The optional packed layout reuses request metadata.

| Tensor | Direction | Shape | Dtype/layout |
| --- | --- | --- | --- |
| compact group indices | input | `[query_rows, groups + 3]` | int32/int64, strided 2-D; values fit INT32 |
| query positions | input | `[query_rows]` | int32/int64; values fit INT32 |
| sequence lengths | input | `[requests]` | int32/int64; packing honors the element stride |
| token-to-request map | input | `[query_rows]` | int32/int64 |
| block table | input | `[requests, pages]` | int32, arbitrary positive row/column stride |
| `query_start_loc` | optional input | `[requests + 1]` | int64 cumulative offsets for packed queries |
| `used_q_out` | optional in-place output | `[requests]` | contiguous int32 on the same NPU |
| `saved_row_lengths` | optional attribute | scalar | bool, defaults to False |
| GBSA sparse indices | output | `[kv_heads, query_rows, groups]` | int32, valid prefix defined by sparse counts |
| GBSA sparse counts | output | `[kv_heads, query_rows]` | int32, complete-group counts only |
| effective visible lengths | output | `[query_rows]` | int32, passed to GBSA as `seqused_kv` |
| cumulative query lengths | output | `[query_rows + 1]` | int64, one query per GBSA row |
| per-query block table | output | `[query_rows, pages]` | same dtype as the input block table, contiguous |

Without offsets, each query becomes a separate GBSA row. With offsets, the
wrapper returns the original query boundaries and request block table.
Normally it also returns the input sequence lengths. The single-query MXFP8
draft path can set `saved_row_lengths=True` to keep the request table and
write effective lengths to a separate vector of the same dtype as the input.
This requires one query per request in request order. The caller must treat
aliased outputs as read-only.

For packed MXFP8 queries without a supplied `seqused_q`, the model can
provide a separate writable `used_q_out` vector. This requires contiguous
query offsets, INT32 sequence lengths, at least one physical row per
request on average, and `saved_row_lengths=False`. The first `requests`
programs each write one element, independent of token ownership, including
zero spans. The exact reference is
`torch.minimum(query_start_loc.diff().int(), seq_lens)`. Existing supplied
lengths are preserved. Short batches and strided offsets use the existing
fallback. Union prefill does not invoke this packed path.

`WRITE_USED_Q` adds a boolean specialization, not a variant for each
request count. The caller allocates one INT32 per request in place of the
unfused length result. No additional persistent workspace is required.

The Qwen3.8 LightningIndexer ABI fixes `token_topk=2048`, `compress_ratio=4`, and therefore `groups=512`. Each page holds 128 tokens.
Group IDs, tail positions, query positions and sequence lengths must fit INT32 even when their input tensors use INT64. Request IDs must address an existing request; negative indexing follows Torch semantics.

The first `groups` entries in each compact row are group IDs; the final three entries are token positions, with `-1` marking unused tail slots. Let `current_visible = min(max(position + 1, 0), request_length)`. Tail slots are valid when their token positions are nonnegative and below `request_length`. If any are valid, preparation sets the effective visible length to `max(valid_tail_token + 1)`; otherwise it uses `floor(current_visible / 4) * 4`. Complete-group IDs must be nonnegative and less than `floor(effective_visible / 4)` to count as valid.

Only the first `sparse_count[head, row]` output indices may be consumed. The sorting path fills the remaining entries with `-1`; the selection-order path leaves the invalid suffix unspecified. Full-group IDs can be noncontiguous. The effective visible length defines the boundary used for group validity and implicit residual selection; sparse counts give the number of selected complete groups.

### Ascend 950 QSA MXFP4 pages

The QSA cache stores two E2M1 values per byte, with the even channel in the low nibble.
Each 128-token K page occupies consecutive bytes, followed by the corresponding V page.
Consecutive K pages (or V pages) can be farther apart when a shared GDN state needs extra space.
The block table continues to index the 128-token pages. K and V scales use separate contiguous storage.
GBSA decode uses logical head dimension 192 or 256 for metadata, attention scaling and output.
Its mode 4 takes E8M0 scales for every group of 32 Q/K channels and a calibrated scale for each V channel.
The V scale is constant across tokens and repeated in each page's scale storage.

`quantize_qsa_mxfp4` packs Q/K for GBSA and LightningIndexerV2 at head widths 128, 192, and 256.
It computes one E8M0 exponent per 32 values using ModelSlim FA3's
`floor(log2(amax * 8/7 + 9.6e-7)) - 2`, including rounding intermediate results to the input dtype.
It writes contiguous E2M1 bytes and E8M0 scales shaped `[..., D/64, 2]`.
For every nonempty `[T, 4, 128]` indexer query, one iteration packs the four contiguous heads of a
token with `DIM=512`. Each head contains four complete 32-channel groups, so this preserves the
per-head byte order and scales. Other shapes use the individual head width. The packing kernel
specializes on the tile width. The packer and both cache writers keep the row count dynamic,
including single-token decode.
The three MXFP4 kernels cap their one-dimensional grids at
the vector core count and process remaining rows in grid strides. This also works on backends without
automatic grid mapping. Finite FP16 maxima that overflow during division use the exponent of 2^16.

`store_qsa_mxfp4_kv` quantizes K and V directly into the cache in one launch. Each iteration handles one
token and KV head, skips invalid slots, and writes packed K, packed V and E8M0 key scales using each
destination's strides. V uses the checkpoint's per-channel inverse scale and rounds E2M1 midpoint ties
away from zero.
`store_mxfp4_indexer_keys` uses the same Q/K rounding to write compressed D128 keys and four E8M0
scales per row in one launch. It writes to the original pages even when the reader combines page pairs.

MXFP4 and MXFP8 Union prefill read both history and current tokens from the physical cache.
Each Union batch quantizes its own Q rows. C4 uses CANN `npu_dynamic_mx_quant` for BF16
queries and the Triton MXFP4 packer for FP16. K/V and their
scales retain the original page strides and page IDs. Metadata and softmax scaling use the
logical head dimension, twice the packed byte width for MXFP4. Union uses `mask_mode=3`,
`block_shape=[8,4]` and `residual_block_mode=0` because the exact mask includes the tail.
Decode spans use ordinary GBSA with `residual_block_mode=1`, including in mixed batches.
Both GBSA and Metadata must support the selected Union quantization mode (4, 6 or 7).
For a custom CANN package put its vendor directory first in `ASCEND_CUSTOM_OPP_PATH`
and its `op_api/lib` first in `LD_LIBRARY_PATH` before launching the producer.

The indexer budget of 2048 tokens covers 512 complete groups. GBSA adds the final
one to three visible tokens without evicting a selected group, even at capacity.
The compressed key writer requires one slot per row. For the main cache, the live
slot map selects a prefix of possibly padded K/V projections. Neither writer may
drop a live row because a source tensor or slot map is too short.
On Ascend 950, `test_qwen4_exp_qsa.py` checks packed bytes and CANN mode 4 decode on dense and interleaved pages.

### MXFP4 decode reference

`test_c4_decode_gbsa` checks page selection, packing and causal tails. The reference calls native
GBSA mode 4 with hand-packed contiguous pages in request order. It lists the fifth token's group
explicitly. The QSA path uses a reversed page table, implicit tails and page strides of 128, 256
and 258 rows. The test checks the signs of the reference markers independently and requires every
BF16 output element to match the native reference exactly.

On Ascend 950DT with CANN 9.3.0.P253, the positive-peak case gave the following errors against
the ideal V markers at all three strides. The independently packed native call reproduced them.

| Head dimension | Median absolute error | P99 / max absolute error | P99 / max relative error | Within BF16 mixed tolerance |
| --- | ---: | ---: | ---: | ---: |
| 192 | 0.19921875 | 0.265625 | 13.28125% | 0% |
| 256 | 0.09375 | 0.125 | 6.25% | 0% |

The markers distinguish the selected pages by sign. Their ideal magnitudes omit the numerical
error of native mode 4, so they cannot serve as a BF16 accuracy reference for this routing test.
Across the six cases, QSA and native GBSA agreed on all 32,256 elements with zero maximum absolute
error. This measures agreement with native GBSA and leaves its deviation from ideal attention visible.

## Constraints

Cache-store helpers (`qsa_store_cache_rows`, key/position and packed stores, combined K/V stores, and fused K/V packing) require their flattened slot map to have element stride one. A non-unit flat view such as `slots[::2]` raises `ValueError` before any store; it is not silently copied. Negative and out-of-capacity slot values retain their masked, no-write behavior.

- `GROUPS`, `GROUP_BLOCK`, `KV_HEADS`, `TABLE_BLOCK`, `SORT_COMPLETE_GROUPS`, `REQUEST_LAYOUT`, and QSA packing widths are `tl.constexpr`. Their variant sets depend on model dimensions, layout/mode flags and bounded powers of two. The explicit output width equals `GROUPS`.
- Residual-token positions and effective visible lengths are runtime data.
- KV length, visible length, row count, tensor strides, and request IDs are runtime values. Backend type/alignment specialization still applies; packing sequence-length stride 1 versus a strided view can select distinct bounded variants.
- `TABLE_BLOCK` is the bounded power-of-two capacity of the configured block table.
- The optional strided-input copy specializes on its logical `WIDTH=groups+3`, power-of-two `BLOCK`, and integer dtype. It is not launched for the normal column-contiguous decode layout. Tensor contents do not select a different launch path.
- `REQUEST_LAYOUT` and `SAVED_ROW_LENGTHS` specialize the output writes. See the [JIT analysis in PR #24381](https://github.com/vllm-project/vllm-ascend/pull/24381).
- Triton-Ascend 3.6.0.post2 only requires power-of-two `tl.arange` ranges in SIMT mode. The A3 HACC lowering used here accepts and emits the fixed 515-lane QSA packing range; a real-NPU compile/run test and TTIR are retained with validation evidence.

PCP full-graph execution uses standard GBSA with its padded metadata.

## Test cases

### Production reachability and evidence scope

At the reviewed main snapshot, `models/qwen4_exp/gbsa.py` calls standard GBSA preparation, and `models/qwen4_exp/lightning_indexer.py` calls packing without the optional K/V-store arguments. `models/qwen4_exp/qsa.py` calls `qsa_compress_groups_with_ratio` in both fused norm/RoPE/store and pooling-only modes; these calls use the default unmapped rows. These existing callers launch the row-program kernel, not the separate tiled `qsa_compress_norm_mrope_store` entry. The tiled entry, projection-quantization packet helper, standalone request-length preparation, optional compression source-row map, key/position cache-store helpers and combined pack/store interfaces have no production caller in this standalone change.

Operator tests for those optional interfaces establish their local contracts only. They do not establish model integration, model latency/throughput, dataset accuracy, or whole-model startup/serving specialization counts. Those claims require matched model runs and a caller audit; successful graph replay alone is insufficient.

### Bounded A3 sort comparison

An A3 operator-subchain experiment used BF16 Q/K/V, 4 query heads, 2 KV heads, head dimension 128, a 131072-token context and 512 shuffled selected groups. It included preparation, metadata, downstream GBSA and output copy, with identical inputs for sorting on/off. Both modes passed an independent dense FP32 reference in all three cases (100% mixed-tolerance pass rate; BF16 `atol=rtol=2^-6`, maximum absolute error below 0.001).

| Decode rows | Sorting off | Sorting on | On/off latency change |
| --- | --- | --- | --- |
| 1 | 93.303 us | 97.224 us | +4.20% |
| 4 | 147.219 us | 122.799 us | -16.59% |
| 16 | 228.189 us | 182.414 us | -20.06% |

These are NPUGraph-replay device-event medians: 10 calls per graph, 10 replays per sample, 12 alternating A/B rounds after warmup; per-case sample CV was below 0.7%. The single-row regression is retained rather than presented as a universal improvement. Eager dispatch measurements were approximately 0.45 ms in both modes and noisier; they do not establish a comparable improvement. Neither measurement is full-layer or model latency.

Using a new private Triton cache and instrumenting the compiler entry, default sorted preparation for contiguous INT32 indices, 512 groups, 2 KV heads and table width 1024 produced two startup compilations across row counts 1/4/16. Twenty subsequent passes over those three shapes with changed index contents produced zero additional compilations. This bounded operator workload does not establish whole-model serving coverage or the variant count for other dtypes, layouts or model configurations.

The experiment reused A3 native binaries with CANN 9.3.0.P253, Triton Ascend 3.6.0.post2, Torch 2.13.0 and torch-npu 2.13.0.post1. Matched model performance/dataset accuracy and new A5 evidence remain outstanding.

Run CPU semantic coverage with:

```bash
pytest -q tests/ut/models/qwen4_exp/test_attention_dispatch.py tests/ut/models/qwen4_exp/test_gbsa_preparation.py
```

Run the native kernel and integration tests on A2, A3 or A5 with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py
```

The file includes independent PyTorch expectations for packing and GBSA preparation, covering residual boundaries, invalid holes, ragged requests, and a non-contiguous block table. Sorting regressions cover shuffled selections at widths 31/128/511/512, both ordering modes, strided columns, and exact INT32/INT64 group IDs above `2^24`; these tests apply to A2, A3 and A5. Incomplete KV-store and ragged-table tests marked `Requires Ascend A2/A3` skip on A5. Integer indices, counts, and effective visible lengths require exact equality. Local A3 evidence does not establish A5 execution coverage.

Run the saved-tail MTP regression separately with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py::test_qsa_gbsa_preparation_reuses_saved_mtp_tail
```

The test checks that complete-group indices, sparse counts, and effective visible lengths follow the saved compact selection during MTP reuse.

The CPU adapter test checks buffer selection, supplied lengths and fallbacks.
The NPU test replays different offsets and length limits against the exact
integer reference above.

```bash
pytest -q tests/ut/models/qwen4_exp/test_gbsa_adapter.py -k mxfp8_packed_query_length_dispatch
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py -k packed_used_q_replay_with_padding
```

The production QSA-to-CANN GBSA integration path is covered by:

```bash
pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py::test_qwen4_exp_gbsa_matches_dense_reference \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py::test_qwen4_exp_gbsa_npugraph_replays_updated_input
```

These tests pass compact LI-v2 indices through
`qsa_gbsa_attention`, compare the BF16 output with an independent dense FP32
attention reference, and cover eager execution, `torch.compile`, and NPUGraph
replay after updating an input. Triton packing and metadata outputs remain
exactly compared in `test_qwen4_exp_qsa.py`, as required for integer and index
results.

## Origin and differences

These kernels are Ascend-specific adapters for the upstream Qwen4Exp QSA metadata contract. They preserve the selected group set and residual-token semantics; the default sorter changes group order for locality, while the explicit sorting-disabled path preserves selection order.
