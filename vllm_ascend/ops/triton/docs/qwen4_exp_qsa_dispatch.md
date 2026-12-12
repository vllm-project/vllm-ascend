# Qwen4Exp QSA dispatch support kernels

## Description

| Request | Attention path |
| --- | --- |
| BF16 prefill with a request plan | Union GBSA |
| MXFP8 prefill on a KV producer with a request plan | [Restore history and overlay current BF16 rows](union_cache.md), then run Union GBSA |
| Direct attention, including decode-only graph replay | Standard GBSA with BF16 or [A5 MXFP8](qsa.md) inputs |

- **Packing**: the indexer selects 2048 tokens in groups of four. A compact row therefore contains 512 complete-group IDs followed by three residual-token slots. `pack_qsa_group_indices_npu` writes the complete groups and reconstructs up to three visible residual tokens. `-1` denotes an invalid lane.
- **HiSparse decode expansion** expands each valid group ID into consecutive logical token IDs, fills invalid groups with `-1`, and copies the residual slots. `run_qsa_hisparse` invokes `expand_qsa_decode_indices` to write directly into the resolver buffer before signaling it is ready.
- **Standard GBSA preparation**: `prepare_qsa_gbsa_inputs` launches `_prepare_qsa_gbsa_rows_kernel` to compact valid complete-group IDs in selection order, replicate them per KV head, and gather the request block-table row. Sparse indices and counts describe complete groups only. GBSA metadata generation and attention execution use `residual_block_mode=1` to include the residual tail implicitly.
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
| compact group indices | input | `[query_rows, groups + 3]` | int32, strided 2-D |
| HiSparse resolver indices | output | `[query_rows, groups * compress_ratio + 3]` | int32, contiguous columns |
| query positions | input | `[query_rows]` | int64 |
| sequence lengths | input | `[requests]` | int32/int64; packing honors the element stride |
| token-to-request map | input | `[query_rows]` | int32 |
| block table | input | `[requests, pages]` | int32, arbitrary positive row/column stride |
| `query_start_loc` | optional input | `[requests + 1]` | int64 cumulative offsets for packed queries |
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

The Qwen3.8 LightningIndexer ABI fixes `token_topk=2048`, `compress_ratio=4`, and therefore `groups=512`. Each page holds 128 tokens. Request IDs must index valid table rows.

The first `groups` entries in each compact row are group IDs; the final three entries are token positions, with `-1` marking unused tail slots. Let `current_visible = min(max(position + 1, 0), request_length)`. Tail slots are valid when their token positions are nonnegative and below `request_length`. If any are valid, preparation sets the effective visible length to `max(valid_tail_token + 1)`; otherwise it uses `floor(current_visible / 4) * 4`. Complete-group IDs must be nonnegative and less than `floor(effective_visible / 4)` to count as valid.

Only the first `sparse_count[head, row]` output indices may be consumed. Entries after that prefix are unspecified. Full-group IDs can be noncontiguous. The effective visible length defines the boundary used for group validity and implicit residual selection; sparse counts give the number of selected complete groups.

## Constraints

- `GROUPS`, `GROUP_BLOCK`, `KV_HEADS`, `TABLE_BLOCK`, and QSA packing widths affect vector/tile shape and are `tl.constexpr`. Their serving variant sets are model-static or bounded powers of two. The explicit output width equals `GROUPS`.
- The HiSparse expansion uses one program per query row. Both buffers are 2-D INT32 tensors on the same device with unit column stride. The input must contain at least one group before the residual slots. Both row strides are runtime scalars that retain Triton's default specialization.
- For the 2,048-token Qwen selection, serving reads 515 columns from a 2,051-element row and writes a 2,051-element resolver row. The model fixes the 512 groups, compression ratio of 4, three residual slots, and tile width of 4,096. Both row strides stay at 2,051 during graph capture and serving. Changing only the number of decode rows changes the launch grid. For each target and compiler setting, the expected expansion signature is shared across batch sizes with the same buffer alignment. To measure compilation counts, start with an empty Triton cache and count expansion compilations during capture and subsequent serving separately.
- Residual-token positions and effective visible lengths are runtime data.
- KV length, visible length, row count, tensor strides, and request IDs are runtime values. Backend type/alignment specialization still applies; packing sequence-length stride 1 versus a strided view can select distinct bounded variants.
- `TABLE_BLOCK` is the bounded power-of-two capacity of the configured block table.
- `REQUEST_LAYOUT` and `SAVED_ROW_LENGTHS` specialize the output writes. See the [JIT analysis in PR #24381](https://github.com/vllm-project/vllm-ascend/pull/24381).
- Triton-Ascend 3.6.0.post2 only requires power-of-two `tl.arange` ranges in SIMT mode. The A3 HACC lowering used here accepts and emits the fixed 515-lane QSA packing range; a real-NPU compile/run test and TTIR are retained with validation evidence.

PCP full-graph execution uses standard GBSA with its padded metadata.

## Test cases

Run CPU semantic coverage with:

```bash
pytest -q tests/ut/models/qwen4_exp/test_attention_dispatch.py tests/ut/models/qwen4_exp/test_gbsa_preparation.py
```

Run the native kernel and integration tests on A3 or A5 with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py
```

The HiSparse expansion test compares against the Torch expansion exactly after replaying a captured graph with changed group IDs, padding, and residual slots.

The file includes independent PyTorch expectations for packing and GBSA preparation, covering residual boundaries, invalid holes, ragged requests, and a non-contiguous block table. The packing-width and ragged-table tests are explicitly marked `Requires Ascend A3` and skip on A5; the remaining applicable tests exercise the production path on either device. Integer indices, counts, and effective visible lengths require exact equality.

Run the saved-tail MTP regression separately with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py::test_qsa_gbsa_preparation_reuses_saved_mtp_tail
```

The test checks that complete-group indices, sparse counts, and effective visible lengths follow the saved compact selection during MTP reuse.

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

These kernels are Ascend-specific adapters for the upstream Qwen4Exp QSA metadata contract. They perform packing, compaction, and block-table gathering on the device while preserving selected-group order and residual-token semantics.
