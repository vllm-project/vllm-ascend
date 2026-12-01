# Qwen4Exp QSA dispatch support kernels

## Description

| Request | Attention path |
| --- | --- |
| Prefill with a request plan | Union GBSA |
| Decode | Standard GBSA, including decode-only graph replay |

- **Packing**: the indexer selects 2048 tokens in groups of four. A compact row therefore contains 512 complete-group IDs followed by three residual-token slots. `pack_qsa_group_indices_npu` writes the complete groups and reconstructs up to three visible residual tokens. `-1` denotes an invalid lane.
- **Standard GBSA preparation**: `_prepare_qsa_gbsa_rows_kernel` removes invalid groups, preserves selection order, appends/replaces the residual group at the 512-entry capacity boundary, replicates sparse indices per KV head, and gathers the request block-table row.
- **Shared Union preparation**: `AscendQSAMetadataBuilder.prepare_step_metadata()` computes per-query visible lengths and prepares request boundaries, row maps and block tables once per step for layers that share the same metadata. The worker invokes it after all cache metadata has been built.
- **Multi-request batching**: Union Prefill requests with contiguous query rows can share one GBSA call. Each request forms its own groups of up to eight query rows. Unused lanes in the row map are set to `-1`.
- **Per-layer Union preparation**: the AscendC operator `QsaUnionInputs` uses the layer's compact indices, shared visible lengths and row map to produce Union indices, block counts and the exact mask for GBSA.

## Tensor ABI

| Tensor | Direction | Shape | Dtype/layout |
| --- | --- | --- | --- |
| compact group indices | input | `[query_rows, groups + 3]` | int32, strided 2-D |
| query positions | input | `[query_rows]` | int64 |
| sequence lengths | input | `[requests]` | int32/int64; packing honors the element stride |
| token-to-request map | input | `[query_rows]` | int32 |
| block table | input | `[requests, pages]` | int32, arbitrary positive row/column stride |
| GBSA sparse indices | output | `[kv_heads, query_rows, output_groups]` | int32, `-1` padding |

The Qwen3.8 LightningIndexer ABI fixes `token_topk=2048`, `compress_ratio=4`, and therefore `groups=512`.

### Ascend 950 QSA MXFP4 pages

The QSA cache stores two E2M1 values per byte, with the even channel in the low nibble.
GBSA decode uses logical head dimension 192 or 256 for metadata, attention scaling and output.
Its mode 4 takes E8M0 scales for every group of 32 Q/K channels and a calibrated scale for each V channel.
The V scale is constant across tokens and repeated in each page's scale storage.

`quantize_qsa_mxfp4_value` takes BF16 or FP16 values shaped `[T,H,D]` and one inverse scale per local head and
channel. A Triton program reads one strided head row, rounds scaled values to the nearest even E2M1 level,
and writes contiguous packed bytes to a new `[T,H,D/2]` tensor. Head count and head width specialize the kernel.
The token count determines its launch grid.

Union prefill uses BF16/FP16 pages. `materialize_prepared_pages` expands selected C4 history pages with
their K group scales and V channel scales. Each local KV head reads its own scales. The scatter reads the
token, head and channel strides of the original K and V projections independently.
The CPU tests in `tests/ut/models/qwen4_exp/test_gbsa_mxfp4.py` run the packing, restoration and scatter
kernel bodies against NumPy references for one and two local heads.
The 950 tests in `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa_mxfp4.py`
cover packed bytes, selected-page restoration, current tokens and a CANN decode call at both head dimensions.

## Tiling, specialization, and graph constraints

- `GROUPS`, `OUTPUT_GROUPS`, `GROUP_BLOCK`, `KV_HEADS`, `TABLE_BLOCK`, and QSA packing widths affect vector/tile shape and remain `tl.constexpr`. Their serving variant sets are model-static or bounded powers of two.
- KV length, visible length, row count, tensor strides, and request IDs are runtime values. Backend type/alignment specialization still applies; packing sequence-length stride 1 versus a strided view can select distinct bounded variants.
- `TABLE_BLOCK` is the bounded power-of-two capacity of the configured block table.
- Triton-Ascend 3.6.0.post2 only requires power-of-two `tl.arange` ranges in SIMT mode. The A3 HACC lowering used here accepts and emits the fixed 515-lane QSA packing range; a real-NPU compile/run test and TTIR are retained with validation evidence.

PCP full-graph execution uses standard GBSA with its padded metadata.

## Validation

Run CPU semantic coverage with:

```bash
pytest -q tests/ut/models/qwen4_exp/test_attention_dispatch.py tests/ut/models/qwen4_exp/test_gbsa_preparation.py
```

Run the A3 native kernels with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py
```

The native test is discovered by the existing `singlecard-ops-a3` nightly matrix. It compiles and executes QSA packing and GBSA preparation against independent PyTorch expectations, including residual boundaries, invalid holes, ragged requests, and a non-contiguous block table.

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

These kernels are Ascend-specific adapters for the upstream Qwen4Exp QSA metadata contract. They replace host-side expansion, compaction, and block-table gathering with device-side preparation while keeping the upstream selected-group order and residual-group semantics.
