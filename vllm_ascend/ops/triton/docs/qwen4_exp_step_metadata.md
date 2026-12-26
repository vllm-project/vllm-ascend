# Qwen4Exp decode step metadata

## Description

The metadata kernels implement the Qwen4Exp QSA indexer, GBSA and PLE step preparation on Ascend vector cores. QSA searches device-side query boundaries for each token, computes positions and slots, and optionally scans per-request compressed work counts. GBSA computes visible lengths and sparse group counts. PLE gathers a short token history and fills missing entries with the EOS token.

## Parameters and constraints

| Operation | Inputs | Outputs |
| --- | --- | --- |
| QSA | Query-start offsets and sequence lengths, a page table, slot mapping, block size, compression ratio and optional circular capacity. | INT32 request indices and visible block counts, INT64 logical positions and slot mappings, and optional INT32 pairs identifying compressed work. |
| GBSA | Logical positions, sequence lengths, token-to-request indices, group limit, compression ratio and KV head count. | INT32 visible lengths and a contiguous INT32 group-count matrix indexed by head and token. |
| PLE | A row-major token table, request indices, computed-token counts or segment boundaries, and an EOS token ID. | The caller's contiguous INT32 context matrix, with EOS in padding rows and columns before the first token. |

## Origin and fallback

The reference implementations are the upstream QSA Torch builder and Ascend's tensor-based GBSA and PLE preparation.
GBSA and PLE use Triton automatically on supported NPU inputs. PLE keeps the flat history lookup for dummy batches, CPU inputs and environments without Triton to support pinned host token tables.
For FULL graph padding, the QSA work list includes the compression groups assigned to dummy requests by the Torch builder.

Within the HiSparse indexer scope, uniform decode uses the upstream Triton builder and masks padded MTP rows. Other batches in this scope keep its Torch fallback. Outside that scope, the Ascend QSA builder runs automatically when Triton is available, the output buffer is on NPU and the device offsets describe at least one request. Other inputs use the Torch builder.

## Test cases

Run `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_step_metadata.py` on an Ascend worker with Triton. The tests check exact equality for metadata including padding.
