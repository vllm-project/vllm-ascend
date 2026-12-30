# Qwen4Exp decode step metadata

## Description

The metadata kernels implement the Qwen4Exp QSA indexer, GBSA and PLE step preparation on Ascend vector cores. QSA searches device-side query boundaries for each token and computes positions, visible block counts and slots. GBSA computes visible lengths and sparse group counts. PLE gathers a short token history and fills missing entries with the EOS token.

## Parameters and constraints

| Operation | Inputs | Outputs |
| --- | --- | --- |
| QSA | Query-start offsets and sequence lengths, a page table, slot mapping, block size, compression ratio and optional circular capacity. | INT32 request indices and visible block counts, INT64 logical positions and slot mappings. |
| GBSA | Logical positions, sequence lengths, token-to-request indices, group limit, compression ratio and KV head count. | INT32 visible lengths and a contiguous INT32 group-count matrix indexed by head and token. |
| PLE | A row-major token table, request indices, computed-token counts or segment boundaries, and an EOS token ID. | The caller's contiguous INT32 context matrix, with EOS in padding rows and columns before the first token. |

## Origin and fallback

The reference implementations are the upstream QSA Torch builder and Ascend's tensor-based GBSA and PLE preparation.
The model state and input adapter select the Triton kernels for supported NPU inputs and own the Torch fallback. The adapter skips GBSA when there are no local rows. For dummy batches, CPU inputs or environments without Triton, the model state gathers PLE history with a flat lookup that supports pinned host token tables.

The Ascend QSA indexer compresses keys directly from raw token coordinates and compressed cache slots. Its local and PCP write builders return an empty `[0, 2]` work list and keep `visible_blocks` for MTP row selection. Explicit requests for nonempty work buffers use the upstream builders.

The native kernel reads the strides of the query boundaries, sequence lengths, common slots and page table. Its output buffers must be contiguous. For a non-circular cache with compression ratio one, the returned slots alias the input slots.

Within the HiSparse indexer scope, uniform decode uses the upstream Triton builder and masks padded MTP rows. Other batches in this scope keep its Torch fallback. Outside that scope, the Ascend QSA builder runs automatically when Triton is available, the output buffer is on NPU and the device offsets describe at least one request. Other inputs use the Torch builder.

## Test cases

Run `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_step_metadata.py` on an Ascend worker with Triton. The tests compare all QSA outputs exactly at 128/129 and 1024/1025 tokens, including strided inputs and partial tiles. Separate tests cover padding and explicit work buffers at 256/257 and 2048/2049 rows.
