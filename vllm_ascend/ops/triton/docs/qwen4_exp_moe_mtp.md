# Qwen4Exp shared-expert gate and decode metadata

## Description

The shared-expert kernel computes per-token INT8 dynamic quantization and a scalar gate projection in the same pass. The Qwen4Exp MoE block supplies this operation to the shared executor for eligible A8 integer layers. A3 operator and decode measurements are recorded in PR #24323.

The metadata kernels implement the Qwen4Exp QSA indexer, GBSA and PLE step preparation on Ascend vector cores. QSA searches device-side query boundaries for each token, computes positions and slots, and optionally scans per-request compressed work counts. GBSA computes visible lengths and sparse group counts. PLE gathers a short token history and fills missing entries with the EOS token.

## Parameters and constraints

| Operation | Inputs | Outputs |
| --- | --- | --- |
| Shared-expert quantization and gate | FP16 or BF16 activations `[M,K]` and same-dtype contiguous weight `[1,K]`. The activation column stride is one, `1 <= M <= 512` and `K` is a multiple of 512. | INT8 activations `[M,K]`, FP32 row scales `[M]` and same-dtype gate projections `[M,1]`. Each scale is the row's maximum absolute value divided by 127. A zero row produces zero scale and zero codes. |
| QSA | Query-start offsets and sequence lengths, a page table, slot mapping, block size, compression ratio and optional circular capacity. | INT32 request indices and visible block counts, INT64 logical positions and slot mappings, and optional INT32 pairs identifying compressed work. |
| GBSA | Logical positions, sequence lengths, token-to-request indices, group limit, compression ratio and KV head count. | INT32 visible lengths and a contiguous INT32 group-count matrix indexed by head and token. |
| PLE | A row-major token table, request indices, computed-token counts or segment boundaries, and an EOS token ID. | The caller's contiguous INT32 context matrix, with EOS in padding rows and columns before the first token. |

## Origin and fallback

The gate kernel combines native dynamic quantization with the bias-free shared gate linear. It leaves the sigmoid and output multiply at the Down projection. Unsupported inputs follow the original shared-expert preparation and output gate. The reference metadata implementations are the upstream QSA Torch builder and Qwen4Exp's tensor-based GBSA and PLE preparation.

## Test cases

Run `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_moe_mtp.py` on an Ascend worker with Triton. The tests check native INT8 codes within one count, FP32 scales and floating-point gate projections against reference values, and exact equality for metadata including padding.
