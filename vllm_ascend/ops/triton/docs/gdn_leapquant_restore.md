# GDN LeapQuant prefill restore

The Ascend 950 Qwen GDN path calls `restore_prefill` before chunk32 FLA.
It materializes the initial FP32 state for prefill continuations. Decode reads
the compressed checkpoint directly through AscendC.

## Inputs and output

The INT32 pool has one padded row per physical page. Page IDs are positive,
while a request slot is zero-based. The request ring stores FP32 deltas,
grouped keys and log gates separately from the page. Inputs include a boolean
continuation mask and one page ID and request slot per prefill row.
The output is FP32 with shape `[rows, 24, 128, 128]` in value-first order.
Cold rows, null pages and invalid IDs or slots produce zeros.

## Implementation

Each program reconstructs 32 value rows for one head. It combines INT8 codes,
shared column smoothing, separate scales for each 64-key half and a rank-four
FP16 correction. Offsets in the page descriptor count INT32 words. The code
and factor loads convert these offsets to byte and half-word units respectively.
The kernel then applies up to 16 pending updates in order on the caller stream.
There is no host cursor read. The runner joins asynchronous refits before the
next step can reuse a slot.

## Validation

Run `test_gdn_k64.py` and `test_gdn_leapquant_npu.py` under
`tests/e2e/nightly/single_node/ops/singlecard_ops/` on Ascend 950.
The tests cover padded pages, reordered requests, cold reuse, page boundaries
and direct chunk32 prefill with empty segments.
