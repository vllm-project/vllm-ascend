# HY4 Flash paged attention and graph inputs

## Description

The operators in `hy_v4_flash/{cache,indexpool_ops,attention_ops,rope,prepare,window_flash256}.py`
are reused from PR #25730 at `3ee7a064`. The kernel arithmetic is retained.
This migration uses the CANN attention paths; CATLASS remains separate.
Production callers are the HY4 attention backend and ModelState. These are
model-specific operations. The exercised hardware is Ascend 950DT; support
on A2/A3 is not established by these tests.

## Parameters

Packed FP8 rows contain 512 E4M3 latent bytes, 64 BF16 rotary values and
four FP32 block scales (656 bytes). The model adds BF16 IndexPool keys,
position lanes and incremental pool state to the same physical page.
Manager blocks and kernel pages remain distinct; page views use the public
allocator's descriptor strides and preserve alias overlays.

| Inputs | Shape / type | Contract |
| --- | --- | --- |
| Physical cache | `[physical_tokens, row_width]`, UINT8 | Aligned packed C8 rows and sidecar lanes |
| Block table | `[requests, blocks]` or one request row, INT32 | Scheduler-owned physical page IDs |
| Candidates | `[queries, candidates]`, INT32/INT64 | Negative IDs are padding |
| Device lengths and slots | INT32/INT64 device buffers | Stable addresses during target graph replay |
| Query/rotary | BF16, per-layer head geometry | Backend checks CANN shape eligibility |
| Gather output | FP32 `[queries, candidates, 576]` | Restores scales and rotary fields; padding is zero |
| Compact output | BF16 `[queries, candidates, 576]` and BOOL `[queries, 1, 1, candidates]` | Optional persistent buffers; written in place |
| Queries per request | Positive host integer, batched compact gather only | Adjacent query rows use the same request's page table |

## Constraints

`gather_compact_c8_packed_rows` owns output validation, dispatch and the two
launches: stable index compaction, then FP32 dequantization with a BF16 store.
`gather_compact_c8_batch` delegates to that same entry. The direct path requires
UINT8 contiguous cache rows, four-byte alignment and at most 8192 candidates.
The single-table path requires a contiguous table and unit-stride candidate
columns. The batched path packs strided candidates and passes table strides
to the reader. Other layouts retain the tensor/single-request fallback.
Output buffers must be contiguous, on the cache device and match the shapes
and dtypes above. Padding rows are zero and valid rows keep their input order.

`write_prefill_c8_rows` delegates position conversion to `write_c8_rows` once.
Keys require positions. The writer packs INT64 coordinates by bit
reinterpretation, including singleton slices with a non-unit last stride;
negative slots leave the reserved row unchanged.

Batch guards and request tiling are retained from the source, including the
safe IndexPool selection policy. Device-side masking prevents inactive
verification slots from contributing. Candidate compaction keeps logical
order and an explicit invalid mask. Unsupported operator shapes use the
existing tensor/CANN alternatives; no test score is inherited for the port.

## Graph and PD integration

The model-owned input state prepares n-gram hashes, RoPE positions and
Engram rows before graph execution. Fixed buffers are reused for matching
capture descriptors. The common ModelAclGraphManager owns capture,
dispatch and replay. Short and long contexts use the same complete-path
graph with device-side visibility masks. BF16 four-layer UVA and INT8
mapped group dequantization retain separate eligibility gates.

Mooncake transfers complete packed pages through its unchanged pull path.
Sliding-window specs retain the token needed for the consumer's final
prompt replay. The backend declares `supports_unified_kv_cache` when its
runtime views preserve Core's descriptor offsets and group overlays. The
common `can_use_unified_kv_cache()` checks this declaration for every cache
owner and requires a layer-compact, block-compact resolved layout. Allocation
and worker budget admission use the same check, without HY4 model-name gates.
The allocator still checks descriptor bounds and dense component strides;
the worker still requires runner support and excludes sparse/compressed
execution. Backends without the declaration keep their existing paths.

## Origin and differences

The source is #25730 at `3ee7a064`. The cleanup merges duplicated host-side
dispatch and launches, moves model-owned launches behind public wrappers and
deletes two unreferenced kernels. Active kernel math, tiles, compiler options,
IndexPool selection policy and hardware fallbacks are retained.

## Compilation and tests

Geometry, dtype and selected tile sizes specialize Triton kernels. Request
lengths and hash contents are runtime values; data pointers must remain
alive through outstanding NPU reads. These are model-specific operators,
not replacements for upstream kernels. Existing eager/JIT/capture startup
warms the variants used by the selected backend; there is no new registry.
`fused_engram_hashes` and `gather_engram_lookback` in `prepare.py` are the
public preparation entries. Model code does not launch their kernels directly.
ModelState owns their preallocated buffers and fixed metadata layouts; the
wrapper does not recheck those setup invariants on every decode step.

CPU regression lives in the existing `test_hy_v4_flash.py` and
`test_hy_v4_flash_engram.py` files. Ascend 950 cache/UVA cases are in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_ops.py`
and `test_hy4_flash_int8_engram.py`.
The operator cases include B1/B8/B16/B32 compact reads, request-local page
tables, strided position writes, persistent-output sentinels and fused hash
preparation with optional RoPE. Integer hashes, masks and copied bytes must
match the independent tensor reference exactly. C8 compaction rounds the FP32
reference once to BF16, then requires exact equality. Shape rejection and CPU
fallback behavior remain covered by the CPU suite.

Run on real hardware:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_ops.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_int8_engram.py
```

Prior Ascend 950DT operator regression passed 36 cases, including exact INT8
lookup equivalence and C8 page/scale/padding checks. Real W4A4 P DP2 +
W4A8 BF16 RTG16 D DP2 completed 12/12 AISBench requests with remote KV
and target graph replay using the common graph manager. The official
CUDAGraph statistics reported FULL mode on both Decode ranks. These
functional checks, CPU tests and the
source-copy audit do not qualify dataset accuracy or performance.
