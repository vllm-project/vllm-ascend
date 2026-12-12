# HY4 Flash paged attention and graph inputs

The operators in `hy_v4_flash/{cache,indexpool_ops,attention_ops,rope,prepare,window_flash256}.py`
are reused from PR #25730 at `3ee7a064`. The kernel arithmetic is retained.
This migration uses the CANN attention paths; CATLASS remains separate.

## Interface and layout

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
prompt replay. Common KV grouping/allocation hooks apply only to the
registered packed-cache backend. Ordinary cache and Mamba paths keep their
existing allocation and reshape rules.

## Compilation and tests

Geometry, dtype and selected tile sizes specialize Triton kernels. Request
lengths and hash contents are runtime values; data pointers must remain
alive through outstanding NPU reads. These are model-specific operators,
not replacements for upstream kernels. Existing eager/JIT/capture startup
warms the variants used by the selected backend; there is no new registry.

CPU regression lives in the existing `test_hy_v4_flash.py` and
`test_hy_v4_flash_engram.py` files. Ascend 950 cache/UVA cases are in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_ops.py`
and `test_hy4_flash_int8_engram.py`.

Run on real hardware:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_ops.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_int8_engram.py
```

Ascend 950DT operator regression passed 36 cases, including exact INT8
lookup equivalence and C8 page/scale/padding checks. Real W4A4 P DP2 +
W4A8 BF16 RTG16 D DP2 completed 12/12 AISBench requests with remote KV
and target graph replay using the common graph manager. The official
CUDAGraph statistics reported FULL mode on both Decode ranks. These
functional checks, CPU tests and the
source-copy audit do not qualify dataset accuracy or performance.
