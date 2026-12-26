# MiniMax-M3 compact A8C4 cache

## Description

- **Function**: `compact_cache_scatter` writes one persistent representation of
  main K/V. `compact_a8c4_cache_views` exposes the packed data and BF16 scales
  without allocating backing storage. The model's fused preparation wrapper
  writes the same regions directly.
- **Formula**: For logical D128, E2M1 packing takes 64 bytes and eight BF16
  group-16 scales take 16 bytes per K or V token/head. Physical D80 holds exactly
  these 80 bytes, compared with 128 for native FP8 and 256 for the former dual
  layout. K and V each have their own plane.
- **Algorithm flow**: Reserve D80 only for quantized layers; expose data and scale
  regions within each page; quantize using the existing group-16 FP4 writer;
  unpack FP4 pages for prefill and use GBSA mode 8
  for decode. Native FP8 fallback layers
  reserve D128 and use the existing writes and FP8 attention paths.
- **Selection**: The model automatically selects compact pages for the supported
  A5 60-layer BF16/FP8 profile. Global layers 0–3 and 56–59 retain native FP8;
  draft layers and ordinary context-parallel configurations retain their native paths. No additional-config switch is needed.
- **Supported modes**: 950/A5 with logical D128 and block size 128. The feature
  supports colocated serving and disaggregated prefill with the built-in
  `MooncakeConnectorV2`. A built-in `MultiConnector` may combine V2 with
  `AscendStoreConnector` for pooled KV, including layerwise storage.
  V2 must be present. Unknown children, custom connector module paths and
  non-layerwise stores with `discard_partial_chunks=false` keep native pages.
  Use matching page layouts on both PD endpoints and a fresh pool namespace
  whenever the stored byte order changes.

## Parameters

| Parameter | Direction | Description | Type | Format |
| --- | --- | --- | --- | --- |
| `key`, `value` | Input | Normalized/rotated K and V | BF16 | `[T,H,128]`, contiguous last dimension |
| `caches` | Output | Accounted physical K/V byte containers | FP8 tensor storage | Two `[B,128,H,80]` planes |
| `slots` | Input | Paged token locations; negative means padding | int64 | Contiguous `[active_tokens]` |
| Data views | Output alias | Packed low/even and high/odd FP4 nibbles | uint8 | `[B,H,128,64]` |
| Scale views | Output alias | One BF16 scale per 16 values | BF16 | `[B,H,128,8]` |

## Constraints

- Both writers store each head's tokens together for GBSA `PA_BNBD` at all TP
  sizes. Triton prefill reads the same pages through token-first views.
  Compared with `PA_BBND`, the byte order changes for multiple local KV heads
  (MiniMax-M3.1 TP1 and TP2) and stays the same for one head (TP4 and TP8).
- FP8 dtype on the physical allocation is an allocator byte-container contract;
  its contents are not FP8 K/V values. Consumers must use the explicit views.
- Block size is 128. Each block stores all packed data followed by all scales.
  Block strides may exceed the payload when K/V planes are interleaved.
- The input and cache devices must agree. There is no FP8 shadow cache or
  persistent dequantized workspace. The scatter path accepts zero active tokens.
- For Union prefill, keep Q in FP8 and expand the current layer's compact
  pages into temporary E4M3 K/V. The unpack kernel restores each group in
  FP32, rounds through BF16, clamps to the finite E4M3 range and casts to FP8.
  This adds one rounding step compared with BF16 attention. Use FP8 GBSA
  mode 5 and the per-query Union mask. Mode 8 limits query length to 16 and
  cannot consume this mask. One K/V page pair costs 32 KiB, allowing
  8192 pages (256 MiB per rank), counting padding to the longest request.
  For groups at least 256 pages wide with at most 64 queries per
  request and a single contiguous int32 TopK-16 index head, each page
  checks the request's selected IDs before reading K/V. The original
  logical page numbers and Union mask stay unchanged.
  In an unsplit batch with long queries and at least 256 pages per
  request, identical physical page IDs at the same position as the first
  request can share a temporary page. Only complete pages are eligible.
  A private source table marks redundant expansions with -2. The GBSA
  table points to the first request's copy. Short queries keep independent
  mappings because each may skip a different set of pages.
  Larger batches share one IndexScore call and split at request boundaries.
  Each group reuses its own Union schedule across layers and releases its
  workspace before the next group. If a single request exceeds the page
  limit, the streaming kernel processes selected FP4 pages in 32-token tiles.
- For non-Union prefill with four local KV heads, FP8 Q and head-major
  A8C4 views, the reader expands each live logical page once per layer.
  It reuses BF16 K/V for all queries with the same 32-token attention tiles
  and masks. The temporary table preserves negative page IDs. Shared
  prefixes can occupy a slot per request. The number of slots is the batch
  size times the largest active page count per request. At 256 KiB per
  K/V pair, 512 slots require 128 MiB. BF16 Q and the int32 table are
  additional temporary tensors. If the slot count exceeds 512 or the
  query row count, or the layout is unsupported, the reader streams FP4
  tiles directly. Decode and the Mooncake export pool are unaffected.
- Native FP8 fallback layers also use FP8 Union prefill on supported A5
  shapes. The decode cache and consumer are unchanged. If Union is
  unavailable, the non-Union path retains its own precision. When fused
  IndexScore returns ordered int32 block IDs and matching counts, reuse both
  and the batch's int64 query offsets. Uniform prefills can share a schedule
  within that batch because the causal counts are layer-independent. Other
  producers and incompatible layouts keep the original normalization path.
- The supported serving profile uses TP4/DP2, `FULL_DECODE_ONLY`, chunked
  prefill, cached prefixes and mixed prefill/decode. Mooncake V2 can pull KV on the decode side
  or push each layer from prefill with `use_layerwise=true`. The push runs after both
  the main and index cache writes for that layer.
- Actual allocator descriptors must retain the smaller pages. D80 alone does
  not prove service capacity improves: inspect page padding, total backing
  allocations, graph/workspace memory and the startup token capacity.

## Origin and Differences

- **Origin**: The group-16 FP4 packing helper in `msa_m3_compact_a8c4_cache`, including its rounding
  and BF16 group-scale rules. Numerical packing is reused unchanged. Prefill
  extends the existing `msa_m3_triton` paged GQA kernel's K/V loads with E2M1
  unpacking and group scales; the native dense/FP8 branch stays available.
- **Differences**: No FP8 mirror, no dual writes, no padding to D256. The fused
  wrapper suppresses dense stores. Single-head prefills with at least
  2048 active tokens stage only the incoming K/V rows in BF16, then pack
  64 rows per program before the cache is read or transferred. Short
  batches and pure decode still use the fused per-token writer.
  The public fallback selection remains internal. No new environment variable,
  HF override, or additional-config switch is introduced.
- **Specialization**: Existing shapes/strides and head counts remain kernel
  specialization inputs; the compact flag has two values. The scatter launches
  at most one program per vector core and strides over the active tokens.
  The token count is a runtime loop bound. Normal model dummy execution
  and graph capture compile the serving variants.
  Union unpacking uses one launch for both planes and one program per
  128 × 128 page per plane. Each program reads contiguous packed bytes and
  group scales using physical page strides, interleaves the two nibbles,
  and masks the final page using the request's KV length.
  Non-Union expansion uses one launch per plane, four KV heads and
  16 contiguous rows per program. Page strides and table width are runtime
  arguments. Only the temporary table uses a dense page numbering scheme.

## Integration checks

Run the MiniMax sparse attention and fused preparation integration tests.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/models/minimax_m3/test_msa_m3.py \
    tests/ut/models/minimax_m3/test_fused_sparse_prepare.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_union_prefill.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_m3_sparse_attn.py -k c4_prefill
```

Check both FP8 Union accuracy and Decode compatibility before deployment.
