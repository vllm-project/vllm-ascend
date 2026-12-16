# HY4 Flash paged attention and graph inputs

## Description

The HY4 operators under [hy_v4_flash/](../hy_v4_flash/) are organized by
operation; the [inventory](../README.md#hy4-flash-operators) lists their modules.
They are reused from PR #25730 at `3ee7a064`. The kernel arithmetic is retained.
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

### Public FlashMLA for window Decode

The model-owned [FlashMLA adapter](../../../models/hy_v4_flash/flashmla.py)
reuses the public [FlashMLA implementation](../../../attention/flashmla.py)
and `AttentionMaskBuilder`, without changing the public adapter. A model-owned
operator callable supplies HY4's learned sink while the public adapter retains
input validation, metadata generation and attention dispatch.
Its eligibility is A5 PD consumer, FP8 KV,
64 local SWA heads, window512, 64/128-token pages and the hybrid cache manager.
Uniform Q1..Q6 graph Decode uses this path when both packaged FlashMLA operators
are available. Other modes retain the packed C8 attention path.

FlashMLA consumes dense BF16/FP16 token rows; it cannot read HY4's packed C8
encoding or the token strides introduced by IndexPool/position sidecars.
HY4 retains the transferable C8 cache and materializes only each active
request's recent **quantized and dequantized values** in a BF16 ring per SWA
layer. These rings are independent even when the original C8 pools overlay.
The BF16 rings use the public adapter's128-token pages, independently of
the original C8 pool's64/128-token pages. Each request reserves6 pages
(768 rows). The extra page protects the first Q6 query's window
when current tokens wrap around. Page zero is reserved for inactive padding.

Allocation is bounded by `max_num_seqs`, independent of primary KV pool size
and prefix length. It happens in the attention post-load hook, inside the
model-loading memory profile, so the fixed reserve is subtracted before KV
capacity is planned. Weight reloads retain captured ring addresses. Thirty
SWA layers with16 request slots use about0.40 GiB;128 slots
reserve about3.17 GiB, including zero pages but excluding masks, graph metadata
and workspaces. This reserve still reduces available KV capacity.

The model binds a stable GPU vector of request-state slots from
`input_batch.idx_mapping` on every step. It survives batch reorder; padding
is set to-1. A stable GPU flag marks new and preempted/resumed requests. Decode
admission flags reuse the existing IndexPool preparation and storage, with no
second request tracker or host-to-device flag copy. Decode
graphs restore their prior512 C8 rows directly into BF16 ring slots through the
common C8 dequantizer, before the current Q1..Q6 writer. Warm requests skip these
stores. This preserves the first query's history and avoids forcing the whole
batch into eager execution on admission. It adds no dense BF16 scratch pool.
Naturally eager batches seed new requests' last512 rows and refresh only
scheduled rows for already seeded Decode requests. One shared batch plan feeds
the existing batched compact C8 reader and ring writer for all SWA layers;
there is no per-request gather loop. Removal discards admission
state, so a reused slot cannot inherit another request's history. An admission
batch refreshes exact CPU sequence lengths once for the existing eager attention
path; async CPU upper bounds must not enter that path. Graph admission needs no
device-to-host synchronization. Service comparisons include new admissions.
Steady
Decode writes only current token slots using the original C8 quantizer outputs.
It never expands six separate512-token windows.

FlashMLA receives the full **bounded ring pool**, a small rebased ring page
table, and the layer's learned sink and scale. `mask_mode=4`, `win_left=511`
and `win_right=0` trim the window internally. The public mask builder retains
one INT8 `[2048,2048]` mask. Ring geometry and one device-generated schedule
are shared across matching SWA layers within a forward/stream; captured ops
refresh request mappings, lengths, tables and metadata on every replay.
Clipped Q6 prefixes keep their original logical positions. Padding outputs
are explicitly zero. The FlashMLA branch precedes the legacy window geometry.

CPU contracts are in `tests/ut/models/test_hy_v4_flash_flashmla.py`, including
request reorder/reuse, cold admission, preemption, exact C8-derived values,
independent layer state and two complete ring wraps. The FlashMLA cases in
`test_hy4_native_model.py` compare against original compact C8 attention on A5
with changed-input ACLGraph replay, long positions, reorder, reused slots,
clipping and inactive ranks. CPU results do not establish A5 or real-weight
accuracy; those gates and service performance must be qualified separately.

The source is #25730 at `3ee7a064`. The cleanup merges duplicated host-side
dispatch and launches, moves model-owned launches behind public wrappers and
deletes two unreferenced kernels. Core dimensions, C8 formats, FP8 rounding
boundaries, IndexPool selection policy and hardware fallback eligibility are retained.

Paged field copies share `gather_paged_field.py`: contiguous page ranges,
selected word-aligned fields and raw C8 rows use one kernel with their existing
tiles and output formats. The contiguous range keeps one table load per page;
indexed copies retain their table/cache/input strides. Raw C8 padding still
clamps to position zero. The dequantizing reader in `c8_sparse_attention.py` instead
zeros negative positions; it also emits separate BF16 K/V for contiguous banded
attention. Its K/V rounding and store order match the original banded reader.
These entries add no data-preparation launch or intermediate slot-ID tensor.
`copy_c8_rows_to_bf16` uses the same reader with destination row indices to
restore request rings in place. It accepts contiguous NPU C8 `[rows,1000]`,
batched INT32/INT64 page tables and logical/destination indices, 64/128-token
pages, and contiguous BF16 `[ring_rows,576]` output. Negative logical or output
indices preserve the destination. FP32 dequantization rounds once at the BF16
store, and no temporary dense KV is allocated. Its constexpr layout keys match
the existing reader, adding only the optional indexed destination; changing
request flags, sequence lengths or table contents on replay does not compile.

### C8 sparse attention composition

`c8_sparse_attention.py` owns the packed-C8 attention preparation and read
stages. It replaces the separate `gather_c8_rows`, `gather_c8_qk`,
`gather_compact_c8`, `compact_c8_metadata` and `window_c8_selection` modules.
The existing public wrappers remain the production entry points, imported
from the consolidated module; no compatibility files or extra dispatch layer
remain. `c8_layout.py` still holds the layout contract shared with cache writes.
IndexPool selection and cache-writing operators remain separate.

One `_prepare_c8_candidates` kernel specializes for logical sliding windows,
metadata-only sparse rows, or stable candidate compaction. Optional outputs
are eliminated at compilation: compaction still emits only positions/masks,
while metadata paths emit INT32 valid lengths, lengths clamped to one and
contiguous CANN indices. Window and compaction inputs keep their original
order, strides, padding and all-inactive-row behavior. Rows above 2048
candidates share bounded scans; compaction retains its 8192-candidate
eligibility limit. Metadata-only K8192 rows also avoid UB overflow.
The existing launch tiling/options are retained for each mode. There is no
extra preparation launch, workspace, synchronization or model switch.

The dequantizing reader, fused FP32 QK stage and CANN attention call retain
their arithmetic and compile/launch options. Window metadata and sparse
metadata share the new preparation implementation; neither computes QK.
The standalone A5 tests compare candidate IDs, masks and lengths exactly,
including changed-input graph replay. Attention retains the independent FP32
softmax/sink reference. Same-card old/new timings are reported separately
from full-model accuracy and ITL.

### Operator file consolidation

The HY4 directory has 20 implementation modules, excluding `__init__.py`.
The 69 JIT definitions, including device helpers, are retained. This
organization changes imports and placement only: numerical function bodies,
wrapper contracts, allocations, launch grids and compile options
remain unchanged by the consolidation. The later device-check cleanup removes
redundant NPU predicates in the model backend; operator capability checks remain.

- `engram_lookup.py` owns the HY4 grouped-RMSNorm adapters; both existing
  common RMSNorm modes and their output/mask behavior are retained.
- `engram_hash.py` owns the lookback adapter and continues to launch the
  unchanged common lookback kernel.
- `pool_norm.py` owns both existing pooling/statistics implementations;
  their distinct reduction order and native rsqrt calls are preserved.
- `indexpool_cache.py` owns group-address computation, authoritative
  transferable key reads/writes, and local scoring-page refresh/update.
  These remain separate implementations with their existing write masks.
- `encode_indexpool_fp8.py` owns the Prefill rounding kernel as well as
  the existing encoders. IEEE division, signed-zero/nonfinite handling and
  the different Prefill/Decode rounding boundaries are not combined.
- `indexpool_rope.py` owns the native rotary-input packer and the final
  IndexPool output copy/cast helper. The original native path remains.
- `pack_attention_projections.py` owns the Prefill full-field pack and
  Decode rotary-only pack. Decode keeps its original non-rotary/latent
  views and RMSNorm input strides; it does not use the Prefill packer.

No compatibility shim files or replacement fallback are introduced. The
separate RoPE/Hadamard/FP8 numerical-fusion experiment is not part of this
placement-only change.

## Compilation and tests

Reference IndexPool encoding and pooling reuse the paired vLLM HY4
`fwht_quantize` and `gated_pool` mathematics. Decode fused encoding, Prefill
matrix encoding and fused pooling retain their existing kernels and dispatch.

Geometry, dtype and selected tile sizes specialize Triton kernels. Request
lengths and hash contents are runtime values; data pointers must remain
alive through outstanding NPU reads. These are model-specific operators,
not replacements for upstream kernels. Existing eager/JIT/capture startup
warms the variants used by the selected backend; there is no new registry.
`engram_hash.py:fused_engram_hashes` and
`engram_hash.py:gather_engram_lookback` are the public preparation entries. Model code does not launch their kernels directly.
ModelState owns their preallocated buffers and fixed metadata layouts; the
wrapper does not recheck those setup invariants on every decode step.

CPU regression lives in the existing `test_hy_v4_flash.py` file. Single-card tests live in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/`, with one file per
operation. The existing A5 `singlecard-ops-a5` nightly entry collects this
directory recursively. Device marks use `get_ascend_device_type()` and
`AscendDeviceType.A5`, matching other operator tests.

### Representative accuracy cases

The suite uses explicit parameter rows instead of multiplying independent
parameter lists. It has **85 HY4 cases** across seven operation-aligned test files. The selection retains
each implementation category and the regression boundaries below; it is not
a line/branch coverage percentage.

| Test file | Cases | Retained behavior |
| --- | --- | --- |
| `test_hy4_engram_lookup.py` | 28 | BF16/FP8/INT8 lookup; empty/strided hashes and pointer chunks; read-only mappings, TP offsets and output sentinels; grouped RMSNorm and precomputed inverse, Prefill T4096 |
| `test_hy4_c8_sparse_attention.py` | 24 | Paged/dequantizing and compact reads; empty and B1/B8/B16/B32 inputs; K2049/4096/8192/8193; stable masks and buffers; no fused-path fallback; changed-data graph replay; learned sinks and FP32 softmax reference |
| `test_hy4_gather_paged_field.py` | 6 | Empty/strided byte fields, raw rows, partial pages and changed-table graph replay |
| `test_hy4_write_c8_rows.py` | 3 | Singleton/non-unit strides; one/three coordinate axes; invalid slots; byte-exact writes |
| `test_hy4_engram_hash.py` | 4 | Mixed empty/partial requests; B8/B16/B32; RoPE on/off; eager and graph replay; padding and persistent buffer identity |
| `test_hy4_select_indexpool.py` | 6 | BF16/FP8 B1/B16/B32; independent TopK reference; partial-group tails; per-request policy |
| `test_hy4_engram_gate.py` | 14 | Upstream Decode gated update; CANN Prefill composition; learned scales, BF16 residual rounding and inactive rows; large-block fused epilogue at T4097/8192/16384 matches the prior composition exactly |

Index/hash/mask and copied-byte results require exact equality. Compact C8
values round the FP32 reference once to BF16 and then require exact equality.
Floating-point gates and attention retain the existing tolerances. The
mapping-complete INT8 cases prohibit CPU gather/dequantization. Shape rejection
and CPU fallback behavior remain covered by the CPU suite.

Run on real A5 hardware:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_*.py
```

The reorganized selection at `0815cd598599bca954e4cf0ef695e633ac360fd2`
passed in three separate pytest processes on Ascend 950DT with CANN 9.3.0:
**60 passed, zero failures/errors/skips in each run**. All three runs collected
the same case IDs and retained the repository e2e/ops fixtures. Native logs,
JUnit XML and execution/source evidence were downloaded and SHA256-verified.
The compact-gather test patches the fallback binding consumed by the wrapper,
so a supported fused layout cannot pass by silently taking that fallback.

The earlier 95-case result belongs to `cc6b405e`, before this organization/test
reduction. Kernel arithmetic, launch grids, compile options and eligibility
conditions are unchanged by the file split. These operator results do not
qualify full-dataset model accuracy or end-to-end performance.

Prior Ascend 950DT operator regression passed 36 cases, including exact INT8
lookup equivalence and C8 page/scale/padding checks. Real W4A4 P DP2 +
W4A8 BF16 RTG16 D DP2 completed 12/12 AISBench requests with remote KV
and target graph replay using the common graph manager. The official
CUDAGraph statistics reported FULL mode on both Decode ranks. These
functional checks, CPU tests and the
source-copy audit do not qualify dataset accuracy or performance.

`test_hy4_engram_gate.py` retains the three independent Prefill residual cases,
including the optional precomputed inverse.

## Per-operator interface documents

The overview is not a substitute for the operator contracts. Each implementation
module has a linked interface document in the [HY4 inventory](../README.md#hy4-flash-operators).
These record public signatures, parameters, mutation/alias rules, graph lifetime,
JIT specialization inputs, references and actual test entry points. Modules with
no dedicated NPU test state that coverage gap explicitly. `attention_geometry.py`
contains constants only and is covered by this layout overview.
