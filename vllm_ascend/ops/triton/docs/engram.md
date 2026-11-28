# Engram kernels

## Responsibilities

Model code owns embedding tables, request state and auxiliary streams. The
Triton implementations live in `ops/triton`; moving them does not change the
table layout or arithmetic.

| Source | Operation and layout |
| --- | --- |
| `engram_lookup.py` | Gather global hash IDs from a local vocabulary shard. Device tables and registered host tables support BF16, INT8/FP32 scales and MXFP8/E8M0 scales. Each program writes one token/head row; out-of-shard IDs produce zeros and head padding remains untouched. |
| `engram_lookup.py`: `_decode_e8m0` | Decode unsigned exponent bytes. Code 0 represents `2^-127`, and 255 represents NaN. Mask sign extension before constructing FP32 bits. |
| `engram_lookup.py`: `encode_engram_offload` | Encode global hash IDs into MemFabric rank-slot entry IDs and publish the current chunk count. Invalid IDs reference a reserved zero row. |
| `engram_lookup.py`: `decode_engram_offload` | Read rows staged by native `entry_gather`, dequantize them and scatter into the token/head output. |
| `engram_lookup.py`: `_mapped_engram_gather_dequant_kernel` | Resolve each global hash ID against owner base addresses, read the packed mapped row and dequantize directly into the output. |
| `engram_hash.py` | Map tokens to requests, read preceding tokens from the current chunk, lookback window or slot cache, then calculate per-layer n-gram hashes. Image/dead tokens stop valid history. Empty requests must not steal another request's tokens. |
| `engram_lookback.py` | Gather the tokens preceding each request's chunk from device token history. Respect request-state reordering and fill missing history and padded requests with `-1`. |
| `engram_gate.py` | Fuse the FP32 normalization, key/query weighting, gate and residual addition used by native A5 Engram checkpoints. Retain the unfused operation order rather than contracting the residual into an FMA. |

## Current hardware usage

Hash generation and lookback gathering are shared model paths, including A3.
Lookup also serves A3 BF16/INT8 tables; its MXFP8 path is selected by
`ENGRAM_MXFP8`, currently an A5 capability. The fused `engram_gate.py` path is
selected by `ENGRAM_UNROTATED_GATE`, also currently an A5 capability. Moving
these kernels into `ops/triton` does not change their hardware routing. These
call-path descriptions do not establish A3 runtime validation or CI coverage.

An explicit `engram_offload` pool uses the encode, native `entry_gather`, and
decode sequence on A2/A5, and as a fallback when mapped addresses are unavailable.
On A3, a successful mapped-pool query selects `mapped_engram_gather_dequant()`.
It avoids encoded-ID and staged-row buffers. Neither path changes the local
Host UVA default when no pool backend is configured.

## MemFabric lookup layouts and specialization

### Encoded entry IDs and staged rows

For each table, owners divide the global row range into contiguous intervals
of `ROWS_PER_OWNER` rows. The encode kernel selects an owner from the `owners`
vector and computes:

```text
entry = owner_rank * ROWS_PER_SLOT + TABLE_OFFSET + local_row
```

The registered rank slot contains all configured tables and a reserved zero row.
Invalid IDs use that zero row; `count[0]` still records the current chunk's
`size`. Input IDs are INT64 with contiguous head columns and a runtime token
stride. `HEAD_START` and `LOCAL_HEADS` select this rank's input head columns.
`row_offset` selects a chunk within the flattened token/head requests.

Each staged row contains contiguous codes followed by one scale per 32 values.
Supported formats are BF16 without scales, INT8 with FP32 scales, and MXFP8
E4M3FN with E8M0 scale bytes. At width 256, the corresponding row sizes are
512, 288 and 264 bytes. Decode writes BF16 output, zeros invalid entries and
leaves padded heads untouched.

Model code calls `encode_engram_offload()` and `decode_engram_offload()` with
preallocated buffers. These wrappers derive strides, dtype flags and launch
grids; they do not allocate output storage or synchronize streams. The model
retains chunking and stream ordering around native `entry_gather`.

### Mapped gather and dequantization

`mapped_engram_gather_dequant()` receives an INT64 device vector of table base
addresses, in owner order, and uses the same global row IDs and packed row
formats. Each base already includes its table offset. The kernel calculates
the owning interval and a 64-bit byte address, then writes directly to a
contiguous `[tokens, padded_heads, width]` BF16 output. Empty requests return
without launching a kernel.

Mapped MXFP8 rows are read as bytes and decoded explicitly as E4M3FN. This
keeps the byte-addressed mapping kernel independent of native FP8 load/cast
support, including the handling of subnormals, signed zero and NaN encodings.
The typed device/staging kernels use native FP8 conversion. E8M0 scale
decoding is shared through `_decode_e8m0`.

### Compile-time parameters

| Kernel | `tl.constexpr` parameters |
| --- | --- |
| `_engram_offload_encode_kernel` | `ROWS_PER_OWNER`, `ROWS_PER_SLOT`, `TABLE_OFFSET`, `HEAD_START`, `LOCAL_HEADS`, `BLOCK` |
| `_engram_offload_decode_kernel` | `CODE_STRIDE`, `SCALE_STRIDE`, `WIDTH`, `GROUP`, `HEAD_START`, `LOCAL_HEADS`, `PAD_HEADS`, `QUANTIZED`, `MXFP8` |
| `_mapped_engram_gather_dequant_kernel` | `ROWS_PER_OWNER`, `ROW_BYTES`, `WEIGHT_BYTES`, `WIDTH`, `GROUP`, `HEAD_START`, `LOCAL_HEADS`, `PAD_HEADS`, `QUANTIZED`, `MXFP8` |

These values describe the configured table layout, dtype and TP head partition;
changing them can compile another kernel variant. `GROUP` is fixed at 32 by the
storage format, and encode uses a block size of 128. IDs and count contents
remain device data and do not specialize the kernels. Encode's `size` and
`row_offset`, and decode's `row_offset`, use `do_not_specialize` to avoid
value/alignment variants for request sizes and chunk offsets. Runtime ID
strides and vocabulary bounds retain Triton's normal specialization rules.
Argument types, tensor dtypes/alignment and constexpr values can still create
variants. No new warmup registry is added here.

## Cross-DP HBM lookup on Ascend 950

With HBM Engram and TP/PCP/DCP all set to 1, enabling
`EngramConfig.embedding_across_dp` lets the Engram group share table storage.
If hash heads do not divide evenly across the group and DP shared memory is
disabled, the model shards the flattened table by row and uses DeepEP-Ascend's
`EngramBuffer` for local and remote row fetches. DeepEP must provide
`fetch(..., use_tma_aligned_col_major_sf=False)`. The hash kernel can write
`int32` IDs in layer-major order, along with a per-token mask that includes
image tokens and padding. Masked tokens get in-range IDs for direct fetch.

The fetched rows are either decoded to BF16, staged in capture-sized MXFP8
buffers, or consumed directly as FP8 values and paired E8M0 scale bytes by the
TileKernels MXFP8 Engram gate. The Triton staging kernel clears masked heads
and replay padding. The direct path is used for eligible unrotated MXFP8 models
on a single stream, keeping the receive views live until the gate consumes them.

The deployment pipeline supplies the external DeepEP-Ascend and TileKernels
wheels for the target A5 Torch and CANN stack. TileKernels requires Python 3.12
or newer. For compiler-free serving, provision the matching DeepEP and
TileKernels device caches and the Engram Triton kernel cache used by the framework.

The hash layout, mask polarity and dispatch are covered by
`tests/ut/models/test_engram_v2_model_state.py`. Run
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_gate.py`
on Ascend 950 for numerical comparisons with the unfused gate and exact
comparisons for staging and replay padding.

## Memory and synchronization

Host lookup receives an NPU-visible pointer table created after ACL host-memory
registration. Pointers identify chunks so large tables do not require 32-bit
offset arithmetic across the whole allocation. The model must keep registrations
alive until the consuming stream finishes. Kernel execution does not register or
release host memory.

For host lookup, `vocab_start` and `vocab_end` define the global ID range
owned by the caller. `ROW_OFFSET` is the row offset from the first registered
chunk in the pointer tables to the beginning of that range. For an owned ID,
the kernel indexes row `ID - vocab_start + ROW_OFFSET`, then divides by
`CHUNK` to select the pointer and row within the chunk. Codes and scales must
use matching chunk boundaries and row offsets. An out-of-range ID reads the
row at `ROW_OFFSET` and writes zeros. The caller must ensure that row is valid.
The host lookup wrapper passes `codes.row_offset`, defaulting to zero when it
is absent. `ROW_OFFSET` is a `tl.constexpr`, so different offsets produce
different JIT specializations. The offset is fixed when the shared-pool view
is created, so these specializations are bounded by the number of distinct
view offsets rather than by token or batch shapes; the other launch arguments
were already compile-time constants before this change. No warmup registration
is added.

### Host lookup parameters and validation

`gather_dequantize_host_uva` in `models/deepseek_v41/engram/npu.py` is the
model-specific entry point. Its host buffers contain chunk pointer tables and
two-dimensional tensors describing row count, width and dtype; IDs have shape
`[tokens, hash_columns]`. The caller supplies the output or the wrapper
allocates BF16 output. The relevant kernel attributes are:

| Parameter | Meaning |
| --- | --- |
| `CHUNK` | Rows represented by each pointer-table entry. |
| `ROW_OFFSET` | First owned row's offset relative to the first pointer-table entry, in rows. |
| `WIDTH`, `GROUP` | Elements per row and elements per quantization scale group. |
| `HEAD_START`, `LOCAL_HEADS`, `PAD_HEADS` | Input head-column start, number of heads read, and output rows reserved per token. |
| `QUANTIZED`, `MXFP8` | Select whether and how scales and codes are decoded. |

**Supported modes:** Atlas A2 and Atlas A3. The shared-pool host lookup path
has not been hardware-validated on 950PR/950DT (A5); its device test skips on
A5.

The pointer tables must cover all rows in the owned range and use the same
chunk alignment for codes and scales. The kernel assumes a non-empty owned
range, valid registered pointers, a supported power-of-two `WIDTH`, and a
compatible `GROUP` when quantized. It is derived from the existing Engram
host lookup in vLLM-Ascend; this change adds the chunk-relative row offset for
unaligned shared-pool slices.

The row-offset boundary test uses NPU-resident chunk pointers and checks BF16
and INT8 results exactly against a PyTorch reference. It does not validate
host registration or MemFabric. Run it on a supported Ascend device with:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_host_lookup.py
```

Output has shape `[tokens * pad_heads, width]`. Only `local_heads` rows per token
are written, starting at output head zero; `head_start` selects the corresponding
input ID columns. These two offsets must not be confused.

For MemFabric staging, the caller registers and owns the HBM destination, and
native `entry_gather` queues its completion dependency before decode consumes
the rows. For mapped lookup, the caller owns the pool and base-address vector.
Keep all referenced allocations alive through execution and graph replays;
drain execution and retire referencing graphs before releasing the pool.
The kernels do not establish model-level collective or stream ordering.

## Validation entry points

CPU unit tests cover pool routing, contributor/consumer ownership, chunk
boundaries and backend selection:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/models/test_engram_offload.py \
  tests/ut/models/test_engram_unified_dispatch.py
```

Run the mapped-kernel accuracy and graph-replay tests on an NPU:

```bash
python -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mapped_engram_lookup.py
```

The NPU tests compare against PyTorch gather/dequantization with exact BF16
results. They cover BF16, INT8 and MXFP8, empty and nonempty requests,
noncontiguous token strides, owner boundaries, invalid IDs, padded heads, and
changing ID contents between graph replays. They use synthetic owner buffers;
real MemFabric registration and cross-node connectivity require integration
tests in addition to these kernel tests.

Run the native encode/decode accuracy test on an NPU:

```bash
python -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_offload_lookup.py
```

It executes the production native lookup with synthetic owner slots, checks
encoded IDs and counts exactly, and compares decoded BF16 results with PyTorch.
Cases cover nonconsecutive owner ranks, table offsets, the reserved zero row,
a partial final shard, noncontiguous token strides, and chunk boundaries within
a token's heads. BF16 and INT8 run on supported NPUs; native MXFP8 cases require
the `ENGRAM_MXFP8` hardware capability. This test does not exercise RDMA or URMA.

## HY4 Flash adapter

Detailed HY4 interfaces are documented separately for [hash preparation](hy4_engram_hash.md),
[mapped lookup and grouped RMSNorm](hy4_engram_lookup.md), and
[gate/residual updates](hy4_engram_gate.md). The shared DSv4.1 interfaces below
retain their existing contracts.

The HY4 operators are organized by operation under [hy_v4_flash/](../hy_v4_flash/),
in three modules: `engram_hash.py` for history/hash preparation,
`engram_lookup.py` for lookup, grouped RMSNorm adapters and persistent-buffer
writes, and `engram_gate.py` for Prefill gate/residual epilogues.
The [inventory](../README.md#hy4-flash-operators) links every implementation.
They are reused from PR #24524. The model owns TP-partitioned table storage, same-node
DP sharing, checkpoint loading, host registration and mapping lifetimes.

### Description and parameters

The hash algorithm XORs signed 64-bit token products and takes positive
remainders in each head's prime bucket. Lookup resolves a TP-local row,
converts BF16/FP8/groupwise INT8 storage to FP32 and preserves the caller's shard mask.
Decode delegates the complete normalization/dot/gate/residual update to
`vllm.models.hy_v4_flash.common.engram_ops.gated_update`. Prefill uses public
CANN RMSNorm for eligible BF16 key/query/value tensors and retains the fused
BF16 gate/residual epilogues.
These HY4 wrappers target Ascend 950; other hardware uses the tensor fallback.

| Parameter family | Direction | Shape and meaning | Type/layout |
| --- | --- | --- | --- |
| Token IDs, lookback and query starts | Input | Packed tokens, request history and boundaries | Contiguous INT32/INT64 |
| Token map, multipliers, primes and offsets | Input | Checkpoint-derived per-layer hash state | INT32/INT64 |
| Table pointers and vocabulary range | Input | Registered local table addresses and shard bounds | INT64 pointers; host integer bounds |
| Row IDs and rows | Input/output | `[tokens, local_heads]` hashes, `[tokens, local_heads, width]` rows | INT32/INT64 hashes; FP32 row output |
| Gamma, gates, value and residual | Input/output | Per-head norms and `[tokens, hc, hidden]` residual update | BF16/FP32, wrapper-validated strides |

`flash_prefill_hash` writes request-local signed-int64 n-gram hashes into
INT32 `[layers, tokens, heads]` output, retaining lookback, visual/dead-token
and padding rules. `gather_flash_engram_rows` reads registered BF16 or FP8
rows into FP32 `[tokens, local_heads, width]` output. Negative IDs produce zero rows;
BF16/FP8 indices are clamped to the owned vocabulary interval, matching the
existing CPU table path. With `int8_group > 0`, the same wrapper reads INT8
codes and FP32 group scales from separate read-only mappings and computes
`float(code) * scale[row, column // int8_group]` on the NPU. INT8 IDs outside
the local TP shard produce zero rows. Group size must divide row width, and
both mappings must be available; otherwise the model keeps its CPU lookup.
The wrapper accepts a contiguous FP32 output buffer without allocating a
second output. Strided hash columns are packed before the launch; table
row offsets retain 64-bit arithmetic across pointer chunks.

The generic chunked read uses the HY4-local `host_uva_engram_gather` in
[`hy_v4_flash/engram_lookup.py`](../hy_v4_flash/engram_lookup.py). Row-FP8,
clamped-ID and padded-width modes retain HY4's BF16 row scales, non-power-of-two
widths and FP32 outputs. Its kernel is isolated from DeepSeek's host-UVA entry:
shared `ops/triton/engram_lookup.py` is byte-identical to main, including its
fixed BF16 rounding even when a caller provides an FP32 destination.
Neither lookup becomes a CPU lookup or separate gather/dequantization sequence.
HY4's four-layer BF16, tiled BF16 and adaptive row-reuse kernels remain intact.

Lookup normalization delegates to the HY4-local `layer_norm_fwd_npu` with per-head gamma,
invalid-hash masks, optional precomputed inverse RMS and explicit reciprocal
rounding. Other callers retain the public operator's existing defaults.
The upstream `gated_update` consumes Decode key/value projections and learned
per-channel residual scales. Prefill retains its projection/all-reduce layout
and fused gate/residual epilogues; key/query RMSNorm and value inverse RMS
delegate to `torch_npu.npu_rms_norm` for the supported BF16 scheduling buckets.
The local ordered-dot, norm-squares/products and value-inverse kernels are
removed. No projection packing or BF16 collective reduction order is changed.
The four-layer Decode gather and row-scatter wrappers write the model's
persistent graph inputs for compatible callers. Capture and replay are owned
by the common graph manager.

[engram_hash.py](../hy_v4_flash/engram_hash.py) owns both
`fused_engram_hashes` and `gather_engram_lookback`. The former writes request-local hashes and
optional RoPE positions, including padding and an optional compact hash copy;
the latter reuses the common Engram lookback kernel. Inputs and histories have
contiguous rows, INT32 hash outputs may be capacity slices, and the optional
compact copy has the same shape and dtype with contiguous storage. ModelState
allocates these layouts and checks the query-length bound before selection.
Wrappers retain the empty-output guard and do not repeat fixed-layout checks
on every step. They allocate no additional device output and synchronize no
CPU lengths.

Layout, width, grouping and dtype are compile-time choices. Request lengths
and hash contents remain runtime values where declared by the kernel. The
fused preparation's NTOK/NREQ, strides and query bound remain constexpr values;
changing them can compile another variant. This cleanup does not change those
keys or add a JIT warmup registry. Lookup wrappers retain eligibility checks
and tensor fallbacks. Imported CPU regression
coverage checks hash boundaries, projection packing, shared storage, reload
and read-only registration. BF16/INT8 NPU cases live in the corresponding
`test_hy4_engram_*.py` files. End-to-end performance remains unqualified.

### Implementation organization and shared reuse

The eight HY4 Engram implementation files are consolidated into three:

| Module | Responsibility |
| --- | --- |
| `engram_hash.py` | Request history, checkpoint hash rules, optional fused RoPE preparation |
| `engram_lookup.py` | BF16/FP8/INT8 lookup, isolated grouped RMSNorm adapters, four-layer graph-buffer writes |
| `engram_gate.py` | Prefill gates, residuals and fused gate/residual epilogues |

There are no forwarding modules at the five removed paths. All numerical
functions, public wrapper bodies, launch grids/options and eligibility guards
are retained. This is a file/entry-point consolidation, not a new numerical
fusion: the 17 JIT definitions, including device helpers, are unchanged.
Existing tests continue to exercise each operation independently.

The common Engram lookback/request-index kernels, E8M0 decoder and upstream
HY4 Decode `gated_update` remain reused. HY4 mapped lookup and normalization
now own separate entry points and kernels in this same module. Both shared
`engram_lookup.py` and `layernorm_gated.py` match main byte-for-byte; legacy
signatures, JIT source/dependencies, rounding and launches are retained.
DeepSeek model files and worker/graph configuration are unchanged.
HY4's normalized value, learned per-channel residual scales and BF16
intermediate boundaries prevent substituting the DSV4.1 gate unchanged.

### Origin, constraints and tests

The BF16/FP8 implementation is reused from #24524. The INT8 extension adds
on-device group dequantization in the existing mapped-row kernel while
retaining the CPU multiply order. At execution snapshot
`0815cd598599bca954e4cf0ef695e633ac360fd2`, all 60 selected HY4 operator cases
passed three times on Ascend 950DT/CANN 9.3.0, with zero failures or skips.
Each run includes 33 Engram hash/lookup/normalization/gate/residual cases.
Mapped INT8 matched the CPU reference exactly, including partial mappings,
TP bounds above 2^31, group widths, output-buffer padding and pointer chunks;
BF16 and FP8 lookup cases also passed. Mapped INT8 tests prohibit calls into
the CPU gather/dequantization functions. No throughput or ITL benefit is
claimed from these correctness checks.
Mapped tables and address tensors must stay alive until all NPU reads finish;
the model owns registration cleanup. FP8 row scales and INT8 group scales
remain distinct formats. Wrapper guards retain safe tensor lookup for
unsupported layouts. Model Runner graph capture is outside this PR's scope.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_*.py
```

### Grouped RMSNorm adapter

`engram_lookup.py` contains the layout adapters `fused_lookup_norm` and
`apply_lookup_norm`, backed by an isolated normalization specialization. Inputs
are FP32 `[tokens, heads, width]` gathered rows and gamma `[heads, width]`;
output is caller-selected BF16/FP32 with the same shape. Decode accepts
strided `[tokens, heads]` hashes and stages them contiguously; negative hashes
zero the row before normalization. Prefill rows are already masked.

The HY4-local `layer_norm_fwd_npu` keyword-only options are:

| Option | Contract |
| --- | --- |
| `row_mask` | Optional contiguous integer `[tokens, groups]`; negative entries zero inputs. RMSNorm only. |
| `inverse` | Optional contiguous FP32 `[tokens, groups]` inverse RMS, consumed without recomputing statistics. RMSNorm only. |
| `rstd_mode` | `reciprocal` (unchanged default), `rsqrt`, or `corrected_reciprocal` (sqrt followed by an FMA-corrected reciprocal). |
| `return_rstd` | Defaults to true for this local adapter. False avoids allocating/writing unused inverse statistics. |

Nondefault RMS modes disable contraction and graph arithmetic rewrites.
The legacy public operator is unchanged and does not accept these HY4-only
keywords. The isolated implementations retain the qualified arithmetic,
launch geometry, compiler options and output allocation expressions. Moving
HY4 kernels changes their JIT source keys; no startup improvement is claimed.
No new
configuration keys or environment variables select these operator details.

### Consolidation validation on Ascend 950DT

The 2026-12-13 consolidation retains the ASTs of all 32 functions in the eight
original Engram modules. The existing real-NPU suite passed **93 cases**;
HY4 CPU regression passed **248 cases and 20 subtests**, and the separate
public/DeepSeek Engram CPU selection passed **315 cases**. There are no new
test files or nightly routing entries.

Twenty-four matched old/new operator pairs are bit-exact in eager execution,
graph execution and replay after changing input values. They cover gates,
T512/T8192/T16384 gate/residual epilogues, masked/precomputed grouped RMSNorm,
four-layer buffer writes, lookback and real read-only mapped BF16 tables.
Both sides use the same card, inputs, libraries and launch options. Timing
captures ten calls per graph, measures twenty replays per sample and alternates
old/new order across nine samples. The preserved resident service was idle;
no model inference load was sent.

| Local operator scenario | Before, microseconds | After, microseconds |
| --- | ---: | ---: |
| Four-layer read-only UVA, B8/Q6/H16/D96 | 78.619 | 78.591 |
| Four-layer read-only UVA, B16/Q6/H16/D96 | 150.801 | 150.796 |
| Four-layer read-only UVA, B32/Q6/H16/D96 | 289.725 | 289.762 |
| BF16 gate/residual, T8192/H4/D3072 | 267.847 | 268.785 |
| BF16 gate/residual, T16384/H4/D3072 | 551.305 | 552.368 |

These observations show steady operator latency parity, not a model ITL or
throughput improvement. The singleton-column comparison initially failed
because its byte view retained stride four; a supplemental run uses fresh
flat comparison buffers and passes, without a production change. Both the
initial raw result and supplemental result are retained. Full-model accuracy
and end-to-end performance were not rerun for this file relocation.

A separate integration with #25730 `74ba2f35` and latest #25715 `e02fc9f0`
passed 151 unique real-NPU cases: 138 passed in the combined run, then the
13 native-input cases initially skipped by an obsolete RoPE-module presence
guard passed separately after that guard was aligned. The private integration
also aligns the native input import to `mrope_factors` and retains the target
C8 composite implementation. Its CPU selection passed 258 cases and 23
subtests. This is operator compatibility evidence, not full-model accuracy
qualification for the published companion heads.

Compile-time geometry, flags, grids and launch options are unchanged. Moving
JIT definitions can require cached artifacts to be regenerated; cold compile
and cache restoration were not quantified. Existing startup/capture warms
the selected variants before steady measurements.

### Large Prefill epilogue

For contiguous BF16 values and gate dots, four channels and hidden width 3072,
Prefill blocks with `4096 < tokens <= 16384` reuse `engram_gate_residual`.
The existing FP32 `square/mean/epsilon/rsqrt` inverse computation is retained.
The gate, two gamma/value scaling operations and residual then use one existing
kernel instead of four calls. Projection packing, TP reductions and BF16
rounding boundaries do not change. Other shapes retain their existing paths.
The T4097/8192/16384 numerical cases compare against the prior GPU composition
exactly, including inactive rows. Operator timing excludes the unchanged
inverse calculation; it does not establish a model-throughput improvement.

### Isolation from legacy public kernels

The HY4 specializations live in this existing module. The two shared files
`ops/triton/engram_lookup.py` and `ops/triton/layernorm_gated.py` match main
byte-for-byte. Old callers keep their original signatures, BF16 intermediate
rounding, allocation/launch rules and JIT source keys. In particular, the
legacy INT8 lookup still rounds through BF16 when its destination is FP32.
HY4 alone uses the isolated FP32 output and strict RMSNorm modes.

The five relocated functions retain their ASTs, and all sixteen pre-existing
functions in the HY4 lookup module also retain theirs. No new implementation
file or configuration key is added. Two local JIT definitions replace the
shared extensions, so HY4 has 69 definitions over 19 implementation modules;
this trades a little duplication for isolation. The shared E8M0 decoder and
Engram input/history helpers remain reused without changing their source.

On Ascend 950DT/CANN9.3, 101 native cases passed, including original public
LayerNorm/gated RMSNorm, BF16/INT8/MXFP8 lookup and FP32-destination legacy
rounding. Thirty-three paired operator checks match byte-for-byte in eager,
graph execution and changed-input replay: twelve legacy pairs against main,
and twenty-one HY4 pairs against the preceding implementation. Legacy JIT
keys match main. HY4's relocated kernels have new keys; first dispatch was
recorded separately, but cache-empty compilation and full-model startup were
not measured. No full-model accuracy or ITL result is attributed to this
isolation step. Existing hardware and shape coverage limits still apply.
## SSD FP8 tables on A5

SSD tables and cache planes preserve the existing DDR lookup layouts:

| Checkpoint codes | Cached codes | Cached scales | Packed row bytes |
| --- | --- | --- | ---: |
| INT8 | INT8[256] | FP32[8] | 288 |
| FP8 E4M3 | FP8 E4M3[256] | E8M0[8] | 264 |

A5 code and scale bytes are copied unchanged from the checkpoint. A3 retains
its existing E8M0-to-FP32 scale expansion. Typed cache planes use the unmodified
DDR UVA wrapper and kernel; no SSD-specific dequantization branch is needed.
A single cache requires the same encoding across its Engram layers.

FP8 artifacts use `engram-fp8-e8m0-aos264-v1` and a checkpoint-specific
directory. Existing INT8 artifacts retain their format and reuse identity.
Completed tables are reused after source identity and integrity checks.
The earlier experimental FP8/FP32 layout is rejected and must be regenerated.
FP8 model initialization requires `ENGRAM_MXFP8` hardware support.

Rebuild the host-side `engram_ssd_c` library when installing this change.
The native reader now accepts the row width when opening a table and copies
eight scale bytes for FP8 or 32 for INT8. The existing INT8 ABI is retained;
an old library reports a rebuild requirement when asked to read FP8.
This change does not modify the NPU UVA kernel.

Packing and reuse tests: `tests/ut/model_loader/test_engram_ssd_fp8.py`.
Real SSD fill/UVA and DDR regression tests:
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_ssd_lookup.py`.

### Starting an A5 SSD service

Use an A5-compatible checkpoint with native FP8 Engram weights. For the
validated DeepSeek-V4.1-Flash-1017 checkpoint, select
`--quantization deepseek_v4_fp8` and set `enable_fused_mc2` to `0`.
The following is the tested eight-NPU pure-Prefill configuration; substitute
your checkpoint and local SSD paths. Merge additional settings when adapting
an existing launch command.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1024
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_ALGO=level0:fullmesh
export HCCL_DETERMINISTIC=true

vllm serve /path/to/DeepSeek-V4.1-Flash-1017 \
    --quantization deepseek_v4_fp8 \
    --tokenizer-mode deepseek_v41 --api-server-count 1 \
    --tensor-parallel-size 1 --pipeline-parallel-size 1 \
    --prefill-context-parallel-size 8 \
    --data-parallel-size 1 --data-parallel-size-local 1 \
    --enable-expert-parallel --max-model-len 139264 \
    --max-num-batched-tokens 8192 --max-num-seqs 32 \
    --block-size 128 --gpu-memory-utilization 0.90 \
    --safetensors-load-strategy lazy --enforce-eager \
    --compilation-config '{"cudagraph_mode":"NONE"}' \
    --no-enable-prefix-caching \
    --additional-config '{
        "enable_cpu_binding": true,
        "enable_fused_mc2": 0,
        "enable_flashcomm1": false,
        "enable_shared_expert_dp": true,
        "multistream_engram_overlap": false,
        "enable_force_eplb": false,
        "engram_ssd": {
            "path": "/local/ssd/engram",
            "host_memory_bytes": 32000000000,
            "threads_per_disk": 16,
            "queue_depth": 128,
            "io_setup_events": 1280,
            "layerwise_overlap": true,
            "prefill_lookahead": true
        }
    }'
```

No manually generated table is needed. The SSD path must have space for the
packed checkpoint (approximately 189 GiB for this checkpoint) and temporary
preparation overhead. `host_memory_bytes` budgets host DDR memory, not HBM.
Normal caching is used unless explicit experiment overrides are supplied.
The communication environment above describes the tested A5 deployment, not
new library defaults.

The added tests check byte preservation, scale decoding, artifact reuse,
rejection of obsolete FP8 manifests, cross-4KiB reads, single/dual-disk
fill and merged reads, and gather output against a PyTorch reference with
exact comparison (including NaNs). The native 264-byte layout passed these
component tests on A5. Full-model startup and 128K-input/1-token-output
Prefill also passed on eight Ascend950DT NPUs with the configuration above.
Three warmed requests had TTFTs of 5.672, 5.416 and 5.456 seconds (median
5.456 seconds); the first warmup took 80.930 seconds and is reported
separately. These measurements used normal caching and independent random
word-sequence inputs, with the profiler configured but inactive.
PD Decode, evaluation-dataset accuracy and full-model A3 regression testing
remain unvalidated for this revision. The INT8 packing bytes and artifact
identity match the prior revision; INT8 reader/UVA component tests also
passed on A5. Earlier FP8/FP32 results do not validate this native format.
