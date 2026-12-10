# Engram kernels

## Responsibilities

Model code owns embedding tables, request state and auxiliary streams. Shared
Triton implementations live in `ops/triton`. HY4-specific kernels live with the model.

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

## HY4 Flash on Ascend 950DT

The model-specific kernels live in [engram_kernels.py](../../../models/hy_v4_flash/engram_kernels.py).
HY4 keeps table ownership and checkpoint loading in its model layer. The
worker schedules native BF16 host lookup and owns the pinned buffers until
the device has consumed them. The model uses the V4.1 host registration
implementation for private and DP-shared UVA tables.

- `engram_kernels.py` gathers HY4 rows into FP32 outputs shaped
  `[tokens, local_heads, width]`. A negative hash produces zero. A positive
  hash outside the local vocabulary is clamped to the shard boundary. FP8
  tables use one BF16 scale per row. Contiguous BF16 mappings retain their
  batched and repeated-row paths.
- HY4 groupwise INT8 checkpoints use the model lookup fallback. It gathers
  the INT8 codes, multiplies by their FP32 group scales and zeroes hashes
  outside the local vocabulary shard before returning rows on the input device.
- `engram_kernels.py` applies HY4's learned per-channel residual scales. The
  single-channel, four-channel and fused-residual Prefill paths use the same
  gate calculation, including BF16 rounding after scaling, square root and sign.
  Decode retains its packed and individual projection paths.

### HY4 host lookup control and four-layer Decode lookup

HY4 uses the same `--engram-config '{"cpu_offload":true}'` control as
DeepSeek V4.1 for both Prefill and Decode host lookup. No additional-config
option or environment variable is required. On a dedicated Decode worker
with FULL graphs on Ascend 950, eligible BF16 or TP1 group-16 INT8 tables
use read-only mappings, including mapped FP32 scales for INT8. The CPU still loads the checkpoint. With all
tables mapped, the hash kernel writes only the graph hashes. The lookup
consumes them on the same stream before replay. A missing mapping retains
the CPU lookup and its compact hash staging buffer. Shared registration
errors still propagate at startup.

`try_gather_decode_engram_rows` takes INT32 hashes of shape
`[4, tokens, heads]`, four INT64 pointer tables, four exclusive vocabulary
ends, and four contiguous FP32 outputs of shape `[tokens, heads, width]`.
The caller owns each mapping and its graph buffers. Each pointer table
starts with the device address of a complete contiguous BF16 table of
shape `[vocab_end, width]`. The hash view may retain a larger layer stride.
The kernel launches once across four layers, uses 64-bit address offsets,
zeros negative IDs and clamps large IDs separately for each layer.
The token count is dynamic. It only writes the active output views.

The wrapper returns true after submission or for an empty prefix.
Unsupported layouts return false before launch. Sharded tables and other
layer counts use the individual mapped gathers. The reference is PyTorch
BF16 indexing followed by the negative-ID mask and FP32 conversion.
Run `pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_flash_bf16_engram.py`
on Ascend 950 for bitwise comparison and buffer-boundary checks.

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

The test exercises the model prefetch fallback with CPU-resident INT8 codes
and FP32 group scales. It compares exact values on the output device against
a CPU reference with the shard mask. It covers the HY4
16-head, 96-wide layout, high- and low-reuse batches, and strided hashes that
include invalid IDs and shard offsets above the int32 range.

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

