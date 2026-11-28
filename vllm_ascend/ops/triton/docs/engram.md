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
