# Quantized Sparse Flash Attention (QSFA) for GLM-5.3-Flash

## Description

- **Function**: The [packed FP8 attention wrapper](../qsfa/packed_fp8_attention.py) gathers causal KeyPool candidates for GLM-5.3-Flash prefill and decode. The same dequantized NoPE vector supplies K and V.
- **Formula**: `output = softmax(scale * Q @ K.T) @ V` over valid causal indices. The first cumulative query end greater than the row identifies its request.
- **Algorithm flow**: The [kernel](../qsfa/packed_fp8_attention_kernel.py) distributes query and head tiles across `T.Kernel(launch_blocks)`. Cube computes QK and PV. [Vector macros](../qsfa/sparse_attention_macros.py) gather, unpack and reduce tiles using `T.SimtVF` and `T.SimdVF`. `T.dual_copy` transfers L0C products directly to paired UB buffers without external staging.
- **Supported products**: 950PR&950DT Products

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Query rows | BF16 | `[query_rows, 64, 512]` |
| `kv` | Input | Packed KV pages | FP8 E4M3FN | `[pages, 128, 1, 528]` |
| `indices` | Input | KeyPool candidates | INT32 | `[query_rows, 1, 2051]` or `[query_rows, 1, 2176]` |
| `table` | Input | Logical to physical pages | INT32 | `[requests, pages_per_request]` |
| `query_ends` | Input | Cumulative query ends | INT32 | `[requests]` |
| `kv_lengths` | Input | Visible KV lengths | INT32 | `[requests]` |
| `scale` | Attribute | Model attention scale | Float | Scalar |
| `metadata` | Input | Host batch counts, PCP layout and maximum sequence length for dispatch | AscendSFAMetadata | Per batch |
| `output` | Output | Attention result | BF16 | `[query_rows, 64, 512]` |

All launch inputs are required. The caller retains the newly allocated output until the attention consumer finishes. Optional input defaults are N/A.

## Constraints

The query and page counts, request count and page-table width must be positive.
Each query end is a nondecreasing offset into the query rows. KV lengths
are nonnegative. Padding follows the last query end. Logical indices outside
the causal range and unavailable physical pages are masked.

All tensors must reside on the worker NPU. Each packed slot has 512 FP8
values followed by four FP32 scale values. The packed KV cache must be
contiguous with a four-byte aligned start. Candidate indices must have
unit inner stride and a row stride at least as large as the visible width.
The candidate columns comprise up to 2048 entries from complete KeyPool
groups and up to three entries from the final incomplete group.
When MTP reuses a previous selection, it passes the whole 2176-column
buffer with unused entries set to `-1`. The kernel checks at most 2051
entries. For example, a selection with three tail entries still includes
them when the next decode step crosses a four-token pool boundary.

### Execution on Ascend 950

Each block uses a Cube core and two Vector cores. The launcher reads the
device's Cube core count once. If only the Vector core count is available,
each pair supplies one block. When neither count is usable, the layer
keeps native QSFA and skips TileLang warmup.

Prefill assigns a whole query row to each block. Decode can use idle
blocks to process independent groups of heads in the same row. For a
query tensor with `R` rows including graph padding and a device with `C`
blocks, choose the largest group count `G` in {1, 2, 4} that satisfies
`R * G <= C`. If no choice fits, process whole rows in successive waves.
Launch `min(R * G, C)` blocks. Splitting repeats KV reads and unpacking,
so the launcher never adds a wave to split heads. Each group owns its
output slice and its own tile-count word. No reduction across blocks is
needed. In data-parallel decode, each rank still supplies all 64 query
heads. Head groups distribute work across cores on the same device.

The last KeyPool group can have zero to three extra keys. With an even
grid size, consecutive waves can assign the extra work to the same cores.
The Cube and Vector cores use the same permutation within each wave to
distribute these tails. Rows without a partner in the final wave stay in
place. Odd grid sizes already cycle through all four tail lengths.

The Vector cores resolve logical indices through the request page table,
unpack and dequantize KV, and maintain online softmax state across candidate
tiles. The Cube core computes QK and PV with FP32 accumulation.
`T.dual_copy` splits each head tile from L0C across the two Vector
cores. Each core keeps its half in UB and uses `T.SimdVF` for softmax
and output updates. Cross-core flags protect three KV buffers, one
score buffer and two probability buffers. FIX waits for both Vector
cores to finish reading the previous scores before replacing them. Each Vector
core caches up to 2048 page IDs and uses `T.SimtVF` for direct page-table
lookups when the request exceeds that limit.

During page lookup, the Vector cores mark a 128-key tile as packed only
when all 32 groups resolve to four consecutive valid slots each. A single
check selects the gather and FP8 unpack path for all four stripes.
Each Vector core stages 16 records per stripe in a separate region of
UB. After publishing a KV tile, it can issue all four reads for the next
packed tile before running softmax. Only the raw FP8 records are prefetched.
The two BF16 unpack buffers and the three KV tiles in L1 retain their
own reuse fences. Partial tiles, irregular groups and direct page-table
lookups keep the masked path and alternate between two raw regions.

Each warmed head tile has a fixed layout in L0A and UB.
With split heads, all four 128-column query panels stay in L0A across KV
tiles. The probabilities have a separate buffer. With a whole row, the
second query panel shares its buffer with the probabilities. Loading the
fourth key panel already waits for the second QK product to finish, so
PV can reuse that buffer safely.

The Cube core signals FIX after each pair of 128-column PV panels. FIX
can transfer the first pair from L0C while Cube computes the second pair.
The first PV product goes directly into the FP32 numerator. For later
products, a split-head block stages both pairs in UB before notifying the
Vector cores. A whole-row block stages one pair at a time and waits for
both Vector cores to release the space before sending the next pair.
QK uses a separate L0C buffer. The Cube core waits for the last transfer
before reusing PV storage or leaving the row.

For a whole row, the Vector cores update the first 256 columns of PV
tile `i` after softmax for tile `i + 1`. If KV tile `i + 3` is packed,
they unpack its first two stripes, update the other 256 columns of PV,
then unpack the remaining stripes and signal KV readiness. Masked tiles
finish all their stripes before the second PV update. Even when no KV
tile remains, the update must precede softmax for tile `i + 2`, which
reuses the same rescaling factor slot. The penultimate product drains its
pending columns before the last product updates both groups.

Once the last stripe has been unpacked, the Vector cores normalize the
final update in registers and reuse the raw FP8 staging space for the
BF16 result. The 64 padded records per Vector core occupy 34 KiB, enough
for up to 32 heads of 512 BF16 values. When the packed width leaves 1 to 16 columns
in the final tile, the V transfer and the PV product both use a depth of 16.

### JIT warmup

During model construction, `initialize_qsfa` binds each eligible layer to a
`PackedQsfa` wrapper shared by the layers on that device and serving role.
With JIT warmup enabled, the layer registers its scale and `JitWarmupRegistry`
compiles each `(scale, head_tile)` key once. Warmup traces the same `dispatch`
method used at runtime. The scale is embedded in the softmax instructions.
The head tile determines the sizes of the on-chip buffers. Prefill warms
only the 64-head tile. Decode warms the 16-, 32- and 64-head tiles that
the device can run for a single query in one wave.

Query rows, requests, KV pages, page-table width, candidate width and
candidate row stride use `T.dynamic`. Both KeyPool views use the same
compiled kernels. The wrapper passes the block count as a runtime scalar. Changes in
batch shape or the number of active Cube cores reuse the warmed set.
During decode graph capture the padded query shape selects the head tile
and grid. Replay reads cumulative query ends and KV lengths on the device.
Rows past the final end and rows with no valid keys produce zero output.

Both prefill and decode require `kernel_config.enable_jit_warmup=True`.
When `--enforce-eager` disables JIT warmup, QSFA uses native C8.
For eager PCP prefill with JIT warmup, set compilation mode and graph
mode to `NONE` and omit `--enforce-eager`.

The V2 runner can build MTP layers after the target model's registration
window closes.
These layers share the target's per-device launcher and only use tiles
already compiled for their scale. A missing tile or scale falls back to
native QSFA, including during graph capture. Requests never compile a
new specialization.

### Integration

For packed C8 layers, SFA passes `index_topk` and `index_kpool` to
`initialize_qsfa`. Layers without KeyPool keep the native path.
The initializer checks the serving role, parallel layout and supported
dimensions before registration. It requires `SUPPORT_TILELANG`, TP and DCP of 1,
64 BF16 query heads, one FP8 E4M3FN KV head, a 512-wide latent vector,
no RoPE channels and KeyPool settings `index_topk=2048` and `index_kpool=4`.
If the package is missing or the backend raises `ImportError` or `OSError`
while loading, the layer uses native QSFA. Compilation and execution errors
propagate to the caller.

- Dedicated KV producers support eager execution and `PIECEWISE` with
  PCP greater than 1 and DP equal to 1. Only pure PCP-sharded prefill
  steps are eligible. For short chunks, launch overhead can outweigh the
  savings from packed gathers. The wrapper keeps a step on native QSFA when the scheduler's
  upper bound `num_actual_tokens * max_seq_len` is below 2048 token pairs.
  This tuning threshold is independent of the KeyPool history size.
- Decode consumers and colocated workers use PCP equal to 1. Each DP
  rank processes its local decode batch. Eager execution and ACL Graph
  capture use the same warmed kernels, including for speculative decode.

In `PIECEWISE`, compiled graphs split at `vllm::mla_forward` and breakable
graphs end the current segment at its eager break. Both run attention
eagerly between segments, including on replay. Each call uses the current
batch metadata and the same warmed 64-head tile. Dispatch counts actual
tokens, while the kernel keeps the padded row count and reads the current
query ends and KV lengths on device.

Mixed batches, unsupported layouts and `torch.compile` tracing use native
QSFA. Prefill also falls back if the NPU stream is actively capturing.

[AscendSFAImpl](../../../attention/sfa_v1.py) supplies the logical cache view,
the effective block table and batch metadata. `PackedQsfa.run` checks the
batch, tensor views and warmed key before making copies or allocating the
result. On a decline it returns `None` without modifying inputs. The attention
backend then calls native QSFA once with the same cache and block table.
The kernel only writes to its new output and requests no persistent workspace.

The shared JIT object uses `ascend`, `tvm_ffi` and disabled automatic scheduling. On a missing warmed specialization, the caller uses native C8 once in eager execution or capture.

## Origin and Differences

- **Origin**: Native `npu_kv_quant_sparse_flash_attention_vllm`.
- **Differences**: The NoPE kernel reads strided KeyPool indices and keeps unpacking, softmax and PV updates on chip. The attention layer owns PCP communication.

## Test Cases

On Ascend 950, compare the valid BF16 rows bitwise against native C8
for cold and prefix-cached prefill, ragged chunks, decode and MTP.
Verify zero padding, a changed query on graph replay and reuse of the
warmed keys for both index widths.

The [single-card replay tests](../../../../tests/e2e/pull_request/ops/tilelang/test_tilelang_qsfa.py)
reject compilation after warmup and compare valid rows with native C8.
Prefill replays one `PIECEWISE` graph with different query ends, KV lengths
and block tables at the `mla_forward` eager break and checks zero padding.
Decode changes the query and checks both index widths with three tail
entries across a pool boundary.

Run the CPU registration, cache reuse and dispatch tests with

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/tilelang/test_qsfa_dispatch.py \
  tests/ut/attention/test_sfa_v1.py -k "qsfa or tilelang"
```

```bash
pytest -sv tests/e2e/pull_request/ops/tilelang/test_tilelang_qsfa.py
```

## Example

For two decode requests with one query each, a DP rank supplies
`query[2, 64, 512]`, `indices[2, 1, 2051]` and query ends `[1, 2]`.
With 28 available Cube cores, the warmed 16-head tile uses eight blocks
and produces BF16 output of shape `[2, 64, 512]`. If that tile is absent
during capture, the same inputs go to native QSFA.
[The operator test](../../../../tests/ut/ops/tilelang/test_qsfa_dispatch.py)
checks cold dispatch, input preservation and reuse of warmed kernels.
[The attention test](../../../../tests/ut/attention/test_sfa_v1.py)
checks the block-table override, the TileLang result and a single native fallback.

For a PCP prefill step with two actual tokens, changing the maximum sequence
length from 1023 to 1024 reaches the threshold for trying TileLang.
[The batch selection test](../../../../tests/ut/ops/tilelang/test_qsfa_dispatch.py)
covers both sides of that boundary.
