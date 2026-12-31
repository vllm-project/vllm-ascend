# GLM-5.3-Flash KDA prefill on Ascend A5

## Description

- **Function**: Apply four-tap causal convolution and SiLU to GLM-5.3-Flash QKV, then run KDA chunk64 recurrence on paged state after CANN Prepare. TP and PCP share GDN metadata.
- **Formula**: For each channel, `y[t] = SiLU(sum_i(weight[i] * x[t-3+i]))`. At token level, scale state columns by the gate decay to obtain R, compute `u = sigmoid(beta) * (v - R @ k)`, update `S = R + u @ k.T` and emit `S @ q` with normalized keys and scaled, normalized queries.
- **Algorithm flow**: [Convolution](../kda/causal_conv1d.py) distributes channel and token tiles over Vector cores with `T.Kernel` and `T.SimdVF`. CANN Prepare materializes six operands in global memory. [Recurrence](../kda/prefill.py) uses `T.MixedKernel` per request, head and value tile. Cube projects and updates the state. Two Vector subcores process disjoint halves in UB with `T.SimdVF`. `T.dual_copy` transfers L0C projections to UB directly. `T.SimtVF` is N/A.
- **Supported products**: 950PR&950DT Products

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x`, `weight` | Input | QKV projection prefix and contiguous four-tap weights | BF16 | [T, 3HD], [4, 3HD] |
| `state` | Input/Output | Caller-owned convolution history. The next prefill reads the three retained rows before overwriting them | BF16 | [P, L, 3HD], L ≥ 3 |
| `flags`, `offsets`, `slots` | Input | Initial-history flags, token boundaries and physical pages for convolution | Boolean, INT32, INT32 | [B], [B+1], [B] |
| Grouped QKV | Output | New allocation used through recurrence or native fallback | BF16 | [3, T, HD] |
| `q`, `k`, `v`, `raw_gate`, `beta` | Input | Grouped projections, gate and raw update logits | BF16 | [1, T, H, D], beta [1, T, H] |
| `a_log`, `dt_bias`, `lower_bound` | Input | Gate parameters. An absent lower bound selects native recurrence | FP32, FP32, Float | H values, HD values, scalar |
| `cache` | Input/Output | Caller-owned recurrent state retained until page reuse. Registration uses the bound cache dtype | FP32 or BF16 | [P, H, D, D] |
| `state_indices`, `has_initial_state`, `cu_tokens` | Input | Physical pages, read flags and compact device offsets | INT32, Boolean, INT32 | [B], [B], [B+1] |
| `cu_seqlens_host`, `chunk_indices_host` | Input | GDN host offsets and chunk64 indices. A single request needs neither operand in CANN Prepare | Integer metadata | B+1 offsets, chunk schedule |
| `output_buffer` | Output | Optional caller-owned contiguous buffer, valid until reuse. Missing or incompatible storage yields a new tensor | BF16 | [1, T, H, D] |

## Constraints

The GLM layer owns projection, PCP communication and the split between ordinary
decode, speculative verification and prefill. It binds
[`KdaPrefillKernels`](../kda/prefill_policy.py) when the worker installs the materialized
cache. Binding and fallback are independent for the two prefill stages.
For example, a missing CANN Prepare entry point still permits TileLang
convolution. A recurrence miss consumes the completed convolution output
without repeating a history update. The input projection TP path uses CANN
convolution and can still use the direct recurrence.

The GLM adapter [`paged_chunk_kda`](../../../models/glm5next/ops/kda.py) consumes raw beta logits, normalizes Q and K inside
the kernel, and updates paged value-by-key state. The dense `run_chunk_kda`
entry point also supports callers that supply preprocessed beta and normalize
Q and K separately. The two contracts keep the Kimi path unchanged.

Convolution specializes on the width of one QKV group. The direct recurrence
requires 128 channels per head and uses the actual local head count for
tiling. The GLM-5.3-Flash adapter enables direct recurrence for
2, 4, 8, 16, 32 or 64 local heads. Other head counts can still use the
four-tap convolution if their group width is a multiple of 256.
The [offset checks](../kda/prefill_policy.py) use positive request lengths
after PCP gather and compaction. Both GLM builders use
[`KdaPrefillBuffers`](../../../models/glm5next/gdn_metadata.py) to stage the
chunk64 schedule. For batches with empty rows, GLM derives the active rows
from the GDN mask on the CPU and transfers them with the compact offsets
in one copy. Other GDN builders keep their existing device mask and chunk32 behavior.
HiSparse followers share the schedule and initial-state
flags but refresh the state page indices from their own block tables. Each layer
checks its actual prefill row count against the last offset. Standalone calls
validate the supplied bounds and pass `GDNChunkedPrefillMetadata.chunk_indices_chunk64_host`
alongside the offsets. Each GLM cache group stages compacted metadata and
retains fixed addresses for TileLang. Workers configured for native prefill
reuse the GDN offsets, state indices and initial-state flags for batches
with no empty rows. The Breakable ACLGraph eager segment runs KDA on each replay with
the current batch metadata. The regular TP path writes to the captured core
output buffer when PIECEWISE capture is enabled.

For pure prefill, including PCP, GLM passes the restored projection rows and
the cache group's compact prefill offsets, page indices and initial-state
flags to the TileLang convolution. `kda_strided_qkv_conv1d` reads the QKV prefix of each
projection row directly. Its dynamic row stride supports packed beta columns
even when the next row starts between 32-byte boundaries.
It applies a four-tap convolution and SiLU, updates the three history rows
and writes contiguous Q, K and V planes. The first tile owns the history
update. Other tiles read the preceding three rows from the projection.
Mixed batches, unsupported strides and cold specializations use the existing
AscendC convolution. Both convolutions can provide grouped Q, K and V to the
recurrence. MTP is optional for prefill. The four-tap TileLang convolution
uses the first three history rows in either cache layout, including when extra
rows are reserved for speculative decode. All PCP communication stays in the
GLM layer.

GLM packs the strided beta columns once alongside grouped QKV. A mixed batch
shares the packed beta storage between decode and prefill.

For small BF16 prefills with contiguous Q, K, V and beta outside graph
capture, GLM keeps prepare and recurrence on the CANN queue. This avoids
waiting for queued work to be submitted before a direct TileLang launch.
GLM counts 64-token chunks in the compact host schedule, including each
sequence's partial last chunk. The queued path requires at most 64 chunks
and `chunks * local_heads <= 1024`. CANN applies sigmoid to raw beta in
the operator. GLM gathers and scatters the selected state pages.

Regular TP and PCP use the same chunk64 schedule.
The direct chunk64 path uses `npu_chunk_kda_fwd_prepare`. For a single request
it passes `None` for both sequence boundaries and chunk indices to CANN.
Multi-request batches pass the compact host boundaries and GDN chunk indices.
On a recurrence warmup miss, GLM uses native
CANN chunk64 with FP32 sigmoid beta and gathers and scatters the selected pages.

For B active requests and T tokens on the worker device, H is the local head count, D is 128 and P is the number of pages. Convolution requires unit inner stride, a projection row stride of at least 3HD and a channel width HD divisible by 256. History pages have contiguous rows and a page stride divisible by 16 BF16 elements. Recurrent pages have contiguous heads. Their stride must cover at least HD² elements and be a multiple of 32 bytes. Device metadata vectors must be contiguous. Offsets start at zero and end at T. Each live request owns a unique page. In the TileLang kernels, page zero is
reserved for dummy requests during graph capture. A null or out-of-range page
produces zero output for its token span and leaves the cache untouched.
Callers must still pass valid live page IDs for the CANN operators.

### Tiling and memory

`kda_chunk64_prefill_recurrence` consumes the six CANN operands in chunk order. W, U, KG, QG and
the FP32 log gate G have shape `[1, heads, tokens, 128]`. AQK has shape
`[1, heads, tokens, 64]`. Each job uses the sequence's token offsets to
compute its chunks and reads the log gate from each chunk's last live row.
For a full chunk, Fixpipe converts the FP32 output in L0C to BF16 and
writes it directly to the destination head and value slice in global memory.
For a partial final chunk, the two AIV subcores stage W, KG, QG and AQK in
UB and zero the remaining rows before moving them into L1. The AIVs also
zero the unused rows of U and reuse the projection and correction buffers
to convert the output, then write only the live rows.

Work is assigned by request, head and value tile. Both AIVs own disjoint
halves of the value tile, with FP32 accumulation and state and BF16
intermediate operands. The kernel reads and updates selected pages at the
cache's actual page stride. With BF16 pages it widens the initial state once,
keeps the running state in FP32 across chunks and rounds to nearest even
when writing the final state to the page. It can write directly to a compatible
caller-provided output buffer.

Each update also converts the new FP32 state to the BF16 input for the
next projection. This saves a separate read of the state from UB on each
chunk. The tail reuses this buffer only after the projection input reaches L1.

The default value tile is 32 columns for 2 or 4 local heads, 64 for 8 or
16 heads and 128 for 32 or 64 heads. The number of jobs is the request
count multiplied by the local head count and value tiles per head. On
28-Cube devices the 16-head tile widens to 128 so a single request fits
in one wave. If the batch needs
multiple waves, the kernel normally uses 128 columns to avoid repeating W,
KG, QG and AQK reads. It keeps the narrower tile when one request owns at
least 80% of the blocks in the host chunk64 schedule. The dispatcher reuses
the longest request length from the validated offsets. Counting blocks
accounts for short requests that still occupy a whole block. If the
128-wide launcher is unavailable, dispatch tries the default tile.

One 64-token tile and at most 128 value columns bound the recurrence buffers in UB. Convolution stages 256 channels per tile. Temporary Prepare results last through the recurrence. The metadata builder retains its staging buffers across replays. Direct `torch.compile` tracing of the kernels is N/A. PIECEWISE executes the KDA core at the eager break.

### Warmup and fallback

GLM binds the state views through `bind_kv_cache`. An active
`JitWarmupRegistry` collects the bound layouts. A rebind outside the window
can still use a warmed layout. Both GLM metadata builders use the GDN
chunk64 schedule, and both CANN paths use `run_chunk_kda`. Convolution and recurrence each use one lazy TileLang JIT
through `AscendTileLangJitKernel`. The convolution key contains the local
projection width and vector core count. For recurrence, warmup traces
the runtime dispatch to select the default tile and the 128-wide tile. The
inherited warmup compiles the distinct keys in sequence and stores the handles
in the TileLang call cache. The PrimFunc signature
uses dynamic dimensions for token counts, request counts and cache pages.
Local head count, Cube core count, value tiling, page stride and state dtype
select the specialization. The device wrapper reads the Cube core count
on initialization. Each layer registers only its bound page dtype.
Serving uses the standard device and graph checks to retrieve a warmed
handle. A cache miss falls through to CANN.

Both JIT factories use `ascend`, `tvm_ffi` and automatic scheduling. Warmup and execution reuse the same JIT object. Disabled warmup leaves both native paths active. A missing convolution or recurrence key declines that stage before its writes, both inside and outside capture. A completed convolution is never repeated on a recurrence miss.

## Origin and Differences

- **Origin**: Ascend [chunk KDA](../../kda.py) using [flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu) and the existing CANN convolution.
- **Differences**: The convolution reads strided projections directly and owns history updates. The recurrence uses prepared operands and updates selected pages in place. GDN owns the schedule and GLM owns PCP communication.

## Test Cases

Run the CPU policy, dispatch, and registry tests and the A5 operator
integration test in the corresponding environment. The dispatch tests cover
single and ragged multi-request batches, host chunk indices, input layouts,
and the operand handoff from CANN prepare.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/tilelang/test_tilelang_kda_prefill.py \
  tests/ut/model_executor/warmup/test_kernel_warmup.py \
  tests/ut/ops/test_gdn_attn_builder.py \
  tests/ut/models/test_glm5next_kda_dispatch.py \
  tests/ut/models/test_glm5next_kda_contracts.py \
  tests/ut/models/test_glm5next_pcp_metadata.py \
  tests/ut/models/test_glm5next_recoverssm_metadata.py
pytest -sv tests/e2e/pull_request/ops/tilelang/test_tilelang_kda_prefill.py
```

The [dispatch tests](../../../../tests/ut/models/test_glm5next_kda_dispatch.py) check the selected convolution and single native fallback. [Wrapper tests](../../../../tests/ut/ops/tilelang/test_tilelang_kda_prefill.py) check key reuse and rejection before launch. Compare BF16 outputs and all FP32 or BF16 state elements, including untouched padding, exactly against CANN across changed PIECEWISE metadata. With contiguous Q/K/V, the same test compares CANN's in-kernel sigmoid on raw BF16 beta against the FP32 sigmoid computed before dispatch.

## Example

For a 65-token prefill followed by two tokens on the same cache page, the
second convolution consumes the last three rows from the first call.
The [single-card tests](../../../../tests/e2e/pull_request/ops/tilelang/test_tilelang_kda_prefill.py)
check the convolution history and compare recurrent state with CANN across
two consecutive graph replays that reorder the active requests.

With the same input and a cold convolution key, the wrapper returns `None` before touching history. The GLM layer performs one native convolution and reuses its grouped QKV for the selected recurrence.
