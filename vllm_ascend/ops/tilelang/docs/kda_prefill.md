# GLM-5.3-Flash KDA prefill on Ascend A5

This backend extends the prefill path of GLM-5.3-Flash with the KDA equations
and state layout used by
[flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu).
[vLLM Ascend PR #22370](https://github.com/vllm-project/vllm-ascend/pull/22370)
covers the related decode work. Compatible Ascend A5 workers select TileLang
by default when JIT warmup is enabled and the Ascend TileLang and FLA
prepare bindings are available. The CANN path handles other workers and
batches without a compiled TileLang specialization.

## Interface and dispatch

The GLM layer calls `models/glm5next/ops/kda.py::chunk_kda` after causal convolution
and any PCP gather. The inputs include BF16 Q, K, V, gate and beta in
`[1, tokens, local_heads, head_dim]` layout (beta omits `head_dim`), head-wise
A log and bias, CPU sequence bounds, and an FP32 or BF16 recurrent state pool indexed
by request. Each head has dimension 128. The state stores value by key.

The shared policy in `kda_prefill_policy.py` admits batches with 2, 4, 8, 16,
32 or 64 local heads and positive request lengths. It uses the sequence bounds
after any PCP gather and compaction of empty sequences. The GLM KDA layer
selects TileLang and reuses the prefill token offsets and host chunk indices
from batch metadata. Each GLM cache group builds its own metadata and refreshes
the builder's persistent offsets, active rows, state indices and initial-state
flags. The compiled PIECEWISE split runs KDA on each invocation with the
current batch metadata.

The GLM metadata builder selects the prefill path once per cache group using
the compact host offsets. For pure prefill without PCP or a separate input
projection TP group, `kda_strided_qkv_conv1d` reads the QKV prefix of each
projection row directly. Its dynamic row stride supports packed beta columns
even when the next row starts between 32-byte boundaries.
It applies a four-tap convolution and SiLU, updates the three history rows
and writes contiguous Q, K and V planes. The first tile owns the history
update. Other tiles read the preceding three rows from the projection.
Mixed batches, unsupported strides and cold specializations use the existing
AscendC convolution. All communication stays in the GLM layer.

GLM packs the strided beta columns once alongside grouped QKV. Both chunk
sizes consume the same layout. A mixed batch shares the packed beta storage
between decode and prefill.

For small BF16 prefills with contiguous Q, K, V and beta outside graph
capture, GLM keeps prepare and recurrence on the CANN queue. This avoids
waiting for queued work to be submitted before a direct TileLang launch.
GLM counts 64-token chunks in the compact host schedule, including each
sequence's partial last chunk. The queued path requires at most 64 chunks
and `chunks * local_heads <= 1024`. CANN applies sigmoid to raw beta in
the operator. GLM gathers and scatters the selected state pages.

The direct chunk64 path uses `npu_chunk_kda_fwd_prepare`. Single requests
use the fixed-length interface. Multi-request batches supply host sequence
boundaries and chunk indices. On a recurrence warmup miss, GLM uses native
CANN chunk64 with FP32 sigmoid beta and gathers and scatters the selected pages.

After the strided convolution, GLM can use the fused FLA chunk32 path when
the caller can reuse its output. This path requires 16 local heads, at least
16,384 tokens and 2 to 16 nonempty sequences. The longest sequence may
account for up to 75% of the tokens. These bounds limit the cost of staging
VK pages relative to the parallel work available across sequences. The
operator consumes raw beta, gate and grouped QKV, uses the builder's compact
chunk32 indices and returns the final VK states for scatter. GLM reuses
the GDN schedule when available. For RecoverSSM, GLM caches host indices
by compact offsets and chunk size and builds the extra schedule only
for eligible batches. Chunk32 can
produce different rounding from chunk64. Missing chunk32 indices and active
graph capture keep the chunk64 path.

## Kernels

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
16 heads and 128 for 32 or 64 heads. On 28-Cube devices the 16-head tile
widens to 128 so a single request fits in one wave. If the batch needs
multiple waves, the kernel normally uses 128 columns to avoid repeating W,
KG, QG and AQK reads. It keeps the narrower tile when one request owns at
least 80% of the blocks in the host chunk64 schedule. Counting blocks
accounts for short requests that still occupy a whole block. If the
128-wide launcher is unavailable, dispatch tries the default tile.

## Startup and testing

Each GLM KDA layer registers keys through `JitWarmupRegistry` when it binds its
recurrent cache. Convolution and recurrence each use one lazy TileLang JIT
through `AscendTileLangJitKernel`. The convolution key contains the local
projection width and vector core count. For recurrence, warmup traces
the runtime dispatch to select the default tile and the 128-wide tile. The
inherited warmup compiles the distinct keys in sequence and stores the handles
in the TileLang call cache. The PrimFunc signature
uses dynamic dimensions for token counts, request counts and cache pages.
Local head count, Cube core count, value tiling, page stride and state dtype
select the specialization. Each layer registers only its bound page dtype.
Serving uses the standard device and graph checks to retrieve a warmed
handle. A cache miss falls through to CANN.

Run the CPU policy, dispatch, and registry tests and the A5 operator
integration test in the corresponding environment. The dispatch tests cover
single and ragged multi-request batches, host chunk indices, input layouts,
and the operand handoff from CANN prepare.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/test_tilelang_kda_prefill.py \
  tests/ut/model_executor/warmup/test_kernel_warmup.py \
  tests/ut/ops/test_gdn_attn_builder.py \
  tests/ut/models/test_glm5next_kda_dispatch.py \
  tests/ut/models/test_glm5next_kda_contracts.py \
  tests/ut/models/test_glm5next_recoverssm_metadata.py
pytest -q tests/e2e/pull_request/one_card/test_tilelang_integration.py -k kda_prefill
```

The A5 test captures the compiled PIECEWISE segments around GLM KDA and
replays them with different compact lengths and metadata contents. It
checks stable buffer addresses, exact equality with CANN for the BF16
output and the entire padded FP32 cache, and reuse of the warmed TileLang
launcher.
