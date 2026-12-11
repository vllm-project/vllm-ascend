# GLM-5.3-Flash chunk64 KDA prefill on Ascend A5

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
A log and bias, CPU sequence bounds, and an FP32 recurrent state pool indexed
by request. Each head has dimension 128. The state stores value by key.

The shared policy in `kda_prefill_policy.py` admits batches with 2, 4, 8, 16,
32 or 64 local heads and positive request lengths. It uses the sequence bounds
after any PCP gather and compaction of empty sequences. The GLM KDA layer
selects TileLang and reuses the prefill token offsets and host chunk indices
from batch metadata. Each GLM builder refreshes its persistent offsets,
active rows, state indices and initial-state flags. Cache groups that reuse
batch metadata copy the offsets and row map and stage the state views after
binding their block tables. The compiled PIECEWISE split runs KDA on each
invocation with the current batch metadata. All admitted batches use precompiled
`npu_chunk_kda_fwd_prepare`.
Single requests use the fixed-length interface. Multi-request batches supply
host sequence boundaries and chunk indices, including for ragged requests.
For pure prefill, the GLM layer packs Q, K and V together so CANN can consume
contiguous views. The wrapper also accepts strided inputs and makes them
contiguous for CANN. On a warmup miss, the model uses native CANN chunk64 with
FP32 sigmoid beta and gathers and scatters the selected state pages.

## Kernels

`kda_chunk64_prefill_recurrence` consumes the six CANN operands in chunk order. W, U, KG, QG and
the FP32 log gate G have shape `[1, heads, tokens, 128]`. AQK has shape
`[1, heads, tokens, 64]`. Each job uses the sequence's token offsets to
compute its chunks and reads the log gate from each chunk's last live row.
Full chunks load directly from global memory. For a partial final chunk, the
two AIV subcores stage W, KG, QG and AQK in UB and zero the remaining rows
before moving them into L1. The AIVs also zero the unused rows of U and
write back only live output rows.

Work is assigned by request, head and value tile. Both AIVs own disjoint
halves of the value tile, with FP32 accumulation and state and BF16
intermediate operands. The kernel reads and updates selected pages at the
cache's actual page stride. It can write directly to a compatible
caller-provided output buffer.

When `requests * local_heads` reaches the device's Cube core count, recurrence uses a 128-wide value tile so
each request and head uses one Cube job. This avoids repeating the W, KG, QG
and AQK reads across value tiles. Below that threshold, 2 or 4 heads use
32-wide tiles. On 32-Cube devices, 8 heads use 32-wide tiles and 16 heads
use 64-wide tiles. Both configurations need 32 jobs for one request.
On 28-Cube devices, these tile widths double so a single request fits in
one wave of 16 jobs. The default width for 32 or 64 heads is 128.
If the 128-wide launcher is unavailable, dispatch tries the default tile
when it is narrower.

## Startup and testing

Each GLM KDA layer registers keys through `JitWarmupRegistry` when it binds its
recurrent cache. The prefill operator implements the existing
`AscendTileLangJitKernel` interface with one lazy TileLang JIT. Warmup traces
the runtime dispatch to select the default tile and the 128-wide tile. The
inherited warmup compiles the distinct keys in sequence and stores the handles
in the TileLang call cache. The PrimFunc signature
uses dynamic dimensions for token counts, request counts and cache pages.
Local head count, cube core count, value tiling and FP32 page stride select
the specialization. Serving uses the standard device and graph checks to
retrieve a warmed handle. A cache miss falls through to CANN.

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

The A5 test compares the GLM operator with CANN for a ragged batch with one
continued request. It checks exact equality of the BF16 output and the
entire padded FP32 state cache and verifies that prefill uses a compiled
TileLang launcher.
