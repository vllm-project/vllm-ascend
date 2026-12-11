# HY4 Flash native execution split

This is the third part of the HY4 adaptation, split from
[the complete PR #24524](https://github.com/vllm-project/vllm-ascend/pull/24524).
It targets upstream main and depends on the
[minimal model/Engram adapter #25711](https://github.com/vllm-project/vllm-ascend/pull/25711)
and [DFly runtime #25715](https://github.com/vllm-project/vllm-ascend/pull/25715).

## Feature ownership

| Component | Owner | Role |
| --- | --- | --- |
| Upstream backbone, FP8/ModelSlim loading, reference text path, BF16/FP8/INT8 Engram and read-only mappings | #25711 | Small functional target and reusable conditional memory |
| Embedded draft loading, proposals, shared target KV/Top-K, sampling and draft ACLGraph | #25715 | DFly runtime |
| Native MLA/IndexPool, packed C8 storage, Mooncake layout, target graph state, PP/VL adapters and fused model operators | This split | Remaining full execution path |

The remaining work is more than a kernel substitution. It includes physical KV
page layout and transfer semantics, derived sparse index pages, static graph
buffers and request metadata, and model composition. Copying only operators into
the minimal tensor path would not supply those interfaces.

The native backend registers after the minimal target when its Engram dependency
is present, so all three components select native HY4 execution by default.
There is no request-time fallback to the minimal model. The small reference
implementation remains independently reviewable and testable. Existing native
operator shape/dtype eligibility checks and unsupported-input behavior are
preserved from #24524; this split does not widen the C8 batch-selection policy.

The native graph input hook also accepts the prerequisite's INT8 Engram mapping
when both weight and group-scale tables are mapped. It reuses the prerequisite's
per-layer mapped gather/dequantization, and excludes INT8 from the BF16-only
four-layer gather. Missing mappings keep the existing CPU preparation route.
The original BF16 route is unchanged. Full-model INT8 qualification is separate
from the BF16 RTG16 deployment below.

## Source and layout

Source: #24524 at `a006d90aaf4895c44d41609d31c1710e2959164a`.
Base: Ascend main `42516ec3fff6aae334466d7df77f2ddc72bfd133`.
Paired vLLM: `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`.

`native_model.py` and `native_attention.py` retain the optimized target entry
points without overwriting the minimal adapter's `model.py`/`attention.py`.
Engram and draft implementations are reused from the two prerequisites. Kernels
remain in `ops/triton/hy_v4_flash` and `ops/catlass/hy_v4_flash`.
No setup script, dependency declarations, CODEOWNERS, DeepSeek model or common
HiSparse C8 implementation is changed. Fastokens is disabled for qualification.
Public changes are the existing guarded cache/graph
extension hooks, packed-cache budgeting/grouping, model-opted vocabulary/MoE
hooks, prepared linear inputs and quantization fusion support.

## Deployment and qualification

Use the current model-specific deployment environment, including CANN 9.3 and a
compatible Ascend CATLASS 2.3 runtime. This draft requires both preceding PRs;
installing this split alone does not provide a complete target model.

For the joint validation, use eight 950DT devices: P TP1/DP4 on 0–3 with
`hy4flash_w4a4c8_prefill_ceilx_engram_rtg16_out`, D TP1/DP4 on 4–7 with
`hy4flash_w4a8c8_ceilx_engram_rtg16_out`. Both sides use `launch_online_dp.py`,
external DP load balancing, BF16 compute, FP8 KV, CPU-offloaded BF16 Engram,
max model length 262144, max sequences 128, batched tokens 16384, memory
utilization 0.85, expert parallelism, seed 1024 and prefix caching.

P is eager with private Engram storage. D shares Engram tables, uses
`FULL_DECODE_ONLY` and the existing five-token DFly configuration. Fastokens is
disabled (`VLLM_USE_FASTOKENS=0`). Read-only Decode Engram mapping, native attention and draft graph eligibility
follow the established deployment. Enable no profiler during formal measurement.
The public Mooncake connector needs the actual per-device communication descriptor
exported before each rank starts. Keep deployment paths and host EIDs local to
the selected server.

Qualification is pending for the newly composed branch. The planned formal
workload is C32: three pure-P 96% prefix rounds with output one, one real-PD
hot-prefix pure-D round with 1024 output tokens, and at least 128 official stable
samples in each round. Precision uses all 30 AIME 2026 problems and all 198 GPQA
Diamond problems, C32, temperature 0.9, top_p 1, top_k -1, seed 1024,
ignore_eos false, max output 131072 and high reasoning effort. Every generation
uses AISBench. Native logs/results are retained and downloaded byte-for-byte.
No measurement or model score from #24524 is assigned to this new composition.

## Tests

CPU suites cover packed cache layout, sparse selection eligibility, causal masks,
sinks, graph state, mixed-quantization routing and the public extension defaults.
Suites needing the target dependency skip explicitly until #25711 is available;
missing imports inside an installed dependency remain errors. Triton interpreter
cases require an installed interpreter and `TRITON_INTERPRET=1`.

The native C8 NPU gather test uses six-query and 2048-candidate shapes, physical
page permutations, FP8 block scales, BF16 rotary fields and all-padding rows:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_c8_cache.py
```

All four operator cases passed on the composed snapshot. Whole-model accuracy,
same-workload ITL/TTFT comparisons, PP and multimodal qualification must be
reported independently.
