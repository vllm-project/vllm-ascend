# HY4 Flash optimized execution split

This PR adds optimized execution over the shared target implementation in
[PR #25711](https://github.com/vllm-project/vllm-ascend/pull/25711).
[PR #25715](https://github.com/vllm-project/vllm-ascend/pull/25715)
supplies the optional DFly runtime. All three are split from
[PR #24524](https://github.com/vllm-project/vllm-ascend/pull/24524).

## Feature ownership

| Component | Owner |
| --- | --- |
| Target model, FP8/W4A8/W4A4 loading, IndexPool, packed C8 cache, shared attention and metadata, KV grouping and allocation, Engram mappings and stable graph inputs | #25711 |
| Embedded draft loading, proposals, target KV/Top-K sharing, sampling and draft ACLGraph | #25715 |
| CATLASS attention, iHC/MegaMHC, overlap and fused MoE/projection execution, optimized embedding/RoPE preparation, PP/VL execution | This PR |

The optimized attention class inherits the shared target attention. Small
HY4-local extension points select the CATLASS prefill implementation and paged
decode call; their absence leaves the shared CANN path unchanged. The shared
cache and IndexPool implementation is not copied into this split.

The optimized model inherits the target loader and cache-grouping hooks. Its
ModelState inherits the target Engram/UVA, hash, metadata and stable-buffer
preparation, adding only the remaining input and graph optimizations. INT8
Engram mapping still requires both weight and scale mappings; BF16-only fused
gathers retain their dtype guard. Missing mappings follow the shared CPU route.

The optimized model registers after the target prerequisite. It does not add a
request-time model fallback. Existing operator shape/dtype eligibility remains
in effect, including the verified IndexPool batch-selection policy.

## Source and dependencies

Original optimized source: #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`.
Paired vLLM: `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`.

Install the target prerequisite before this split; installing the optimized
split alone does not provide its shared model or operators. Use the established
CANN 9.3 deployment and compatible Ascend CATLASS 2.3 runtime. No setup,
CODEOWNERS, DeepSeek model or common HiSparse C8 file is changed by this split.
No Fastokens integration is included.

The common runner change selects a model-provided graph manager when declared;
all other models retain the default manager. Remaining vocabulary, prepared
linear-input and MoE hooks are opt-in. Cache grouping, allocation and shared-pool
admission belong to #25711 and are not reimplemented here.

## Deployment and qualification

The established eight-card deployment uses P TP1/DP4 on devices 0–3 with
`hy4flash_w4a4c8_prefill_ceilx_engram_rtg16_out`, D TP1/DP4 on devices 4–7 with
`hy4flash_w4a8c8_ceilx_engram_rtg16_out`. Both sides use `launch_online_dp.py`,
external DP load balancing, BF16 compute, FP8 KV, CPU-offloaded BF16 Engram,
max model length 262144, max sequences 128, batched tokens 16384, memory
utilization 0.85, expert parallelism, seed 1024 and prefix caching.

P uses eager execution and private Engram storage. D shares Engram tables and
uses `FULL_DECODE_ONLY`; install #25715 for five-token DFly. Export the actual
per-device Mooncake communication descriptor before each rank starts. Keep
server-specific paths and host EIDs local to deployment scripts.

Model qualification must identify the exact composed revisions. Pure-P uses
96% prefix, output one and C32; real-PD pure-D uses a hot prefix and output
1024. Retain at least 128 official stable samples per formal round, including
ITL. Accuracy uses AIME 2026 and GPQA Diamond with C32, temperature 0.9,
top_p 1, top_k -1, seed 1024, ignore_eos false, max output 131072 and high
reasoning effort. Use AISBench and retain its native results and logs.
Historical measurements from earlier compositions do not qualify this refactor.

## Tests

The target prerequisite owns common cache, IndexPool, RoPE, attention and Engram
coverage. This split retains the tests of CATLASS dispatch, graph selection,
overlap, fused operators, optimized loading and PP/VL adapters. Tests requiring
the prerequisite skip explicitly when it is absent; internal dependency import
errors are not hidden.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash_*.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash/test_native_inputs.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
```

The registered A5 operator test reuses the nightly references for iHC, local
vocabulary/expert masks and native input preparation. Kernel comparisons are
separate from whole-model accuracy, ITL/TTFT, PP and multimodal qualification.
