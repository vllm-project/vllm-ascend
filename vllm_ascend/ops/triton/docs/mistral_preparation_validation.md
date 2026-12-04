# Mistral Triton preparation validation

## Scope and compatibility

The three retained model-specific wrappers prepare BF16 MLA Q, MLA K RoPE and
FP8 Indexer Q/scoring weights. Quantization, KV storage and TopK remain outside
these kernels. They live in the model-specific `ops/triton/mistral/` package.
All kernel and wrapper function bodies are unchanged from base
3d1ef41cffda335d9287c629776bed557253cab1; module paths and shared-helper imports
were updated for the package move.

Mistral Large 4 is deployed on Ascend 950 (A5). Production retains shape,
dtype, SSMax, parallelism and batch checks. Q requires pure decode; K
additionally requires FULL decode graphs. Indexer Q keeps its existing A5
device check and supports compatible PCP=1/DCP=1 prefill. No new hardware
capability, configuration or explicit warmup registration is added. FlashMLA
draft metadata uses the existing Torch implementation.

## Fresh correctness and graph replay

Validation on 2026-12-04 used Ascend950DT_9572, CANN 9.3.0, Torch 2.10.0,
torch-npu 2.10.0.post7, Triton 3.6.0, Triton-Ascend 3.6.0.post2 and
vLLM 0.34.0. Tests imported the task checkout's kernel modules; installed
serving sources were unchanged.

| Suite | Result | Coverage |
| --- | --- | --- |
| MLA Q/K device cases | 24 passed | Heads 1/8/16/32/64; BF16/FP32 parameters; padded RoPE strides; fallback; immutability; updated-input graph replay at T=1/8 |
| Indexer Q device cases | 17 passed | T=1..8192; both tilings; contiguous/stride-160 weights; single-row aliasing; RoPE widths 32/64; mixed parameter dtypes; fallback and packed-weight graph replay |
| CPU policy/profile/metadata cases | 101 passed | Missing Triton, prefill/mixed/NoPE/empty decode, K graph selection, existing Indexer A5/FP8/SSMax/PCP/DCP gates, inactive requests, graph padding and stable metadata addresses |

The full Mistral adapter CPU suite also passed **81 cases** in the existing
vLLM 62d4bc3c7 runtime, for 182 CPU cases in total after the package move.
The CPU suites used the final production dispatch without a new hardware
capability. An initial collection
attempt in the older validation runtime failed because the upstream ROCm
indexer module lacked indexer_k_cache_is_shuffled; the compatible-runtime
retest required no installed-source changes.

The complete 41-case device matrix passed before the package move without
skips. BF16 arithmetic applies both the
99% combined-tolerance criterion and maximum absolute error at most 1.
Original Q/K regressions retain exact equality. Weight copying and input
immutability use exact comparison. SSMax follows the upstream
[Torch reference](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/models/mistral/amd/ssmax.py).
Q rotates before SSMax; Indexer Q scales before adjacent-pair rotation.

The two shards used an inner timeout of 60s per case and a separate 600s
compile-only limit. Per-case wall time was 18.76–25.08s,
including interpreter startup. Maximum Torch-reserved memory was
1118 MiB. These correctness runs used spare HBM on shared
cards with a 2% allocator cap; their timings are not performance measurements.

After the package move, all three changed-input graph replay cases passed
again: Q/K at T=1 and T=8, and Indexer Q with packed weights. Their maximum
Torch-reserved memory was 24 MiB. The final dispatch and complete adapter CPU
suites also passed again (101 + 81 cases).

Device validation targets the model's Ascend 950 (A5) deployment.

## Operator performance

The following is the 2026-12-03 paired measurement of the same kernel and
wrapper function bodies. It is not a new benchmark on the shared cards. Nine AB/BA groups
used 20 calls per group; synchronized wall medians include Python,
allocation and dispatch. Positive percentages mean higher latency.

| Case | Native baseline, us | Fused wrapper, us | Latency change |
| --- | ---: | ---: | ---: |
| q-1 | 164.268 | 118.057 | -28.13% |
| q-8 | 168.426 | 117.013 | -30.53% |
| k-1 | 34.051 | 64.192 | +88.52% |
| k-8 | 38.010 | 58.237 | +53.21% |
| indexer-8 | 147.901 | 82.265 | -44.38% |
| indexer-512 | 143.517 | 79.077 | -44.90% |

K graph replay amortized dispatch with 32 calls per graph, 10 replays per
measurement and nine AB/BA groups. Outputs matched exactly.

| Tokens | Native graph, us/call | Fused graph, us/call | Latency change |
| --- | ---: | ---: | ---: |
| 1 | 1.289 | 1.107 | -14.17% |
| 8 | 2.362 | 1.142 | -51.67% |

This motivates restricting production K fusion to FULL decode graphs.
Isolated graph results do not establish full-model speedup.

## JIT specialization

| Operator | Runtime variation | Specialization dimensions |
| --- | --- | --- |
| MLA Q | T=1..8 changes grid only | Heads, RoPE row strides, pointer dtype/alignment, compiler options |
| K RoPE | T=1..8 changes grid only | RoPE row strides, pointer dtype/alignment, compiler options |
| Indexer Q | Tokens use do_not_specialize | Model dimensions, layout strides, head tiling, packing, pointer dtype/alignment, compiler options |

A single-token stride-160 weight view is logically contiguous, unlike
multi-token packing. Crossing the vector-core count changes head tiling.
These bounded production variants must be covered when assessing startup
coverage. Weight stride is still constexpr when packing is disabled, so
alternate contiguous strides can create an additional variant outside the
production projection's stride-160 layout.

The fresh synthetic audit covered startup T=1/4 and the large-tiling branch,
then replay T=2/3/7/8/64/128/512. It recorded
**5 startup specialization cache misses and
0 additional replay misses**. The hook can
include disk-cache loads; these are not backend compiler invocation counts.
This operator audit is not a GPQA/model-service trace.

## Model and existing service evidence

GPQA accuracy is aligned with baseline as confirmed by the project
maintainer. This follow-up did not rerun GPQA or manufacture a paired score.
The parent [model PR](https://github.com/vllm-project/vllm-ascend/pull/21014)
reports GPQA Diamond over eight runs for native FP8 and MXFP8; those
model-level results and this operator matrix have different scopes.

Historical [PR #12](https://github.com/tgrhn/vllm-ascend/pull/12) reports
steady-state TPOT reductions of 5.1%/5.2% and throughput improvement of 4.7%.
It compared 5042cbd1c with f26fcfca8 on two eight-NPU Ascend 950DT nodes,
official FP8 weights, TP8/DP2/EP, DSpARK 3 and FULL_DECODE_ONLY. Each DP
served eight concurrent 16384-input/384-output requests with temperature 0,
fixed seed and EOS ignored. The metric used output tokens 64–320 over six
repetitions. The stack was vLLM 28a4495de (0.32.1rc1), CANN 9.2.1,
torch-npu 2.10.0.post7 and Triton-Ascend 3.6.0.post2.

That joint optimization bundle included metadata work removed here, and Q/K
were enabled on both sides. Those percentages cannot be attributed to the
three operators individually or claimed for this follow-up. Current
full-model latency/throughput was not remeasured.

Existing 2026-12-03 service logs were inspected. The MXFP8 DP2/TP8 run
completed graph capture in about 55–59s and reached API startup; its API log
contains 107 HTTP-200 completion response entries. A separate MXFP4
TP8/EP, DSpARK-3, FULL_DECODE_ONLY run (Ascend e198aed68, vLLM 62d4bc3c7)
completed graph capture in 83s and engine initialization in 99.60s, and
contains 20 HTTP-200 entries. Its saved settings enabled Q, K and Indexer
fusion with FP8 KV/indexer cache, max-model-len 100000 and max-num-seqs 16.
HTTP status entries alone do not establish complete answers or accuracy.

Neither log records per-kernel shapes, specialization keys or startup/serving
compile counters. Backend deprecation warnings also appear after readiness
without a kernel identity. They cannot establish zero runtime compilation
or be converted into compilation counts. **Real-service per-kernel compilation
counts remain unmeasured.** No service was restarted for this follow-up.

## Reproduction entry points

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q \
  tests/ut/attention/test_mistral_fusion_defaults.py \
  tests/ut/device/test_hardware_profile.py \
  tests/ut/attention/test_flashmla_dcp.py \
  tests/ut/attention/test_mla_draft_window.py

python3 -m pytest --collect-only -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mistral_mla_decode_fusions.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mistral_indexer_q.py

# Partition collected nodes into two shards; run each in an independent process.
timeout -k 5 60s python3 -m pytest -q "<collected-node-id>"
```

## Frozen kernel identity

LF-normalized SHA-256 for the package paths, checked against imported modules.
All function bodies were compared with the review base using Python ASTs.

| Module | SHA-256 |
| --- | --- |
| mistral.mla_q | ea3546b3b58bf63b560129f642ecf94038179b18399651740ebabca196021335 |
| mistral.mla_k_rope | 8e8e5faca28c480f75a2c6fc55a978fb37d67316a3b2d7cd8c263ac0113ea40a |
| mistral.indexer_q | 9a5c2ba47d4316338e8905cbe4afc51cc5698fd1f439e56119ec1a5d57f065e1 |
