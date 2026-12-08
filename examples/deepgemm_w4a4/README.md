# Experimental fused W4A4 MegaMoE backend

This opt-in Ascend 950 backend follows the fused execution framework in
[PR #24450](https://github.com/vllm-project/vllm-ascend/pull/24450), extended
to packed MXFP4 routed inputs. After input quantization, one
`deep_gemm.fp8_fp4_mega_moe` invocation executes dispatch, both expert GEMMs,
SwiGLU and intermediate quantization, shared experts, and combine.
It replaces the earlier staged implementation in this PR. CANN is the default.

**Validation status:** Native/device compilation and the listed operator
cases passed on Ascend 950DT with CANN P257. EP8 operator latency regressed
by 32–36%; EP16 had 3.6–4.9% lower latency in the longer timing run, subject
to the capacity limits below. The current upstream Torch 2.13 model run
also shows an EP8 1P1D serving regression. Keep this backend experimental;
model accuracy, remaining numerical cases and FP8 regressions still need
qualification.

## Quantization and fusion

The routed sequence matches the intended CANN P257 W4A4 MegaMoE semantics:

```text
BF16 input -> MXFP4 quantization -> packed FP4 symmetric input buffer
    -> fused dispatch and exact FP4 expansion -> A4W4 Linear1
    -> BF16 -> SwiGLU -> BF16 -> MXFP8 quantization
    -> A8W4 Linear2 -> BF16 output weighting and combine
```

The first routed GEMM consumes values quantized to four bits. Inside the
dispatch pipeline, every E2M1 value is expanded exactly to E4M3, retaining
its original E8M0 scale. This reuses DeepGEMM's existing FP8 Cube pipeline;
it is **not native FP4 Cube MMA**, and it does not requantize the original
BF16 activation to FP8. FP4 weights retain the dependency's existing
expansion and scale compensation. The second routed GEMM uses FP8
activations with FP4 weights, as in CANN's W4A4 path.

The dependency mode `mma_type="fp4xfp4"` selects FP4 input to Linear1;
Linear2 remains FP8 after SwiGLU. The Python wrapper passes this mode
through the native workspace layout and JIT specialization. The patch
also retains the W8A8 and CANN-compatible epilogue changes from #24450.

Mode 3 shared experts use independent MXFP8 input and scale buffers and
MXFP8 weights. They execute inside the same fused kernel. Routed
probabilities include the framework's fold scale; shared output is added
without that routed scale. Mode 2 retains the framework's separate shared
expert execution. Checkpoint files are unchanged.

There is no Python 256-token communication loop, grouped-GEMM call, or
`npu_moe_distribute_dispatch_v2`/`combine_v2` call in the new adapter.
The dispatcher reuses symmetric storage across sequential layers with
matching expert count, capacity, hidden dimensions, top-k and shared experts.
Zero-token ranks still enter the collective kernel because other ranks
can route expert work to them.

## Installation

Use an ARM64 environment matching the PR's vLLM Ascend, vLLM, torch and
torch_npu requirements, and rebuild DeepGEMM against that installed torch.
The isolated operator results below used Python 3.12, CANN 9.3.0.P257,
torch 2.10.0 and torch_npu 2.10.0.post7. They do not qualify this PR's
current torch 2.13.0 / torch_npu 2.13.0.post1 model runtime. Install elfutils
development headers (`elfutils/libdwfl.h` and `libelf.h`).

```bash
export VLLM_ASCEND_SOURCE=/path/to/this/vllm-ascend
git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git /opt/DeepGEMM-Ascend
cd /opt/DeepGEMM-Ascend
git checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git submodule update --init --recursive
git apply --check "$VLLM_ASCEND_SOURCE/examples/deepgemm_w4a4/deepgemm-p257-build.patch"
git apply "$VLLM_ASCEND_SOURCE/examples/deepgemm_w4a4/deepgemm-p257-build.patch"
python -m pip install tree-sitter==0.25.2 tree-sitter-cpp==0.23.4
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.3.0.P257
export CC="$ASCEND_HOME_PATH/tools/hcc/bin/aarch64-target-linux-gnu-gcc"
export CXX="$ASCEND_HOME_PATH/tools/hcc/bin/aarch64-target-linux-gnu-g++"
export MAX_JOBS=2 DG_USE_LOCAL_VERSION=0
python setup.py build_ext --inplace --force
export PYTHONPATH="/opt/DeepGEMM-Ascend:$VLLM_ASCEND_SOURCE:${PYTHONPATH:-}"
python -c 'import deep_gemm; print(deep_gemm.__file__)'
```

Despite its retained filename, `deepgemm-p257-build.patch` is now the complete
fused-W4A4 dependency patch, including build compatibility and #24450's
shared numerical semantics. Apply it to a clean pinned checkout, not on top
of the old build-only patch or the W8A8 patch. Both the Python package and
native extension must be rebuilt together. Device kernels remain JIT compiled.
Contribute the extension to DeepGEMM-Ascend and remove this patch once an
upstream dependency revision includes it.

## Enable and scope

Merge into the existing prefill `--additional-config`:

```json
{
  "enable_fused_mc2": 3,
  "megamoe_backend": "deepgemm_w4a4",
  "multistream_overlap_shared_expert": false,
  "enable_shared_expert_dp": true
}
```

The startup guards require an Ascend 950 eager prefill-only `kv_producer`,
TP1/DP1/PP1/DCP1, 1<PCP<=64, EP, no EPLB and no LoRA. Use the existing CANN
configuration on decode nodes. Dynamic EPLB, redundant experts, unsupported
activation/weight formats and runtime weight reload are rejected. To
disable, set `megamoe_backend` to `cann` and restart the service.

Routed weight storage is replaced with its transformed layout. Shared
weights are cached on first use and increase memory use; see the measured
model memory below. Do not hot-switch backends after loading weights.
Graph execution, decode-only serving and other hardware are not qualified.

## Measured operator results

Measured on December 8, 2026, using the actual PR adapter, two hosts with
eight Ascend 950DT devices each, CANN 9.3.0.P257, torch 2.10.0 and
torch_npu 2.10.0.post7. Native compilation used CANN's GCC 14.3.0.
Hidden/intermediate dimensions are 6144/2048, with 256 routed experts,
top-8 routing and one FP8 shared expert. Inputs and weights are synthetic.

| EP size | Tokens/rank | CANN ms | Fused ms | Latency change |
| --- | --- | --- | --- | --- |
| 8 | 256 | 0.402 | 0.548 | +36.4% |
| 8 | 2048 | 1.885 | 2.527 | +34.1% |
| 8 | 4096 | 3.596 | 4.750 | +32.1% |
| 16 | 256 | 0.356 | 0.341 | -4.3% |
| 16 | 2048 | 2.506 | 2.385 | -4.9% |
| 16 | 4096 | 4.735 | 4.565 | -3.6% |

Positive changes mean slower. Each timing block has 50 warmup calls and
200 measured calls; the table reports the median of three alternating
CANN/candidate rounds, taking the slowest rank in each round. Timing
includes input quantization, copies, Python dispatch and expert-count
reduction. Weight conversion and JIT compilation are outside timing.
All three input seeds in every listed case had identical BF16 outputs
and matching expert counts on all ranks. This is not model-level accuracy.

**EP16 means one expert group spanning both hosts. It is not 1P1D.**
For one eight-device prefill host and one eight-device decode host, the
prefill group corresponds to EP8. The table above is an operator test;
model serving measurements are reported separately below.

[Raw metrics and provenance](operator-results-20261208.json) include all
paired timings, per-rank numerical checks, source hashes and limitations.
An earlier shorter EP16/256 run ranged from 0.873x to 1.040x speedup;
the small steady-state gains should not be generalized to serving.
Initial runs also exposed a typed synchronization-event compile error
in packed FP4 expansion, fixed by assigning separate MTE2-to-V and
V-to-MTE3 events. All measured runs use that fix.

P257 stalled during process finalization after all checks and process-group
teardown completed. Final runs used the benchmark-only `--exit-after-checks`
option, which exits after synchronization, buffer cleanup and group teardown.
It does not suppress earlier assertion failures and is not used by the
production adapter. Normal process finalization remains a known limitation
of this test environment.

### EP8/EP16 diagnostic controls

Further paired runs on the same 2.10/P257 stack separate physical host
placement from group size. All rows below use 2048 tokens/rank and the
same hidden/intermediate dimensions, top-k and shared expert as above.
The 128/512-expert rows are synthetic controls, not the GLM model shape.

| EP | Placement | Total experts | Experts/rank | CANN ms | Fused ms | Latency change |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | One host | 256 | 32 | 1.898 | 2.552 | +34.5% |
| 8 | Two hosts, four ranks each | 256 | 32 | 1.896 | 2.522 | +33.0% |
| 8 | One host | 128 | 16 | 1.832 | 2.400 | +31.0% |
| 16 | Two hosts, eight ranks each | 256 | 16 | 2.507 | 2.403 | -4.1% |
| 16 | Two hosts, eight ranks each | 512 | 32 | 2.761 | 2.455 | -11.1% |

Splitting EP8 over two hosts does not reproduce the EP16 crossover.
Reducing local experts helps the candidate but does not make EP8 faster
than CANN. Keeping 32 local experts at EP16 still gives a relative gain.

Rank-0 profiles, captured outside timing, place the EP8 regression inside
the main kernel: approximately 2.226 ms for the candidate versus 1.761 ms
for CANN. Candidate auxiliary device kernels total about 0.05 ms/call.
MAC active time is approximately 1.665 versus 1.285 ms. The candidate
expands FP4 to FP8 and uses the FP8 Cube pipeline; it is not native FP4 MMA.
At EP16, CANN kernel duration grows to about 2.510 ms while MAC active time
is about 1.311 ms, reducing the MAC active ratio from about 73% to 52%.
This supports additional non-MAC waiting at larger group sizes; these
counters do not isolate communication, synchronization and scheduling.

Small-token gains also depend on registered capacity. For EP16 with
256 actual tokens/rank but capacity 2048, CANN takes 0.357 ms and the
candidate 0.442 ms (+24.0%). The automatic candidate low-latency selector
uses registered capacity, not current token count. The earlier capacity-256
result must not be generalized to a service with a larger fixed buffer.

[Diagnostic metrics](diagnostics-20261208.json) record paired timings,
routing statistics, accuracy gates, profile counters and interpretation
limits. These remain operator results rather than serving measurements.

## Measured model serving results

GLM-5.3-w4a4c8-mxfp4 on two eight-device Ascend 950DT hosts, configured as
1P1D: prefill PCP8/EP8/TP1/DP1, decode DP8/EP8/TP1. Only the prefill backend
changes; the decoder remains the same running process. The workload uses
16,384 input tokens, exactly 10 output tokens, temperature zero, no prefix
caching, and concurrency 1/8/32 with 6/24/96 requests per round.

Each P startup is preconditioned at all three concurrency levels. Two
measured rounds per backend run in CANN/fused/fused/CANN order. TTFT is the
mean across requests; throughput is total output tokens divided by the sum
of round wall times. Positive latency change and negative throughput change
indicate regression. Two rounds are not a statistical confidence interval.

| Concurrency | CANN TTFT s | Fused TTFT s | TTFT change | CANN output tok/s | Fused output tok/s | Throughput change |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.851 | 0.869 | +2.08% | 10.726 | 10.550 | -1.64% |
| 8 | 4.689 | 4.805 | +2.48% | 14.352 | 14.018 | -2.33% |
| 32 | 18.424 | 18.853 | +2.33% | 14.505 | 14.180 | -2.24% |

This EP8 serving workload shows no speedup. These results do not measure
EP16 serving, 2P2D, or 6P2D. The separate W8A8 2P2D result is not a W4A4
baseline. Short output text matched in 252/252 paired requests;
this does not replace model accuracy evaluation such as GSM8K.

The runtime is vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`,
torch 2.13.0, torch_npu 2.13.0.post1 and CANN 9.3.0.P257. Both variants use
this PR's `170602f59` runtime source plus the SYRK build-compatibility fix.
The fix accepts DeepGEMM calls already supplying the SDK's precision
argument. Native extensions were rebuilt for 2.13; an EP8 small-shape check
matched CANN exactly for three seeds before serving tests.

The generated model kernel specializes EP8/E256/top8/H6144/I2048 with
registered token capacity **3923**, not 2048. Both P variants load 61.78 GiB
of weights. Available KV memory is 18.78 GiB for CANN and 16.89 GiB for the
candidate. CPU binding was requested but skipped for both because the
container lacks `npu-smi`. No whole-model device profile was collected.

[Model metrics](model-results-20261208.json) include both measured rounds,
end-to-end latency, request/output throughput, configuration and limitations.

## Device validation commands and remaining coverage

On exclusively allocated devices, compare the actual PR adapter with CANN:

```bash
cd "$VLLM_ASCEND_SOURCE"
HCCL_BUFFSIZE=1200 torchrun --standalone --nproc-per-node=8 \
  examples/deepgemm_w4a4/validate_operator.py --tokens 257 --shared \
  --adapter "$PWD/vllm_ascend/ops/fused_moe/deepgemm_w4a4.py"
HCCL_BUFFSIZE=1200 torchrun --standalone --nproc-per-node=8 \
  examples/deepgemm_w4a4/validate_operator.py --tokens 2048 --real-shape --shared \
  --warmup 50 --repeats 200 --exit-after-checks \
  --adapter "$PWD/vllm_ascend/ops/fused_moe/deepgemm_w4a4.py"

# Run on both hosts, with NODE_RANK=0/1 and the same reachable MASTER_ADDR.
HCCL_BUFFSIZE=1200 torchrun --nnodes=2 --nproc-per-node=8 \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port=29693 \
  examples/deepgemm_w4a4/validate_operator.py --tokens 2048 --real-shape --shared \
  --warmup 50 --repeats 200 --exit-after-checks \
  --adapter "$PWD/vllm_ascend/ops/fused_moe/deepgemm_w4a4.py"
```

The harness uses three input seeds, reports per-rank relative RMSE,
maximum absolute error, cosine similarity and expert-count agreement,
and rejects nonfinite outputs, relative RMSE >=1%, or mismatched counts.
After accuracy gates, it warms both paths, alternates their order across
three timing rounds, reports the slowest rank per round, and compares
median latency. Timing includes input quantization and copies; it is not
isolated kernel time.

Cover 0/1/16/256/257/512/2048 tokens, random/zero/hot/empty-rank patterns,
routed-only and shared experts, real model dimensions, repeated calls,
EP8 and EP16. `empty-rank` gives rank 0 no local inputs while peers still
route work. Run the native entry point without `--adapter` to separately
exercise explicit `--low-latency true/false`. Profile to verify the fused
`deep_gemm::mega_moe_impl` path and absence of staged communication calls.

Model accuracy remains pending: compare GSM8K's first 50 examples with
maximum output 2048 using the same checkpoint and unchanged decoder.
Serving timings above cover one 16,384-input/10-output EP8 workload; qualify
other workloads and larger P/D deployments separately. Do not reuse the
old private-runtime accuracy results as validation of this port.

## Archived staged experiment

[historical-results.json](historical-results.json) describes only the
December 3, 2026 **old staged adapter** on a private-derived GLM runtime:
both variants scored 49/50 on GSM8K; staged throughput was lower by
61.6%/69.2%/69.5% at concurrency 1/8/32. These data are preserved for
provenance and do not measure the fused code introduced by this revision.
They establish neither a regression nor a speedup for the fused backend.
