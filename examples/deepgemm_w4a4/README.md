# Experimental fused W4A4 MegaMoE backend

This opt-in Ascend 950 backend follows the fused execution framework in
[PR #24450](https://github.com/vllm-project/vllm-ascend/pull/24450), extended
to packed MXFP4 routed inputs. After input quantization, one
`deep_gemm.fp8_fp4_mega_moe` invocation executes dispatch, both expert GEMMs,
SwiGLU and intermediate quantization, shared experts, and combine.
It replaces the earlier staged implementation in this PR. CANN is the default.

**Validation status:** CPU adapter tests and static checks do not validate
the native kernel. Compilation on the target toolchain, NPU accuracy,
distributed correctness, memory use, profiling, and performance remain
pending hardware allocation. No fused-W4A4 speedup or accuracy result is claimed.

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
torch_npu requirements. The target toolchain is Python 3.12, CANN
9.3.0.P257, torch 2.10.0 and torch_npu 2.10.0.post7. Install elfutils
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
weights are cached on first use and increase memory use; the W4A4 memory
impact must be measured. Do not hot-switch backends after loading weights.
Graph execution, decode-only serving and other hardware are not qualified.

## Device validation plan

On exclusively allocated devices, compare the actual PR adapter with CANN:

```bash
cd "$VLLM_ASCEND_SOURCE"
HCCL_BUFFSIZE=1200 torchrun --standalone --nproc-per-node=8 \
  examples/deepgemm_w4a4/validate_operator.py --tokens 257 --shared \
  --adapter "$PWD/vllm_ascend/ops/fused_moe/deepgemm_w4a4.py"
HCCL_BUFFSIZE=1200 torchrun --standalone --nproc-per-node=8 \
  examples/deepgemm_w4a4/validate_operator.py --tokens 2048 --real-shape --shared \
  --adapter "$PWD/vllm_ascend/ops/fused_moe/deepgemm_w4a4.py"
```

The harness uses three input seeds, reports per-rank relative RMSE,
maximum absolute error, cosine similarity and expert-count agreement,
and rejects nonfinite outputs, relative RMSE >=1%, or mismatched counts.
After accuracy gates, it warms both paths, alternates their order across
three timing rounds, reports the slowest rank per round, and compares
median latency. Timing includes input quantization and copies; it is not
isolated kernel time. No measured output from this harness exists yet.

Cover 0/1/16/256/257/512/2048 tokens, random/zero/hot/empty-rank patterns,
routed-only and shared experts, real model dimensions, repeated calls,
EP8 and EP16. `empty-rank` gives rank 0 no local inputs while peers still
route work. Run the native entry point without `--adapter` to separately
exercise explicit `--low-latency true/false`. Profile to verify the fused
`deep_gemm::mega_moe_impl` path and absence of staged communication calls.

Then compare the same W4A4 checkpoint on the upstream runtime with fixed
CANN/candidate configurations: GSM8K first 50 examples with maximum output
2048, followed by 16,384 input/10 output token requests at concurrency
1/8/32. Repeat paired rounds, keep decode unchanged, report TTFT,
end-to-end throughput, memory use and exact runtime/source revisions.
Do not reuse the old private-runtime results as validation of this port.

## Archived staged experiment

[historical-results.json](historical-results.json) describes only the
December 3, 2026 **old staged adapter** on a private-derived GLM runtime:
both variants scored 49/50 on GSM8K; staged throughput was lower by
61.6%/69.2%/69.5% at concurrency 1/8/32. These data are preserved for
provenance and do not measure the fused code introduced by this revision.
They establish neither a regression nor a speedup for the fused backend.
