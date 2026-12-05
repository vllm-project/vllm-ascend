# Experimental DeepInfer fused W8A8 MegaMoE

This example accompanies the opt-in `megamoe_backend="deepinfer"` integration.
It requires a patched DeepGEMM-Ascend dependency. Installing an unmodified
upstream `deep_gemm` wheel is insufficient.

## Validation scope

The numerical and performance results below were collected on 2026-12-03
using a **private-derived GLM runtime snapshot**, including CATLASS SFA and
an experiment-local cross-node Mooncake engine-ID fix. They are not results
from an unmodified upstream vLLM Ascend checkout. Both A/B variants used the
same runtime snapshot and decoder; only the prefill MegaMoE backend changed.

The upstream integration in this PR is a port. It has not been rerun on NPUs
against upstream main. Treat the measurements as experimental evidence for
the kernel and adapter, not as an upstream performance guarantee.

## Implementation and switch

Both routed-expert GEMMs use FP8 activations and FP8 weights. The kernel
preserves the tested CANN-compatible BF16 SwiGLU rounding, MXFP8 scaling and
output-side router weighting. Checkpoint tensors are not rewritten on disk.

After input quantization and symmetric-buffer copies, one fused kernel
performs dispatch, GMM1, SwiGLU/quantization, GMM2, shared experts and combine.
The historical `fp8_fp4_mega_moe` Python function name is retained, but this
path selects `mma_type="fp8xfp8"` and FP8 routed weights explicitly.

Merge these keys into the prefill server's existing `--additional-config`:

```json
{
  "enable_fused_mc2": 3,
  "megamoe_backend": "deepinfer",
  "enable_shared_expert_dp": true,
  "multistream_overlap_shared_expert": false
}
```

Keep the existing model, parallelism, attention, scheduling and KV-transfer
options. The default backend is `cann`; set `"megamoe_backend":"cann"` and
restart the service to return to the baseline. Do not switch the backend
on live, transformed weights. The reported comparison leaves decode on CANN.

The experimental path requires BF16 hidden states, MXFP8 routed weights,
SwiGLU, output router weighting, and a fixed symmetric-buffer configuration
across layers. Dynamic EPLB and runtime weight reload are unsupported.
W4A4 and device AOT are outside the scope of this change.

## Build and install

Use an aarch64 container with a mutually compatible Python, torch, torch_npu,
vLLM and CANN stack. The measured stack used Python 3.12 and CANN 9.3.0.P257
on Ascend950DT_9582 (32 AIC / 64 AIV per device).

Start with a functioning vLLM Ascend installation built from this PR and its
matching vLLM version. Preserve its native extensions. The new adapter is
Python, but its DeepGEMM dependency needs a native build.

The following recipe targets the measured P257 stack. Install the platform's
elfutils development headers first (`elfutils/libdwfl.h` and `libelf.h`),
or provide their include directory through `CPATH`. It also requires a
C++20 compiler with `<format>`; the measured build used the CANN HCC toolchain.

```bash
# Run inside the matching development container; use new destination paths.
VLLM_ASCEND_SOURCE=/opt/vllm-ascend
git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git /opt/DeepGEMM-Ascend
cd /opt/DeepGEMM-Ascend
git checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git submodule update --init --recursive
git apply --check "$VLLM_ASCEND_SOURCE/examples/deepinfer_megamoe/deepgemm-w8a8-p257.patch"
git apply "$VLLM_ASCEND_SOURCE/examples/deepinfer_megamoe/deepgemm-w8a8-p257.patch"

python -m pip install tree-sitter==0.25.2 tree-sitter-cpp==0.23.4
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.3.0.P257
export CC="$ASCEND_HOME_PATH/tools/hcc/bin/aarch64-target-linux-gnu-gcc"
export CXX="$ASCEND_HOME_PATH/tools/hcc/bin/aarch64-target-linux-gnu-g++"
export MAX_JOBS=2 DG_USE_LOCAL_VERSION=0
python setup.py build_ext --inplace --force

export PYTHONPATH="/opt/DeepGEMM-Ascend:$VLLM_ASCEND_SOURCE:${PYTHONPATH:-}"
export DG_JIT_CACHE_DIR=/var/cache/deepinfer-w8a8
mkdir -p "$DG_JIT_CACHE_DIR"
python - <<'PY'
import inspect
import deep_gemm
import vllm_ascend
assert "cann_compatible" in inspect.signature(deep_gemm.fp8_fp4_mega_moe).parameters
assert "cann_compatible" in (deep_gemm._C.fp8_fp4_mega_moe.__doc__ or "")
print(deep_gemm.__file__)
print(deep_gemm._C.__file__)
print(vllm_ascend.__file__)
PY
```

Check the printed paths before serving; a later `PYTHONPATH` assignment must
not shadow the patched dependency or this PR. The import check does not
validate NPU execution. Do not prepend the HCC compiler's library directory
to runtime `LD_LIBRARY_PATH`; retain the normal CANN runtime environment.

The patch includes six W8A8 kernel/API changes and three previously required
P257 compatibility changes (ACLNN signature, device include, lazy TileLang
import/version label). The legacy `ascend28` package version label does not
set the device core count. Do not manually force 28 cores on the tested hardware.

The recorded experiment successfully built this patched dependency. This
standalone installation recipe and the upstream port still require a fresh
environment test; they do not reproduce private GLM runtime changes.

## Preinstalling in an image

Build the extension in a container with the same ABI as the final image,
then copy the complete patched DeepGEMM tree, including `_C*.so`, Python
modules and kernel headers, into an image-local directory such as `/opt`.
Include this PR's matching vLLM Ascend installation and Python dependencies.

Keep CANN's `bisheng`, `ld.lld` and development headers: MegaMoE device kernels
still use JIT. Persist `DG_JIT_CACHE_DIR` or package a warmed cache for the
same device/compiler/configurations. Cache misses still compile at runtime.
This PR does not implement a compiler-free device AOT loader.

An image can carry the precompiled C++ extension; a new matching machine
does not need to rebuild it. `docker commit` does not capture mounted NAS
contents, so materialize those files inside the container filesystem first.
Use the normal NPU device/driver mounts when starting the image. No new
Docker image was built or validated as part of this experiment.

## Historical experiment

Configuration: four eight-device hosts, GLM-5.3 W8A8C8 MXFP8.
Prefill used two hosts with TP1/PCP16/EP16, eager execution and MTP1.
Decode used two hosts with TP1/DP16/EP16, FULL_DECODE_ONLY and MTP5;
the same decoder processes served both variants. Both used CANN P257,
CATLASS SFA, FP8 KV/indexer caches and identical scheduling settings.

AISBench GSM8K used the same first 50 examples, temperature 0, maximum
2048 output tokens and evaluation concurrency 16:

| Metric | CANN | DeepInfer |
| --- | ---: | ---: |
| Correct answers | 50/50 | 50/50 |
| Answer extraction | 100% | 100% |
| Truncated outputs | 0 | 0 |

Extracted answers matched for all 50 examples; complete generations matched
for 41/50. This sample does not establish whole-model bitwise equivalence.

Performance used exactly 16,384 input tokens and 10 output tokens. Each
variant had two warmup requests, followed by 6/24/96 measured requests at
concurrency 1/8/32, respectively. There was one A/B round per concurrency.
Input hashes and API usage were checked; profiling was collected separately.

The table reports **aggregate input throughput for the complete PD service**, calculated from the original records as `measured requests * 16,384 / wall_s`. The timing window runs from the first measured request start to the last response completion. It includes the full request lifecycle, including KV transfer and decode; it is neither per-device throughput nor isolated P-node prefill throughput.

**Standalone P-node prefill throughput was not measured in this experiment.** Only the P-side MegaMoE backend changed; decode remained unchanged. Input and output throughput have the same relative improvement because both token counts per request are fixed and both metrics use the same wall-clock window. These input rates are derived from the existing run, not a new benchmark.

| Concurrency | Input throughput CANN / DeepInfer (tokens/s) | Input throughput change | TTFT CANN / DeepInfer (s) | E2E CANN / DeepInfer (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 22,721.20 / 24,865.30 | +9.44% | 0.628748 / 0.565294 | 0.719880 / 0.657617 |
| 8 | 37,488.19 / 40,729.32 | +8.65% | 2.908634 / 2.662056 | 2.999720 / 2.755431 |
| 32 | 38,206.63 / 41,739.27 | +9.25% | 11.430971 / 10.453732 | 11.520970 / 10.545780 |

All 126 performance-request outputs matched. TPOT was approximately 10 ms
and increased by 1.31%/2.51%/2.28%; no decode speedup is claimed. Multiple
rounds and confidence intervals have not been collected.

Single-prefill-rank profiling recorded 76 fused MoE calls in each variant:
212.709 ms total for CANN versus 177.774 ms for DeepInfer (-16.42%). The
candidate trace contained `deep_gemm::mega_moe_impl` and no CANN `MegaMoe`.
Trace sizes were 98,117,368 and 100,337,827 bytes, each below 1 GB.
Kernel totals include communication effects and are not an additive
decomposition of end-to-end latency.

Six operator gates covered EP8/EP16, real GLM dimensions, shared experts,
tail tokens and zero input. Observed output maximum absolute error was zero
and expert counts matched. The device harness's configurable acceptance
threshold is not a universal bitwise-equivalence guarantee. Extreme
subnormal/non-finite inputs have not been qualified.

Transformed shared-expert weights retain an extra cache; observed KV budget
fell from approximately 22.25 to 19.86 GiB per device. Account for this
memory cost when comparing long-context or high-concurrency workloads.

Aggregate measurements and source identifiers are in
[experiment-20261203.json](experiment-20261203.json). Private runtime source,
model weights and full raw traces are not distributed in this PR.

## Device validation command

With compatible NPU dependencies and all eight devices available:

```bash
cd /opt/vllm-ascend
torchrun --standalone --nproc-per-node=8 \
  tests/e2e/nightly/single_node/ops/test_deepinfer_megamoe.py \
  --real-shape --shared --tokens 17 --capacity 16384
```

For EP16, launch the same harness on two eight-device hosts with the usual
`torchrun --nnodes=2 --node-rank=... --master-addr=...` rendezvous arguments.
Keep HCCL/network initialization identical between CANN and DeepInfer.
Rerun the operator gates and end-to-end accuracy/performance on the upstream
port before marking this integration ready for merge.
