# Experimental staged W4A4 MegaMoE backend

This opt-in backend restores the December 3, 2026 W4A4 experiment as an
upstream draft. It executes CANN dispatch, DeepGEMM grouped GEMMs and CANN
combine in separate stages, with a 256-token communication window. It does
not call DeepGEMM's fused MegaMoE kernel. CANN remains the default.

Historical measurements were slower than CANN. Use this backend for
experimentation; it is not a performance recommendation. NPU correctness,
performance and memory validation of this upstream port remain pending.

## Precision and scope

Routed expert weights remain packed MXFP4. The first GEMM uses FP4
activations and FP4 weights. SwiGLU produces BF16 values, followed by MXFP8
activation quantization for the second GEMM with FP4 weights. This preserves
the internal sequence observed in the measured CANN P257 W4A4 MegaMoE path;
it does not mean both GEMMs use FP4 activations. Checkpoint files are unchanged.

When shared experts are supplied by mode 3, they run separately with MXFP8
weights and activations. The routed scale is applied to the routing
probabilities before dispatch, and the shared output is added afterwards.
Mode 2 retains the framework's separate shared-expert execution.

The startup checks limit this experiment to Ascend 950, an eager prefill-only
`kv_producer`, TP1/DP1/PP1, PCP greater than one, EP enabled, and EPLB disabled.
All EP ranks must receive the same padded PCP token count so that they run
the same number of communication windows. Empty inputs, redundant experts,
unsupported activation or weight types, and runtime weight reprocessing are
rejected. Runtime reload, LoRA, graph execution, decode-only serving, other
hardware and arbitrary EP layouts have not been qualified.

The adapter sets DeepGEMM's process-wide contiguous-layout alignment to 256,
as required by this experiment. It must not be combined with another
DeepGEMM caller that changes this setting concurrently.

## Installation

Start with a working ARM64 vLLM Ascend environment built from this PR and
matching vLLM, torch and torch_npu versions. The historical experiment used
Python 3.12, CANN 9.3.0.P257, torch 2.10.0 and torch_npu 2.10.0.post7.
Install elfutils development headers (`elfutils/libdwfl.h` and `libelf.h`).

The build compatibility patch below defers an unused optional TileLang import,
avoids an unsupported standard-library include in the P257 compiler, and
adjusts the P257 ACLNN helper signature. It targets the pinned dependency;
it does not implement the fused W8A8 extension from PR #24450.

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

The dependency patch applies to the pinned source, but this installation
recipe has not been rerun on a fresh NPU machine. The historical wheel also
contained unrelated fused-MegaMoE topology changes; this staged backend does
not call that kernel. Device kernels still use JIT and require the CANN
toolchain at runtime. No new Docker image or device AOT build is provided.

## Enable and disable

Merge the following keys into the existing prefill `--additional-config`:

```json
{
  "enable_fused_mc2": 3,
  "megamoe_backend": "deepgemm_w4a4",
  "multistream_overlap_shared_expert": false,
  "enable_shared_expert_dp": true
}
```

Use `--enforce-eager`, TP1/DP1/PP1, PCP8 and EP8 on the prefill instance.
The measured configuration used `HCCL_BUFFSIZE=1200`. Keep the decode instance
on its original CANN configuration. The old local experiment used the value
`"deepinfer"`; this PR uses `"deepgemm_w4a4"` to distinguish the staged FP4
path from the fused FP8 backend proposed in PR #24450.

To disable, select `"megamoe_backend":"cann"` and restart the service.
Do not switch backends in a process that has already loaded expert weights.

## Validation

CPU contract tests import the adapter with mocked native dependencies:

```bash
python tests/ut/ops/test_deepgemm_w4a4.py
```

The manual eight-device numerical harness compares against CANN MegaMoE and
checks finite outputs, relative RMSE below 1%, and identical expert counts:

```bash
HCCL_BUFFSIZE=1200 torchrun --standalone --nproc-per-node=8 \
  examples/deepgemm_w4a4/validate_operator.py --tokens 257 --shared
HCCL_BUFFSIZE=1200 torchrun --standalone --nproc-per-node=8 \
  examples/deepgemm_w4a4/validate_operator.py --tokens 2048 --profile-shape --shared
```

Run both shared and routed-only cases at 16, 256, 257, 512 and 2048 tokens
before merging. The two commands above have not been executed for this port.
CPU mocks do not establish NPU numerical or distributed correctness.

## Historical results

These are archived results from December 3, 2026 on a private-derived GLM
runtime, not a clean upstream checkout or this PR revision. The restored
adapter SHA256 is
`1c413eabbea5f6f9743a0081e2d223d087e664c50efcb522fa424e729a09c4a3`.
The port retains the staged math and communication algorithm and adds
startup/runtime guards, distinct naming, and current-main integration.

GLM-5.3 W4A4C8 MXFP4 ran on 16 Ascend 950DT devices: one eight-device prefill
instance (TP1/PCP8/EP8, eager, MTP1) and one eight-device decode instance
(TP1/DP8/EP8, graph, MTP5). Only the prefill backend changed. CANN was P257
for both variants. The same checkpoint, requests and serving configuration
were used within the pair.

AISBench GSM8K, first 50 test samples, temperature 0, maximum output length
2048 and concurrency 16: both variants scored 49/50 (98%), a difference of
zero percentage points. Per-question correctness agreed for all 50 cases;
this is not proof of full-model numerical equivalence.

Performance used exactly 16,384 input and 10 output tokens, two warmup
requests per variant, and 6/24/96 measured requests at concurrency 1/8/32.
One round was measured; profiling ran separately. Throughput is aggregate
PD-service output tokens per wall-clock second, not isolated prefill speed.

| Concurrency | TTFT CANN / candidate (s) | E2E CANN / candidate (s) | Output throughput CANN / candidate (tokens/s) | Change |
| --- | --- | --- | --- | --- |
| 1 | 0.866 / 2.407 | 0.958 / 2.496 | 10.428 / 4.004 | -61.6% |
| 8 | 4.615 / 15.190 | 4.707 / 15.279 | 14.547 / 4.476 | -69.2% |
| 32 | 18.073 / 59.605 | 18.165 / 59.696 | 14.751 / 4.493 | -69.5% |

Single-prefill-rank profiling showed 76 CANN MegaMoe calls for the baseline
and 608 dispatch/combine calls for the candidate. Candidate row rearrangement
also recorded 608 ScatterUpdateAiCPU calls. These observations suggest
staging and rearrangement overhead; overlapping kernel totals do not prove
an exact end-to-end causal breakdown.

[Historical metrics](historical-results.json) include the original summary
metrics and source-artifact SHA256. Private source, host addresses, checkpoint
paths, model weights and raw model outputs are not included. Fresh-machine
installation, upstream NPU operator/model accuracy, distributed boundary
cases, memory use and performance reruns remain required before merge.

## Related work

[PR #24450](https://github.com/vllm-project/vllm-ascend/pull/24450) proposes a
fused W8A8 implementation. [PR #20742](https://github.com/vllm-project/vllm-ascend/pull/20742)
and [PR #20299](https://github.com/vllm-project/vllm-ascend/pull/20299) propose
fused DeepGEMM MegaMoE paths. This draft preserves the earlier staged
experiment with FP4 input activations in the first routed GEMM and includes
its measured regression. It is not presented as a replacement for those
fused implementations.
