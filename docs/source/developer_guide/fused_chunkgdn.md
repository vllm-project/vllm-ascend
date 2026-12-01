# Fused TileLang ChunkGDN on A3

This experimental, opt-in backend replaces GDN prefill with two device kernels:
Prepare and recurrent H/O with optional RMSNorm and sigmoid output gating.
It is intended for colleague validation. Default serving continues to use the
existing backend. Decode, mixed prefill/decode, checkpoint/RecoverSSM, PCP and
graph execution retain their existing paths.

## Supported contract

The compiled specialization supports A3 eager execution, Chunk64, 8 Q/K heads
and 24 V heads **per rank**, head dimension 128, BF16 Q/K/V and processed beta,
FP32 gates and contiguous FP32 V-first state `[N,24,128,128]`.
Each invocation accepts at most 8192 tokens and 128 sequences. This limits a
prefill step, not the request context length. Host sequence boundaries must
already be available. Q/K/V may be strided; the last dimension must be contiguous.

Norm fusion additionally requires BF16 weight/Z, RMSNorm epsilon 1e-6,
normalization before gating, no grouped norm, and sigmoid activation.
Unsupported input metadata falls back before launching a TileLang kernel.
A bad/missing artifact or launch failure raises an error; it is not silently
retried on another backend. The first successful dispatch logs the kernel hash.

## What is optimized

| Source | Responsibility |
| --- | --- |
| `prepare.py`, `triangular_solve.h`, `prefix_sum.h` | Q/K normalization, gate prefix sum, FP32 triangular solve, shared Q/K work across sibling V heads, U/W preparation |
| `prepare_schedule.h`, `coefficient.h`, `lowering.py` | Double-buffered L1 prefetch, separate L0C result slots, U/W input prefetch, early 2+1 Vector head publication and Cube consumption, coefficient reuse |
| `recurrent.py` | Persistent recurrent state with fused H/O; optional RMSNorm and sigmoid gating; avoids materializing the full intermediate H history |
| `runtime.py`, `descriptors.py` | Read existing strides, retain V-first state, stream-local reusable workspace and descriptors, write directly into the framework output buffer |
| `compiler.py`, `build.py`, `native_bridge.cpp`, `artifacts.py` | Offline lowering/build, artifact integrity/ABI checks, queued native launches on the current NPU stream with tensor lifetime retention |
| `integration.py`, `attention/gdn.py` | Select eligible prefill calls, preserve cache scatter and connector hooks, skip the standalone norm only when the fused norm actually ran |
| `ascend_config.py`, `device/hardware_profile.py` | Typed opt-in configuration and explicit A3 capability |

Prepare and H/O remain separate kernels: Prepare exposes chunk/head parallelism,
while H/O keeps recurrent state local across chunks. Transpose/cast work is
absorbed into access and compute where possible, not implemented as a sequence
of extra layout conversion kernels. Inv/Cross FP32 global-memory boundaries and
rounding points are preserved. The implementation includes a guarded AscendC
lowering extension because this TileLang compiler's generic GEMM entry waits
for the entire MTE2 queue. It is not a pure portable TileLang DSL backend.

## Dependencies and build

The experimental baseline used CANN 9.3.0, Torch 2.10.0+cpu,
torch-npu 2.10.0.post7, TileLang 0.1.4+ubuntu.24.3.cann930 and
flash-linear-attention-npu-a3 26.11.0.dev20261126+7b0b1b7.
TileLang is an optional build-time dependency; serving loads compiled libraries.
Use the CANN-compatible [Ascend TileLang](https://github.com/Tile-AI/tilelang-ascend) build,
not the CUDA-only package. Algebra derived from its MIT-licensed `opt_gdn` examples
retains attribution and the included `LICENSE.tilelang`.
These kernels use version-sensitive lowering anchors and reject unexpected
generated code. Rebuild and validate before using another compiler/toolchain.

No upstream vLLM source patch is included or required by this backend.
Use the vLLM commit in `.github/vllm-main-verified.commit` for this checkout.
FLA remains required by the model for convolution, decode and fallback.
This PR does not change the default CANN/FLA installation or provide binary wheels.

The A5 TileLang infrastructure introduced in #23525 uses a different compiler
and TVM FFI JIT path. Its pinned wheels are not a substitute for this A3 build
toolchain. This backend uses offline compiled libraries and eager launches;
it does not register A5 graph warmup or change the shared TileLang package entry.

From an installed editable vLLM-Ascend checkout, activate the matching CANN and
Python environment, then build into a new absolute directory:

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh
ASCEND_RT_VISIBLE_DEVICES=-1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python -m vllm_ascend.ops.tilelang.gdn.build \
  --output /absolute/path/fused-chunkgdn-artifacts
```

Compilation does not need a card. Build all three entries (Prepare, H/O core,
H/O with norm) and the C++ launch bridge from sources. The final `manifest.json`
is written only after success. Do not overwrite artifacts used by running workers.
Use the same Torch/torch-npu ABI and CANN toolchain when building and serving.

After a card is assigned, run component validation on one logical device:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
  python -m vllm_ascend.ops.tilelang.gdn.validate \
  --artifact-dir /absolute/path/fused-chunkgdn-artifacts \
  --device 0
```

The command checks core/state against FLA, input-state preservation and fused
norm against the same core output. It reports complete-chain FLA disagreement
separately. Near-zero core differences can be amplified by RMSNorm; a passing
core check does not certify complete-chain or model accuracy.

## Enable in a service

Merge these keys into the existing service's additional config:

```json
{
  "gdn_prefill_config": {
    "backend": "tilelang_fused",
    "artifact_dir": "/absolute/path/fused-chunkgdn-artifacts",
    "fuse_norm": true
  }
}
```

Use `--enforce-eager`, `--mamba-ssm-cache-dtype float32`,
`--max-num-batched-tokens 8192`, and at most 128 sequences. Select TP to obtain
the supported per-rank heads. Setting `backend` to `auto` restores default
dispatch. `fuse_norm=false` retains the optimized core and separate framework norm.
Workspace/output views are borrowed until the next call on the same stream;
standalone callers retaining results must clone them. Workers use a single host
execution thread; concurrent host threads sharing a stream are not qualified.

## Validation evidence and remaining work

The pre-PR experimental source ran on four physical A3 cards (eight dies),
DP1/TP2/EP2/PP4, RouterOnly W4A8, FP32 SSM, eager, batch8192, renderer4,
with MTP, EPLB, static kernels and prefix cache disabled.
The final Prepare implementation passed 22 component comparisons against the
previous fused implementation with bitwise-identical outputs/state, plus
multi-stream, asynchronous descriptor changes, state continuation and output tails.

Same-host NPU Event measurements include Prepare/H/O, interface overhead and norm:

| Input per operator call | FLA | Fused ChunkGDN | Time reduction |
| --- | ---: | ---: | ---: |
| 1 x 8192 tokens | 2.290 ms | 1.614 ms | 29.50% |
| 8 x 1024 tokens | 2.059 ms | 1.610 ms | 21.82% |

Pure-prefill output was one token. RR=0 runs used 16K/C94/N256 and
128K/C110/N128. Fused throughput medians were 41035.90 and 34297.48 input tokens/s.
Historical FLA on another A3 host measured 39494.80 and 32758.66 respectively.
The arithmetic differences (+3.90%/+4.70%) are cross-host references, not a clean
same-host A/B proof. RR=0 did not meet 4s/20s TTFT P90 targets. These are not
full P+D 1K-output measurements.

The prior fused implementation completed GPQA Diamond at 181/198 (91.4141%).
The final Prepare has component equivalence evidence, but a fresh GPQA run and
hardware validation of this repackaged latest-main integration remain pending.
Complete-chain pointwise FLA alignment is not fully qualified. Do not deploy
this experimental option on the strength of throughput alone.

CPU tests live in `tests/ut/ops/test_fused_chunkgdn.py`. Full-model profiling must
retain CPU/NPU events, all ranks and raw data; component traces do not substitute
for matched prefill-step, complete-layer and full-forward analysis.
