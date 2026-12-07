# KDA RecoverSSM Verify

## Description

- **Function**: verify a speculative Kimi K3/K3.1 KDA window against a read-only
  FP32 recurrent checkpoint. Write the output and compact records consumed by
  the existing RecoverSSM Commit implementation. This is a model-specific path
  selected by `AscendKimiK3DeltaAttention`; it does not change GLM/GDN callers.
- **Formula**: use the recurrence, zero-norm handling, query scaling and bounded
  or softplus gate from [KDA RecoverSSM](../../../vllm_ascend/ops/triton/docs/kda_recoverssm.md).
  Cube projects all window probes against the checkpoint. Vector computes the
  Gram terms and triangular correction solve without writing intermediate
  checkpoints. Commit reconstructs only the accepted prefix.
- **Algorithm flow**: one Cube and two Vector subcores process pairs of heads;
  four L1 checkpoint buffers and two GM scratch slots overlap DMA, projection and
  correction. Paired BF16/FP32 conversions and unrolled SIMT loops stage data.
  The first beta row is prefetched and processed during the first projection.
- **Supported modes**: the native fast path is Ascend 950, BF16 activations,
  FP32 state, head dimension 128, 1–128 local heads and windows 4/8. Other inputs
  and other applicable devices retain the production Triton verifier. Fallback
  hardware validation on A2/A3/310P remains a separate requirement.

## Build and production integration

The root `CMakeLists.txt` includes this directory only for Ascend 950. Its
`op_kernel` sources are compiled by CANN bisheng, linked and embedded into the
existing `vllm_ascend_C` extension. `op_host/kda_verify.cpp` validates metadata,
computes the launch grid, prepares the argument ABI and registers
`torch.ops._C_ascend.kda_recoverssm_verify`. This follows the repository's direct
kernel/C++ binding route; it is not an ACLNN vendor operator and is skipped by
the vendor-op directory scan.

The Python wrapper remains in `vllm_ascend/ops/ascendc/kda_recoverssm.py`. It owns
eligibility and existing caller fallback. Python does not invoke a compiler,
load source, construct ctypes arguments or maintain a binary disk cache. A
runtime compiler is not required when using the built wheel. Builds without
the native extension select Triton.

## Parameters

`B` is the request count, `T` the actual token count, `H` the local head count,
`W` the verification capacity, `R` the record capacity and `P` the page count.

| Parameter | Input/output/attribute | Description | Type | Layout |
| --- | --- | --- | --- | --- |
| `q`, `k`, `v` | Input | `[1,T,H,128]` | BF16 | Contiguous heads; packed or unpacked token stride |
| `raw_g` | Input | Raw gates `[1,T,H,128]` | BF16 | Contiguous heads, explicit token stride |
| `raw_beta` | Input | `[1,T,H]`, before sigmoid | BF16 | Contiguous |
| `A_log` | Input | `[H]` | FP32 | Contiguous |
| `dt_bias` | Input | `H*128` values | FP32 | Contiguous |
| `checkpoint_state` | Input | `[P,H,128,128]`, never modified | FP32 | Contiguous pages or padded page stride |
| `query_start_loc` | Input | Nondecreasing offsets `[B+1]` | INT32 | Contiguous |
| `state_indices` | Input | `[B]`; null IDs select zero output | INT32 | Positive explicit stride |
| `correction_cache` | Output | `[R,H,W,128]` | FP32 | Contiguous |
| `kg_cache` | Output | `[R,H,W,256]`, raw key and optional raw gate | BF16 | Contiguous |
| `out` | Output | `[1,T,H,128]`, returned buffer | BF16 | Contiguous |
| `decay_cache`, `normalized_key_cache` | Output | `[R,H,W,128]` | BF16 | Contiguous |
| `lower_bound` | Attribute | Float for bounded gates, or `None` for softplus gates | Python scalar | Runtime value |
| `spec_query_len` | Attribute | `W=4` or `8` | Python int | Fixed AOT variant |
| `store_raw_gate` | Attribute | Whether to write the second half of `kg_cache` | Python bool | Fixed AOT variant |

## Constraints and side effects

- All tensors belong to the worker NPU. `R >= B`, `0 < T <= B*W` and each
  request length is between zero and `W`. Referenced non-null page IDs must be
  within the checkpoint allocation. Device metadata values are prepared by the
  existing metadata builder; the wrapper does not copy them to CPU to validate.
- Output/record buffers must not overlap inputs or each other. Null rows write
  zero output and leave records untouched. Empty rows write no tokens. When
  `store_raw_gate=False`, the raw-gate half of `kg_cache` is untouched.
- Only output, records and declared temporary scratch are modified. Inputs,
  checkpoint dtype/layout/content and process-wide timeout/configuration remain
  unchanged.
- WorkspaceManager owns one FP32 scratch pair per execution slot (ubatch/lane),
  of shape `[2*cube_cores,2,16,128]` per tensor. At 36 Cube cores this is 2.25 MiB,
  independent of layer count. Calls sharing a slot use the ordered model stream.
- The C++ binding owns one immutable binary bundle per NPU context. A mutex
  protects preparation/lookup. Binary bytes and handles remain alive for graph
  replay until worker process teardown. Restart workers after destroying an NPU
  context; context recreation inside one worker process is unsupported.

## Specialization and warmup

There are exactly 16 **build-time** variants: window 4/8, bounded/unbounded gate,
raw-gate storage enabled/disabled, and fixed `H=96`/generic `H<=128`. The fixed-head
variant preserves constant indexing for the target Kimi shape; the generic
variant bounds beta staging storage without generating a binary per head count.

Batch, page count, packed/unpacked QKV, token/gate/index/page strides, tensor
addresses/content and the numerical lower-bound value are runtime inputs. They
do not create a device specialization. Source/compiler changes rebuild the
wheel; they do not compile code during serving. No autotuning is performed.

The owner constructor prepares all embedded binaries on its worker context
before profiling/capture. The existing warmup registry prepares only the
reachable `(bounded, store_raw_gate)` Python dispatch key per layout. Its
`compile()` method is the framework interface name and does **not** compile
device code. Batch and stride no longer multiply the warmup domain. Capture
misses still return `None` for caller fallback without writes.

White-box device compilation count during startup/serving is zero by
construction. Model-workload black-box tracing of shapes, prepared variants and
compiler activity remains pending; unit/operator evidence does not replace the
required GPQA or equivalent workload audit.

## Origin and differences

The parallel Verify algorithm originates from vllm-ascend PR #24470 and the mixed
TileLang/C++ adaptation in #24686. PR #24957 provided the CANN-native kernel.
This integration moves that kernel into `csrc`, uses build-time binaries and
registered C++ bindings, removes Python JIT/ctypes and reduces specialization.
The mathematical recurrence and per-layer Commit ABI are unchanged.

## Accuracy and test cases

The single-operator golden is the existing CPU FP64 recurrent reference. Both
the element-wise pass ratio and maximum error limit must hold:

| Output | `rtol` | `atol` | Maximum absolute error | Required pass ratio |
| --- | --- | --- | --- | --- |
| BF16 output/derived records | `2^-6` | `2^-6` | 1 | At least 99% |
| FP32 correction | `2^-10` | `2^-16` | 0.01 | At least 99% |
| Raw key/gate, unchanged state/padding | Exact | Exact | 0 | 100% |

Tests cover production `H=96` shapes, windows 4/8, packed/unpacked inputs,
strided metadata/gates, padded pages, odd/small heads, tiny norms,
ragged/empty/null rows, eager/ACLGraph execution, multi-layer shared scratch,
changed graph inputs and production Commit.

The current integration additionally exercises all sixteen packaged binary
selections, head-count boundaries 1/128, and Meta dispatch. The host uses
`OpCommand` custom handlers to preserve torch_npu task-queue ordering and keep
the copied argument packet alive until launch, including auxiliary streams.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/test_kda_parallel_verify.py tests/ut/ops/test_kda_verify_runtime.py
OMP_NUM_THREADS=4 VLLM_SSM_CONV_STATE_LAYOUT=SD pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kda_parallel_verify_npu.py
python benchmarks/benchmark_kda_verify.py --batch 6 --window 4 --output result.json
```

The previously reported JIT-native timings and model results from other
implementations do not validate this AOT/C++ integration. Record fresh build,
operator accuracy and latency results for this revision. Full-model GPQA
baseline/candidate accuracy, model-workload throughput/latency and cross-device
fallback hardware validation remain pending until actually performed.

### Local integration validation (2026-12-07)

On Ascend 950DT with CANN 9.3.0.P257, torch 2.10.0 and torch_npu 2.10.0.post7:

- All sixteen device binaries and the C++ host/Meta binding built successfully
  through this directory's CMake target. The test build used a standalone Torch
  library fragment; a complete release-wheel rebuild is still required in CI.
- 244 affected CPU tests and 32 NPU tests passed. Every AOT binary mode was
  compared against FP64 and production Commit. AOT/JIT-native benchmark outputs,
  correction, raw-record padding and derived caches were bit-exact.
- Matched graph timing used 31 samples per arm, alternating arm order, with
  50 invocations per graph and 20 replays per sample. Source snapshots, dtype,
  device, data and buffers were held constant across implementations.

| Batch/window | Triton baseline | Previous JIT-native | AOT/C++ integration |
| --- | ---: | ---: | ---: |
| 6/4 | 46.89 us | 21.57 us | 21.64 us |
| 12/4 | 90.81 us | 37.18 us | 37.22 us |
| 6/8 | 87.53 us | 30.88 us | 30.60 us |

The host had concurrent prefill processes; these are operator measurements
with background activity. They do not establish isolated-card or model-level
performance. The JIT-native reference is the kernel from `1dce9e331e`.
The full `format.sh ci` attempt waited on an existing pre-commit cache lock;
focused Ruff, clang-format, codespell, Markdown lint and repository source
checks passed. Model accuracy, model workload performance and the GPQA-style
service-phase specialization audit remain unverified.
