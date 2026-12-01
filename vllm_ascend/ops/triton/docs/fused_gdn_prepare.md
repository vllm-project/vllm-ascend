# Fused GDN projection preparation

## Description

- **Function**: Materialize dense QKV, B and A, and zero the complete GDN
  output buffer in one launch. Z remains a view of the input.
- **Formula**: `QKV = QKVZ[:, :Q]`, `Z = QKVZ[:, Q:].reshape(T, H, D)`,
  `B = BA[:, :H]`, `A = BA[:, H:]`, `core = zeros(T, H, D)`.
- **Algorithm flow**: One `fused_gdn_prepare_kernel` uses compile-time tiles
  of one, two or four token rows. It copies QKV and B/A and initializes core
  with masks for row and column tails. Only column block zero copies B/A;
  their tile width follows the head count instead of the QKV width.
- **Supported modes**: Shared Ascend Triton implementation, without a chip-name
  gate. Tile selection was validated on Ascend 910_9382 (A3). Other applicable
  targets still require validation; no cross-device performance guarantee
  is implied.

Production caller: `AscendGatedDeltaNetAttention.forward` in
`vllm_ascend/attention/gdn.py`, for packed, non-interleaved projections.
Separate projections, interleaved layouts and unsupported metadata retain their
existing preparation. No FLA wheel update or GDN core change is needed.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| mixed_qkvz | Input | Packed QKV followed by Z, shape `[T,Q+H*D]` | FP16/BF16/FP32 | Unit column stride; padded row stride allowed |
| mixed_ba | Input | Packed B followed by A, shape `[T,2*H]` | FP16/BF16/FP32 | Unit column stride; padded row stride allowed |
| qkv_width | Attribute | TP-local QKV width Q | Positive integer | Scalar |
| num_v_heads | Attribute | TP-local V heads H, at most 1024 | Positive integer | Scalar |
| head_v_dim | Attribute | V head dimension D | Positive integer | Scalar |
| mixed_qkv | Output | Dense QKV `[T,Q]` | QKVZ dtype | Contiguous |
| z | Output | Z suffix `[T,H,D]`, aliases QKVZ | QKVZ dtype | View |
| b, a | Output | Dense B and A, each `[T,H]` | BA dtype | Contiguous |
| core | Output | All-zero GDN output `[T,H,D]` | QKVZ dtype | Contiguous |

## Constraints

Inputs must have matching token counts and devices. BA must already be local to
the TP rank. The model caller additionally requires QKVZ to have the hidden-state
dtype. Inputs are not modified; QKV/B/A/core are fresh allocations. Every output
row is initialized, including graph padding. Empty batches launch no kernel.

Let `W = max(Q,H*D)`. Tile selection depends on tensor metadata, without
a host-side prefill/decode flag. Apply the following rows in order:

| Condition | Rows per program | Columns per program |
| --- | --- | --- |
| FP32 QKVZ or W > 8192 | 1 | 1024 |
| FP16/BF16, T >= 8192 and W <= 2048 | 4 | Next power of two of W |
| FP16/BF16, T < 16, or W <= 1024 and T < 1024 | 1 | Next power of two of W |
| Remaining FP16/BF16 with W <= 8192 | 2 | Next power of two of W |

Using the maximum of QKV and core widths ensures the complete core allocation
is initialized even when it is wider than QKV. The generic 1024-column fallback
also covers widths above the full-row tile limit.

Allocations and writes are enclosed in a functional custom op to avoid AOT
cloning fresh mutation arguments. Its fake implementation preserves shape,
dtype, device and dense output strides. Z is constructed outside the custom op
so its alias relationship remains visible. Global row bases and column-block products are promoted to int64 before
large multiplications. Local tile offsets use int32 only when their range fits.

The public wrapper is `fused_gdn_prepare`; callers must check
`supports_gdn_prepare` and preserve their fallback path. Optional caller-owned
output storage from the experimental runtime helper is not exposed here because
the production caller always requests fresh outputs.

### JIT specialization

Widths, row strides and tile sizes are constexpr. Token count is a runtime
row-mask argument marked `do_not_specialize`, so different counts of the same
integer type within one tile configuration do not add value or divisibility
specializations. Crossing a tile-selection threshold can select another compiled
variant. Input dtypes, pointer alignment, integer types, layouts and compiler
options can also select variants.

### Startup compilation and warmup

This operator does not register with `JitWarmupRegistry`. Configured model dummy
runs can compile the variants they actually exercise; they do not guarantee
coverage of all tile configurations or every supported dtype and layout. An unseen
variant can therefore compile on first use. Removing token-count specialization
reduces that risk but does not establish zero serving-time compilation.

The contribution guide requires complete wrapper/registration coverage **where
warmup is used**. A future registry integration must use the same
`AscendTritonJitKernel` wrappers for runtime and warmup, enumerate the reachable
tile configurations, and register during the model's active registry window;
import-time registration or custom-op registration alone is insufficient.
See [Triton JIT warmup](../../../../docs/source/developer_guide/Design_Documents/triton_jit_warmup.md).
Cold/warm cache measurements and compilation counts separated into startup,
capture and serving phases remain required before merge. If model dummy runs
leave reachable variants uncovered, add registry coverage before merging.

## Origin and Differences

Extracted from the combined A3 optimization work in #22489, originally based on
the preparation kernel in #21820. Combines the generic-only #23250 and
prefill-only #23248 into one implementation and one model integration.
Promotes address indices before multiplication and validates input metadata.
There is no Q/K normalization, gate activation, convolution or state update.

Representative Qwen3.5/Qwen3.6 shapes at TP size P are QKVZ `[T,12288/P]`,
QKV `[T,8192/P]`, BA `[T,64/P]`, and core `[T,32/P,128]`.

## Test Cases

Reference: PyTorch slicing, contiguous copies and `torch.zeros`. Data movement
and initialization require bit-exact equality (`rtol=0`, `atol=0`).

```bash
# CPU dispatch/metadata/model-branch checks; the launch is simulated.
python -m pytest --confcutdir=tests/ut/ops tests/ut/ops/test_fused_gdn_prepare.py -q

# Real NPU tests. Select the authorized physical device before starting Python.
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest \
  --confcutdir=tests/e2e/nightly/single_node/ops/singlecard_ops/triton \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare_unified.py -q
```

Hardware tests cover TP1/2/4/8/16, row-tile dispatch thresholds, partial row
tiles, core-dominant and wide shapes, row padding/storage offsets, FP16/BF16/FP32,
mixed BA dtype, special floating-point bit patterns, and unchanged inputs.
ACLGraph replay verifies changed inputs and reinitialization of dirty outputs.
The cache test holds storage, strides and dtype fixed across aligned and unaligned
token counts, checks compiled-artifact reuse, and validates outputs. AOT tests
check exact outputs and absence of fresh-output clones after compilation.

On 2026-12-01, Ascend 910_9382 / CANN 9.2.1 / torch 2.10.0 /
torch_npu 2.10.0.post7 / triton_ascend 3.6.0.post2 passed 35 CPU checks and
173 hardware cases. A separate PyTorch reference matrix passed 24 precision and
24 instrumented memory checks. The latter used mssanitizer 26.2.0 with the
process-local compatibility runner from PR #23964, a 4 MB sanitizer cache and
allocator caching disabled. All 24 instrumented kernels completed without
memory errors; 1578 VECTOR_MASK warnings remain visible, so the checker result
is `passed_with_warnings`, not warning-free.

## Operator performance

The table compares this unified implementation against this PR's earlier
two-kernel revision `5683fc6ecb379c4a03ab3eb90ce7f0712c4ce4a7`, on NPU0 of
the same A3 host. Inputs use BF16 QKVZ and FP32 BA with the TP-local shapes above.
Each device median uses 100 post-warmup kernel records from the NPU profiler.
Public API timings include allocation and dispatch: ten alternating rounds per
implementation, 100 calls per round followed by synchronization, reporting the
median amortized call time. Ratios are baseline time / unified time.

| Tokens | TP | Baseline kernel (us) | Unified kernel (us) | Kernel speedup | Public API speedup |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 1.460 | 1.240 | 1.177x | 0.978x |
| 4 | 1 | 3.660 | 1.560 | 2.346x | 0.987x |
| 16 | 1 | 5.560 | 2.260 | 2.460x | 0.958x |
| 32 | 1 | 6.240 | 2.870 | 2.174x | 0.975x |
| 128 | 1 | 11.351 | 5.601 | 2.027x | 0.977x |
| 1023 | 1 | 60.061 | 11.111 | 5.406x | 0.967x |
| 1024 | 2 | 8.050 | 7.800 | 1.032x | 1.042x |
| 1025 | 2 | 8.191 | 7.861 | 1.042x | 1.047x |
| 8192 | 8 | 24.101 | 23.650 | 1.019x | 1.035x |
| 32768 | 16 | 75.272 | 74.871 | 1.005x | 1.035x |
| 8193 | 4 | 24.040 | 23.601 | 1.019x | 1.044x |
| 1025 | 16 | 10.940 | 10.100 | 1.083x | 1.042x |

Across these 12 selected cases, the geometric mean device speedup is 1.553x.
Public API calls below 1024 tokens were about 1.3-4.3% slower in this run despite
faster device kernels; sampled larger calls were about 3.4-4.5% faster. This is
a limited operator experiment on a host with resident service allocations,
not a model-throughput result or a guarantee for every shape.

Model accuracy, MTP parity, parallel-mode integration, black-box compilation
counts and end-to-end performance remain merge gates. Historical combined-runtime
performance is not attributed to this PR alone.
