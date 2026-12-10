# Fused GDN projection preparation

The following sections describe the [shared FLA prepare operator](../fla/fused_gdn_prepare.py)
and its validation from #23401. The [Qwen4Exp packed path](#qwen4exp-packed-prepare)
has its own launcher and test coverage.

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
  gate. Tile selection was validated on Ascend 910_9382 (A3). A2 and A5 are explicitly pending real-device validation (no test
  environment was available); no cross-device performance guarantee
  is implied.

Production caller: `AscendGatedDeltaNetAttention.forward` in
`vllm_ascend/attention/gdn.py`, for packed, non-interleaved projections.
For the shared path, the caller uses its existing split-and-zero path for a single token: each
QKV/B/A slice is already contiguous, so materializing fresh copies would add
work without removing a downstream copy. Multi-token packed projections use
the fused path when supported. The public operator still returns fresh dense
outputs for every supported token count, including one token.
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
| FP16/BF16, and either T < 16 or (W <= 1024 and T < 1024) | 1 | Next power of two of W |
| Remaining FP16/BF16 with W <= 8192 | 2 | Next power of two of W |

Using the maximum of QKV and core widths ensures the complete core allocation
is initialized even when it is wider than QKV. The generic 1024-column fallback
also covers widths above the full-row tile limit.
All row tiles use the same two-dimensional indexing and row/column masks,
including `BLOCK_ROWS=1`.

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

### Specialization audit

| Argument / configuration | Domain and reason | When another variant is needed |
| --- | --- | --- |
| Tensor pointers | QKVZ/core/QKV share FP16/BF16/FP32; B/A independently use the BA dtype | Element dtype or backend alignment class changes; tensor values and complete addresses do not specialize |
| `num_tokens` | Runtime integer; `do_not_specialize` suppresses value/divisibility classes | Integer type changes; crossing a tiling threshold changes the explicit tile constants |
| `QKVZ_ROW_STRIDE`, `BA_ROW_STRIDE` | Element strides, constexpr for address simplification; unit column stride required | Padded or broadcast row layout changes |
| `QKV_WIDTH`, `BA_WIDTH`, `CORE_WIDTH` | Positive TP-local sizes, constexpr for masks and addresses | Model dimensions or TP degree changes |
| `BLOCK_ROWS`, `BLOCK_COLS`, `BLOCK_CORE`, `BLOCK_HEADS` | Finite power-of-two tiles chosen by the wrapper; required by `tl.arange` and compile-time address calculation | A different tile family or width bucket is selected |
| Compiler / target | No autotune or user-dependent compile options in this operator | Backend, device target, compiler options or source version changes |

The model caller uses a model-specific packed GDN interface, not a general
projection-split API. Qwen3.5/Qwen3.6 non-interleaved packed projections are
eligible. Separate QKV/Z projections, interleaved Qwen3-Next layouts and
replicated BA projections retain their existing model path. The public wrapper
does not change input values, dtype or layout. QKV/B/A/core are independent,
dense allocations; Z aliases the input. Broadcast input rows (row stride zero)
are readable and supported. No global environment or external buffer is mutated.

The cache-reuse test covers one-row full-width, two-row, four-row and FP32
column-tiled variants, including integer value 1 and aligned/unaligned counts.
It checks compiled-artifact identity and real outputs; this is bounded operator
evidence, not a substitute for startup/serving compilation counts on a model.

### Startup compilation and warmup

`GdnPrepareKernel` is the shared runtime and warmup launcher.
`AscendGDNAttentionMetadataBuilder.__init__` registers descriptors for its own
`layer_names` during KV-cache initialization, inside the runner's existing
registry window. Target and draft builders register their selected layers;
the inherited host, PCP and RecoverSSM builders use the same registration path.
At this point model construction and projection sharding have finished.
The worker's `kernel_warmup` only compiles the collected registrations before
graph capture; it has no GDN-specific registration list. Neither the model
patch nor the PCP head-sharding function registers kernels.

The metadata builder checks each selected layer's projection layout and constructs a
`GdnPrepareWarmupDescriptor` containing local QKV width, value-head count and
dimension, activation and BA dtypes, and the maximum reachable token count.
Separate projections, interleaved layouts and replicated BA paths do not
register. The operator checks generic descriptor bounds and selects compilation
keys without reading Qwen layer attributes. Identical descriptors are
deduplicated by the registry.

For Qwen4Exp PCP, builder initialization sees the final `TP * PCP` head sharding and
multiplies the scheduler/capture token bound by the PCP group size. The
builder registers that descriptor with the Qwen4Exp packed launcher for
opted-in layers.

Warmup covers aligned, dense model projections using the configured activation
dtype and BA projection dtype. It selects one token representative per reachable
tile family, bounded by scheduler tokens, graph capture sizes and PCP gathering.
The representatives are the existing dispatch thresholds (1, 16, 1024, 8192),
deduplicated by the resulting tile. It uses `TritonWarmupTensor` metadata and
allocates no tensor payloads. Runtime and warmup compute grid, strides and all
tile constants through the same `__call__` method.

The existing `kernel_config.enable_jit_warmup` controls registry compilation;
this operator adds no configuration or environment variable. `enforce_eager`
does not globally disable registry warmup. When warmup is disabled, first use
of a new tile family can compile. Startup dummy runs can also compile before
the worker invokes explicit warmup.
Generic padded/broadcast layouts, different pointer alignment, unexpected output
dtypes, new model dimensions and scalar type changes can still need variants
outside the registered model metadata. This is not a zero-compilation guarantee
for arbitrary public-wrapper inputs.

CPU tests exercise key bounds, group-local target/draft registration,
deduplication, active/inactive registry windows, warmup enablement and
metadata-only compilation. PCP tests execute the head-sharding function with
stubbed linear layers, construct the real PCP metadata builder, and compare
the registered final layout with launches at gathered token counts. NPU tests compile the model
keys and then execute changing token counts with a compilation listener to check
that both real compilation and persistent-cache reload remain absent after warmup.
See [Triton JIT warmup](../../../../docs/source/developer_guide/Design_Documents/triton_jit_warmup.md).

```bash
python -m pytest --confcutdir=tests/ut/model_executor/warmup \
  tests/ut/model_executor/warmup/test_gdn_prepare.py -q
```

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

# Existing worker constructor regression, using the standard UT setup.
# Both checkpoint_enabled=False and True must pass.
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/patch/worker/test_patch_qwen3_5_mtp.py::test_standard_gdn_constructor_registers_packed_weight_after_base_init

# Shared FLA NPU matrix in the original #23401 checkout.
# Select the authorized physical device before starting Python.
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest \
  --confcutdir=tests/e2e/nightly/single_node/ops/singlecard_ops/triton \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py -q
```

Hardware tests cover TP1/2/4/8/16, row-tile dispatch thresholds, partial row
tiles, core-dominant and wide shapes, row padding/storage offsets, FP16/BF16/FP32,
all nine QKVZ/BA dtype pairs, one and 1024 heads, broadcast input rows,
special floating-point bit patterns, and unchanged inputs.
ACLGraph replay verifies changed inputs and reinitialization of dirty outputs.
The cache test holds storage, strides and dtype fixed across aligned and unaligned
token counts, checks compiled-artifact reuse, and validates outputs. AOT tests
check exact outputs, absence of fresh-output clones after compilation, and
downstream mutations of fresh outputs without changing input storage.

At the original #23401 revision, the nightly cases are consolidated in this
operator test file. The representative matrix covers both sides of the actual token thresholds
(15/16/17, 1023/1024/1025 and 8191/8192/8193), rather than repeating unrelated
token triplets at every TP setting. CPU launcher mocks record only launch
metadata; copy and zero correctness is checked against the real kernel on NPU.

## Compliance validation (2026-12-01)

The following results describe revision `1a470bb9a` before the test-only
consolidation. They are historical hardware evidence, not a run of the revised
nightly test matrix. The requested production-path small/mixed-batch comparison,
alternating eager model runs, and forced-row tile ablation remain pending; the
earlier two-kernel comparison below does not substitute for those experiments.

The supplemented revision was tested on Ascend 910_9382 (A3), physical
devices 8/9 (NPU-smi card 4), with CANN 9.2.1, torch 2.10.0,
torch_npu 2.10.0.post7 and triton_ascend 3.6.0.post2. The model runs use
vLLM `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`. The standalone NPU and
operator benchmark harness uses the installed vLLM
`4ba787ec9959e566d3b587a796dff07673324da5` for both compared operators.

### Operator correctness and memory

40 CPU dispatch/metadata/model-branch checks, 24 CPU warmup checks and
209 NPU cases passed. The hardware suite includes exact output comparison,
ACLGraph replay, AOT alias/mutation checks, four token-cache reuse families,
all nine input dtype pairs, head limits and broadcast rows. Two real NPU
warmup tests cover TP2/TP8 runtime token changes without additional compilation
or persistent-cache loading after the declared variants were compiled.

The separate 24-case PyTorch reference matrix also passed under mssanitizer
26.2.0, using the process-local compatibility runner from #23964, a 4 MB
checker cache and disabled allocator caching. All 24 kernels completed with
zero reported memory errors. VECTOR_MASK warnings: **1578**; the status
is `passed_with_warnings`. This is bounded evidence, not proof for arbitrary
allocation sizes or every device.

### Final operator benchmark

Baseline: #23401's earlier two-kernel revision
`5683fc6ecb379c4a03ab3eb90ce7f0712c4ce4a7`. Candidate includes the shared
warmup/runtime wrapper. Both use the same device and inputs. Device timings
are medians of 100 post-warmup profiler kernel records. Public API timings
include allocation and dispatch: 10 alternating rounds, 100 calls per round,
then synchronization. Speedup is baseline time / candidate time.

| Tokens | TP | BA dtype | Baseline kernel (us) | Candidate kernel (us) | Kernel speedup | Public API speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | float32 | 1.460 | 1.240 | 1.177x | 0.980x |
| 4 | 1 | float32 | 3.640 | 1.560 | 2.333x | 0.976x |
| 16 | 1 | float32 | 5.360 | 2.220 | 2.414x | 0.962x |
| 32 | 1 | float32 | 6.380 | 2.800 | 2.278x | 0.980x |
| 128 | 1 | float32 | 11.630 | 5.620 | 2.069x | 0.984x |
| 1023 | 1 | float32 | 59.352 | 10.880 | 5.455x | 0.975x |
| 1024 | 2 | float32 | 8.090 | 7.910 | 1.023x | 1.049x |
| 1025 | 2 | float32 | 8.200 | 7.920 | 1.035x | 1.051x |
| 8192 | 8 | float32 | 24.611 | 24.350 | 1.011x | 1.038x |
| 32768 | 16 | float32 | 75.651 | 75.431 | 1.003x | 1.038x |
| 8193 | 4 | float32 | 25.121 | 25.060 | 1.002x | 1.038x |
| 1025 | 16 | float32 | 10.581 | 9.820 | 1.077x | 1.046x |
| 1 | 2 | bfloat16 | 1.440 | 1.200 | 1.200x | 0.985x |
| 16 | 2 | bfloat16 | 5.120 | 2.040 | 2.510x | 0.980x |
| 4096 | 2 | bfloat16 | 20.300 | 18.691 | 1.086x | 1.040x |

The selected 15-case geometric mean kernel speedup is 1.540x. Public API
results are reported separately because Python dispatch and allocation can
offset the device improvement. The last three cases use the BF16 BA dtype
observed in the validated TP2 model. These figures do not imply model speedup.
Measured public-call latency changes range from -4.83% to
+3.92%; the small-batch regressions remain a limitation.

### Model accuracy and performance

Controlled A/B uses Qwen3.6-35B-A3B W8A8, TP2, BF16 activations, eager mode,
max model length 8192, max batched tokens 4096, max sequences 16, memory
utilization 0.80 and seed 1024. Prefix caching, MTP and multimodal inputs are
disabled; static kernels are disabled in both runs. The baseline uses the
same Ascend parent `bda01e283`, with only `attention/gdn.py` restored from
PR base `e953b96e1` to remove fused preparation. Candidate includes the shared prepare changes from #23401.
This model baseline differs deliberately from the earlier two-kernel operator
baseline above.

GPQA Diamond uses all 198 questions, non-thinking chat templates and temperature
0. It is a direct-choice regression protocol: generation is limited to one
token from the tokenizer's four single-token A/B/C/D labels. Answer options are
deterministically rotated by question index modulo four; missing or invalid
choices count as incorrect. A one-token length stop is expected and is not
an incomplete answer. This is not an official chain-of-thought GPQA score and
does not establish long-reasoning accuracy parity.

| Metric | Baseline | Candidate |
| --- | --- | --- |
| Correct / total | 101 / 198 | 106 / 198 |
| Accuracy | 51.01% | 53.54% |
| Unparsed answers | 0 | 0 |
| Output-limit truncations | 0 | 0 |

Identical predicted choices: 181/198.
Identical generated token sequences: 181/198.
GPQA dataset SHA256: `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305`.

The concurrent runs are not prediction-identical, so their score difference
must not be attributed to the preparation kernel. A fixed-schedule follow-up
sets `max_num_seqs=1` and `async_scheduling=False`, leaving the other eager
model and evaluation settings unchanged. Both implementations score
99/198 and
99/198, with
**198/198 identical generated token sequences**.
Same-process repeats match 198/198
for baseline and 198/198 for
candidate. This supports parity for this fixed-schedule direct-choice workload;
it does not prove batch-invariant or long-reasoning accuracy.

Performance uses a saved subset of the first 64 original GSM8K test questions, exactly 128 generated
tokens per request (EOS ignored), 16 warmup prompts and three measured rounds.
Metric: total output tokens divided by complete batch wall time; this is offline
batch throughput, not online TTFT. Input token sequences and output counts
match across A/B. Shape tracing is disabled during timed rounds.
Median throughput change: **-2.62%**;
median batch latency change: **+2.69%**.
Runs are sequential on one host, so small differences can include run-order
noise; no gain is claimed for other workloads or graph/MTP configurations.

### Model JIT black-box audit

An isolated cold Triton cache and a compilation listener record compiler
invocations separately from persistent-cache loads. Runtime tracing records
shapes, strides, dtypes, alignment classes and constexpr metadata. Counts below
are summed across both TP workers, not unique model-wide artifacts.

| Phase | Compiler invocations | Persistent-cache loads | Distinct shape records |
| --- | --- | --- | --- |
| startup | 2 | 0 | 2 |
| serving_smoke | 2 | 0 | 4 |
| serving_gpqa | 0 | 0 | 44 |
| performance | 0 | 0 | tracing disabled |

The measured eager configuration disables registry warmup, so first-use
compilation in its initial smoke request is expected. Runtime token changes
within each selected tile do not create per-token variants. The registered
warmup path is separately validated by CPU window/coverage tests and real NPU
warmup-to-runtime cache checks. The full-decode graph configuration is separately measured below.

### Full-decode graph model validation

A further controlled pair uses the same TP2 W8A8 model and 16-sequence
GPQA/GSM8K workloads, with `enforce_eager=False`,
`cudagraph_mode=FULL_DECODE_ONLY`, capture sizes `[1,2,4,8,16]`, and
`kernel_config.enable_jit_warmup=True`. Compilation uses the existing
`VLLM_TRITON_JIT_WARMUP_NUM_THREADS=1` setting in both runs. Prefill remains
outside full decode graph replay. `ascend_compilation_config.fuse_norm_quant`
is disabled in both runs: the environment lacks `aclnnAddRmsNormBias`, and
the optional fusion's pattern registration otherwise fails even on baseline.
This setting change is confined to the validation harness.

GPQA direct-choice correct answers: baseline 106/198,
candidate 101/198; identical choices:
181/198. The fixed-schedule precision result above
is the stronger parity check. Three-round median GSM8K throughput changes
**+2.76%**, and batch latency changes
**-2.69%**. First-round generated 128-token
sequences match for 64/64 requests; no general
token-identical claim is made for concurrently scheduled workloads.

Graph-run GDN compilation counts below include warmup, dummy runs and graph
capture in startup, and sum the two TP workers:

| Phase | Compiler invocations | Persistent-cache loads |
| --- | --- | --- |
| startup | 4 | 0 |
| serving_smoke | 0 | 0 |
| serving_gpqa | 0 | 0 |
| performance | 0 | 0 |

### Remaining validation boundaries

- A2 and A5: **pending real-device validation**; no authorized environment is
  available. The implementation has no chip-name restriction, but this does
  not establish cross-device correctness or performance.
- W4A8 model A/B: **blocked**. Both the candidate and unfused baseline fail
  during startup; synchronous baseline execution identifies
  `grouped_matmul_swiglu_quant_v2` in the W4A8 MoE path. No W4A8 accuracy,
  performance or serving compilation result is claimed.
- Other graph modes, MTP and other TP/PCP/DP configurations: **pending**.
  Operator ACLGraph and TP-shape tests do not establish those model outcomes.
- No zero-compilation guarantee is made outside the registered metadata domain.
  A new dtype, layout, model dimension, integer type or compiler target can
  still introduce a specialization.

The eager workload's measured throughput regression remains a performance
limitation. Operator speedups alone are not sufficient to declare every model
configuration improved; the reported model modes must be assessed separately.

## Qwen4Exp packed prepare

[`qwen4_exp/fused_gdn_prepare.py`](../qwen4_exp/fused_gdn_prepare.py) is
enabled explicitly by Qwen4Exp for its non-interleaved packed projections.
Both inputs must be on the same device with unit feature strides. Padding
between tokens is supported. The wrapper accepts an optional caller-owned
contiguous core buffer with matching shape, dtype and device. A task covers
up to eight tokens and 1024 features.
The launcher caps the program count at the number of vector cores and
distributes contiguous task ranges evenly over the launched programs. The
first feature block of each token tile also copies B and A. The token and
task counts are runtime arguments, so startup warmup uses one representative per
shape and dtype configuration.

[`qwen4_exp/gdn_layer_norm_scatter.py`](../qwen4_exp/gdn_layer_norm_scatter.py)
contains the separate gated RMSNorm and PCP token permutation used after the
GDN recurrence.
