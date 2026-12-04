# KDA RecoverSSM

## Description

- **Function**: Verify a speculative KDA window using one persistent recurrent
  checkpoint per cache page. Record each token's correction and raw key/gate,
  then reconstruct only the accepted recurrent state after sampling. Commit also
  compacts the convolution history prepared by the caller. This supports GLM
  speculative decoding without keeping a full recurrent checkpoint per draft.
  Kimi K3/K3.1 and GLM use request-indexed temporary records.
- **Formula**: For one head, let `S` have shape `[V, K]`. Normalize each query/key
  vector `z` as `z / sqrt(sum(z * z))` over its `K` components. A zero vector stays
  zero. Scale the normalized query by `K**-0.5`. With `a = exp(A_log)` and
  `x = raw_g + dt_bias`:

  ```text
  g = lower_bound * sigmoid(a * x)       if lower_bound is not None
      -a * softplus(x)                  otherwise
  decay = exp(g)
  decayed_state = S * decay[None, :]
  beta = sigmoid(raw_beta)
  correction = beta * (v - decayed_state @ normalized_k)
  next_state = decayed_state + correction[:, None] * normalized_k[None, :]
  output = next_state @ normalized_scaled_q
  ```

  Verification records `correction` and the unnormalized `k/raw_g`. Commit
  reconstructs `next_state` through the accepted prefix from those records and
  the original checkpoint. Softplus uses its linear branch above 20.
- **Algorithm flow** (independent requests and heads, with value-dimension tiles):
  1. `_kda_recoverssm_verify_kernel` loads a request's checkpoint, advances a
     register-held recurrence, writes outputs and compact records, and leaves the
     persistent checkpoint unchanged. Null-page rows produce zero output and do
     not write records.
  2. The shared [`prepare_commit_plan()`](prepare_commit_plan.md) wrapper maps
     speculative rows to sampler rows, clamps accepted lengths to the query
     length and window capacity, and prepares final and optional boundary
     destinations. Null pages and zero accepted lengths become no-op plan
     entries.
  3. The shared [`compact_conv_state()`](compact_conv_state.md) wrapper copies
     the accepted convolution history to the final and optional boundary pages
     selected by the plan. For history length `W` and accepted length `c > 0`,
     the source interval is `[c - 1, c - 1 + W)` and the destination interval is
     `[0, W)`.
  4. `_commit_kda_state_kernel` traverses the accepted records backwards,
     accumulates decay/products and correction outer products, and writes the
     reconstructed recurrent checkpoint. All aligned contexts use two disjoint on-device request filters
     to separate commits with and without a boundary snapshot. Non-crossing
     requests use two matrix buffers; crossing requests retain the existing
     six-buffer recovery path. A5 distributes single-head value tiles across vector cores.
- **Supported modes**: Atlas A3 and Ascend 950DT (A5), inference only, eager and
  NPU graph execution. Atlas A2 and 950PR are not validated by these tests.
  Operator validation is separate from model/worker integration. Serving
  configuration and restrictions are documented in the model-specific
  RecoverSSM feature guide; low-level align arguments alone do not establish
  model support.

### A5 parallel short-window Verify

Kimi K3/K3.1 with RecoverSSM automatically uses the Cube/Vector Verify path on
Ascend 950 when the Ascend TileLang backend is installed. This path supports
BF16 activations, FP32 checkpoints, 128-wide keys and values, and speculative
windows of four or eight tokens. It preserves the existing BF16 decay and
normalized-key records and the existing post-sampling Commit implementation.
Other devices, dtypes, widths, unsupported strides, and unwarmed graph
specializations retain the recurrent Triton path. No new option or environment
variable is required. The Ascend TileLang 0.1.15 APIs are validated.

Following [PR #24470](https://github.com/vllm-project/vllm-ascend/pull/24470),
the short recurrence is rewritten as an FP32 checkpoint projection for all
tokens followed by a small triangular correction recurrence. Cube evaluates
`[K_eff; Q_eff] @ checkpoint.T`. Two Vector subcores prepare independent heads,
compute intra-window Gram coefficients, and solve the correction recurrence.
A four-checkpoint L1 ring overlaps state loads with Cube work; two producer and
consumer slots overlap preprocessing, projection, and output writes. The
implementation uses the current `tilelang.ascend.language` API and native
vector intrinsics, without a separate TileLang checkout or process-wide caches.

Each layer owns its two FP32 scratch tensors, with shape
`[2 * min(cube_cores, ceil(max_requests * heads / 2)), 2, 16, 128]` each. At 36
Cube cores this is 2.25 MiB per layer. Calls using one layer's request records
and scratch must remain ordered, as they already must for Commit. Different
layers and worker devices have disjoint scratch. Verify leaves checkpoints
unchanged and writes only valid request/token records. Null pages produce zero
output and leave records untouched; odd head counts and partial windows keep
the same producer/consumer handshakes. BF16 beta rows are padded internally to
32-byte boundaries. Packed QKV is consumed through a view, without copies.

Workers share compiled executors for identical checkpoint layouts. Startup
registers the packed Kimi variants for every request count through the existing
`JitWarmupRegistry`, after cache binding and before graph capture. Compile keys
contain request count, packed layout, metadata/gate strides, gate mode and raw
gate storage mode; flattened token extent is symbolic. This prevents
recompilation for ragged lengths or page IDs. Other eligible eager layouts can
compile once on first use; a cache miss during graph capture falls back to
Triton rather than compiling inside capture. No activation or metadata values
are copied to CPU for dispatch.

Validation entry points are
`tests/ut/ops/test_kda_parallel_verify.py`,
`tests/ut/ops/test_kimi_kda_recoverssm.py`, and
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kda_parallel_verify_npu.py`.
The NPU test compares output, corrections and derived records with an
independent FP64 recurrence, checks raw records and untouched storage exactly,
and feeds the records into the production Commit. It covers eager execution,
graph replay with changed pages and values, all-null requests, padding,
strided pages/metadata, both gate modes, zero vectors and very small norms.
Accuracy uses the dtype-specific 99% mixed-tolerance and maximum-error criteria
defined in the Triton contribution guide. Performance comparisons must keep
DSpark settings identical: a run without speculative decoding does not execute
Verify and cannot measure this optimization's incremental benefit.

## Parameters

Notation: `B` speculative requests, `T` flattened tokens, `H` local heads,
`K/V` key/value widths, `P` cache pages, `Q` speculative-window capacity,
`L` local KDA layers, `C` convolution channels, `W` convolution history length,
`R` temporary record slots (`R >= B`).
An optional argument's default is part of its description.

### `kda_recoverssm_verify`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k`, `raw_g` | Input | Query, raw key, raw gate, each `[1, T, H, K]` | BF16 / FP16 | ND; token-strided views allowed |
| `v` | Input | Values `[1, T, H, V]` | Same activation dtype | ND |
| `raw_beta` | Input | Update gate `[1, T, H]`; sigmoid is applied internally | Activation dtype / FP32 | ND |
| `A_log` | Input | Per-head log decay scale `[H]` | FP32 in validated callers | Contiguous ND |
| `dt_bias` | Input | Gate bias with `H * K` elements | FP32 in validated callers | Contiguous ND |
| `lower_bound` | Attribute | Gate lower bound; `None` selects negative softplus instead of bounded sigmoid | Python float / `None` | Scalar / N/A |
| `checkpoint_state` | Input | Persistent recurrent state `[P, H, V, K]`, read-only during verification | FP32 / BF16 | Paged ND, explicit strides |
| `correction_cache` | Output | Per-token correction records `[R, H, Q, V]` indexed by request | FP32 | ND, explicit strides |
| `kg_cache` | Output | Raw key and gate, `[R, H, Q, 2 * K]` indexed by request | Same dtype as `k` | ND, explicit strides |
| `query_start_loc` | Input | Nondecreasing token offsets `[B + 1]` | INT32 / INT64 | Strided 1D |
| `state_indices` | Input | Source page per speculative row `[B]`; values at or below `NULL_BLOCK_ID` select null rows | INT32 | Strided 1D |
| `spec_query_len` | Attribute | `Q`, normally `num_speculative_tokens + 1` | Python int | Positive scalar |
| `out` | Output | Output `[1, T, H, V]`; default `None` allocates an output with `v`'s shape and dtype; returns the supplied buffer when present | Same dtype as `v` in validated callers | ND |

### `KDARecoverSSMCommitContext.create`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `layers` | Input | Nonempty sequence of layer objects exposing the fields below | Python sequence | N/A |
| `spec_query_len` | Attribute | `Q`, shared by the local layers | Python int | Positive scalar |
| `max_num_reqs` | Attribute | Capacity of the reusable commit-plan arrays | Python int | Positive scalar |
| Returned context | Output | Retains references to layer-owned pages, stacks gate parameters and allocates address/stride tables and plan arrays | Context object | N/A |

Required layer fields:

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `kv_cache[0]` | Input/Output | Convolution state; normalized view `[P, C, Q + W - 1]` | BF16 in validated callers | Paged ND; channel-first or token-first physical layout |
| `kv_cache[1]` | Input/Output | Recurrent checkpoint `[P, H, V, K]` | FP32 / BF16 | Paged ND |
| `recoverssm_records` | Input | Correction and key/gate scratch buffers with `R >= max_num_reqs` | FP32 and activation dtype | Request-indexed ND |
| `A_log` | Input | Decay parameter with `H` elements, stacked as `[L, H]` internally | FP32 in validated callers | ND |
| `dt_bias` | Input | Gate bias with `H * K` elements, stacked as `[L, H, K]` internally | FP32 in validated callers | ND |
| `gate_lower_bound` | Attribute | Shared `lower_bound` across layers | Python float / `None` | Scalar / N/A |
| `local_num_heads`, `head_dim` | Attribute | `H` and `K`, used to view gate parameters | Python int | Positive scalars |

Each context uses two cache tensors plus request-indexed `recoverssm_records`.

### `KDARecoverSSMCommitContext.commit`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `num_accepted_tokens` | Input | Number of recurrent steps to commit per sampler row; includes any target input step in that row | INT32 | Strided 1D |
| `state_indices` | Input | Source page per speculative row `[B]` | INT32 | Strided 1D |
| `query_start_loc` | Input | Token offsets `[B + 1]`, as in verification | INT32 / INT64 | Strided 1D |
| `request_indices` | Input | Optional mapping from speculative rows to sampler rows; default `None` means identity mapping | INT32 / `None` | Strided 1D / N/A |
| `block_table` | Input | Optional request-to-page table for low-level align destinations; default `None` commits to the source page | INT32 / `None` | Strided 2D / N/A |
| `num_computed_tokens` | Input | Optional prior token count per sampler row, used with `block_table`; default `None` | INT32 / `None` | Strided 1D / N/A |
| `mamba_block_size` | Attribute | Optional token span per align block, at least `Q`; default `None` | Python int / `None` | Scalar / N/A |
| Context checkpoint/convolution pages | Input/Output | Reconstructed state and compacted history are written in place; the method returns `None` | See layer fields | Paged ND |
| Context plan arrays | Output | Full/non-boundary/boundary accepted lengths, final page IDs, boundary page IDs and boundary recovery lengths | INT32 | Contiguous 1D |

Internal kernel arguments consist of the tensors above, INT64 base-address and
per-layer stride tables, element-stride scalars, `NULL_BLOCK_ID` and shape/tile
attributes. `K`, `V`, `BK`, `BV`, `NUM_HEADS`, `SPEC_QUERY_LEN`, gate/align flags,
`BLOCK_D`, `BLOCK_HISTORY`, `DIM_STRIDE`, `USE_1D_CHANNEL_GATHER` specialize their respective kernels. The plan's `HAS_REQUEST_INDICES` and `ALIGN_MODE` are derived
from optional pointer presence by `triton.heuristics`. Address tables and context
buffers are implementation-owned, not user outputs to replace between replays.
The existing plan kernel also produces two predicated accepted-length arrays:
one for requests without a boundary snapshot, and one for requests with one.
Their nonzero entries are disjoint and sum to the ordinary accepted lengths.
Inactive state programs read one zero length and return before loading page IDs.
No constexpr parameter is added; accepted lengths, page IDs and boundary membership
remain device data, including during graph replay. State kernels explicitly
flatten the value/layer/head/request coordinates into a one-dimensional launch,
keeping request rows outermost across backend grid-order differences. Their
`num_layers` argument is runtime-only and marked `do_not_specialize`, including
for single-layer calls; it does not introduce a layer-count constexpr.

## Constraints

- All tensor arguments to a call must be on the same NPU. Shapes and floating
  dtypes must match the parameter tables. The tensor batch dimension for
  activations is 1: requests are represented by flattened token offsets.
- `K`, `V` and `Q` are positive. Every query span is in `[0, Q]`, offsets begin at
  zero and end at `T`, and live page IDs and sampler-row mappings are in range.
  Concurrent live rows must not write overlapping cache pages.
- The last two strides of `q/k/raw_g` are `(K, 1)` and those of `v/out` are
  `(V, 1)`; the head stride of `raw_beta` is 1. Token strides may differ.
  `A_log` and `dt_bias` are contiguous. Cache pages may include page/head padding;
  supplied strides must describe allocated, nonoverlapping storage.
- Layer checkpoint, correction and key/gate inner strides must match within a
  context; page strides may differ by layer. Convolution layout is derived from
  `is_conv_state_dim_first()` and converted to a view, without changing caller
  storage. `W = conv_state_len - Q + 1` must be positive.
- `B` must not exceed context capacity. Accepted counts are clamped to
  `[0, min(query_length, Q)]`. Null pages and zero accepted lengths do not modify
  persistent state/history. Rejected suffix records are not read by commit.
- The caller prepares convolution state before commit. Commit writes only the
  accepted checkpoint destinations and the first `W` convolution positions;
  verification writes `out` and the valid correction/key/gate record spans.
  On A5 the Kimi and GLM5Next integration also supplies two contiguous BF16
  buffers of shape `[capacity, H, Q, K]` per layer. Verify stores the decay
  and normalized key once per valid record. Commit loads both into FP32 for state updates. Together
  the buffers require `4 * capacity * H * Q * K` bytes per layer. Callers
  that omit these optional buffers can still commit from the raw records.
  When the A5 model commit context has a complete decay address table, verify leaves the raw gate half of the
  key/gate record untouched. Its allocation and strides are preserved. The standalone verify default writes both halves.
  Input/output buffers must not alias these write regions unexpectedly.
- `block_table`, `num_computed_tokens` and `mamba_block_size` must either all be
  absent or all be supplied. Low-level align can additionally write a boundary
  checkpoint/history; full align commit is not covered by the GLM `none`-mode
  serving validation. Compact's align copy path has separate exact-copy tests.
  In `align` mode, the final checkpoint is written to the page containing the
  last accepted token. If that token ends exactly at a page boundary, commit
  writes the current page even when the next page has not been allocated.
- Normalization and nonlinear arithmetic operate on FP32 values after existing
  load-time conversions. Output is stored in the activation dtype; checkpoints
  retain their storage dtype. This does not change caller tensor dtype/layout.
  Finite, non-overflowing inputs/intermediates are the validated numerical domain.
- A3 verification/commit use value tiles no larger than 64. A5 can select 128
  where its occupancy/layout rules permit. The caller supplies the window. A3 strided convolution compaction uses 256-channel
  tiles; A5 and contiguous-channel compaction retain 4096-channel tiles.
  State and boundary commit cap their value tiles using the existing
  `triton_utils.get_ub_size_bytes()` result, the key tile and align buffers.
  A3 iterates accepted records at runtime to avoid compiler-expanded matrix
  lifetimes. Ordinary A5 non-boundary launches use one program per reported
  vector core and one buffer stage. Tiles are ordered by request, layer, head and value tile. Each program
  starts at its own index and advances by the number of programs. The kernel unrolls the configured
  window and applies the update only to steps in each request's accepted prefix.
  The estimate covers two matrix buffers without boundary reconstruction and
  six per head for the boundary recovery path.
  Non-crossing aligned requests do not reserve boundary matrices.
  Two rows' worth of vector temporaries
  are reserved before rounding down to a power of two. Context creation initializes
  the shared device-property cache outside graph capture; kernel launch reads its UB budget.
  Missing device properties use the utility's existing
  conservative 192 KiB fallback, including on A5; this is not a hardware-size claim.
  A3 strided compaction copies one history position at a time, preserving exact
  in-place shifts and graph support on Triton-Ascend 3.2.2.
- Create the context before graph capture and retain its buffers and layer
  allocations across replays. Speculative capacity and specialization attributes
  remain fixed for each captured graph; an empty batch is a no-op.
- Hardware evidence records each validated per-device software stack. The
  ordinary commit budget also covers the TP4/H16 case that previously exceeded
  A3 UB capacity with Triton-Ascend 3.2.2.

## Origin and Differences

- **Origin**: Adapted from upstream vLLM KDA RecoverSSM at `c4df37dfcc`, as recorded
  in `vllm_ascend/ops/triton/kda/recoverssm.py`. It implements the paged verify and
  accepted-state commit contracts for Ascend GLM KDA.
- **Differences**:
    - Verify and both commit paths use guarded unit L2 normalization for Q/K.
      The squared norm uses FP32 reduction.
    - FP32 recurrent arithmetic, explicit strided request records and batched
    multi-layer commit are used for Ascend. Persistent state is not advanced
    during verification.
    - Verify avoids the final unnecessary full-state update. A3 ordinary commit
    reconstructs accepted prefixes with runtime iteration; A5 retains static
    window expansion and can process two heads together.
    - Convolution history is compacted by an Ascend kernel with device/layout-aware
    tiles. Commit strides remain runtime arguments where static shapes are not
    required. There is no autograd implementation (N/A for inference).

## Test Cases

The NPU test file uses an independent CPU FP64 forward recurrence for verify
outputs, FP32 correction records and accepted states. Raw key/gate records and
convolution compaction are compared exactly. The same FP64 recurrence covers
zero and small-norm inputs, including the state after each selected accepted
prefix.

Each arithmetic comparison uses the **actual output storage dtype**, computes
errors on CPU in FP64, and enforces both criteria:

| Output dtype | rtol | atol | Fixed maximum absolute error |
| --- | --- | --- | --- |
| FP16 | `2^-9` | `2^-9` | 0.1 |
| BF16 | `2^-6` | `2^-6` | 1 |
| FP32 | `2^-10` | `2^-16` | 0.01 |

At least 99% of elements must satisfy
`abs(actual - golden) <= atol + rtol * abs(golden)`, and **all** elements must have
absolute error at most `max(fixed_limit, 32 * ULP_1.0(output_dtype))`. Non-finite
results/references fail. Pure data movement and unchanged regions require exact
agreement. The small-norm FP64 tests also retain their stronger regression
tolerances. JUnit properties record each comparison's dtype, element counts,
tolerances, pass ratio, maximum error and error limit; comparisons are not pooled
to conceal a failed output.

Coverage includes H32/H64 and K=V128 model dimensions, a recorded B11/L11 compact
shape, FP16/BF16 activations, FP32/BF16 state, windows of 1/2/4/6/8 tokens,
multi-step recovery, sampler-row mappings, page/head padding, metadata strides,
null/empty rows, rejected-all and rejected-suffix records, ragged tiles,
sigmoid/softplus gates, both convolution layouts and exact untouched regions.
The same test file also covers full align commit across/exactly at/before a page
boundary, mixed per-layer convolution layouts, and state commit with
the model's B11/B12 and L11/L12 pool strides. The L34 cases are capacity stress
tests: actual GLM contexts split the 34 KDA layers into groups of 11/11/12.
Pool-stride cases retain the recorded strides with B+2 pages and independent
per-layer allocations; they do not reproduce every shared-pool address alias.
The criteria themselves test the 99% boundary and independently failing the
ratio or maximum-error gate.
The request-indexed regression
`test_request_records_recover_permuted_pages_and_sampler_rows` permutes physical
cache pages and sampler rows independently of speculative request rows. It
checks that verify and commit use the same request's scratch records, including
rejected suffixes filled with NaNs, null pages, and eager/graph execution.
`test_multilayer_paged_commit_maps_sampler_rows_and_compacts_conv` additionally
checks sampler-row mapping and convolution compaction across layers.

Window regressions explicitly check the selected commit path for
Q1/Q2/Q4/Q6/Q8, both local head counts and eager/graph execution, with additional
FP16 and unbounded-gate cases.

Aligned-routing tests cover H8/H16/H32/H64, FP32/BF16 states, K=V=128 and
masked/non-square K/V dimensions, mixed boundary membership, strided metadata,
in-place/out-of-place destinations and eager/NPU graph execution.
They check that the disjoint accepted-length arrays sum to the full commit lengths
and that state commit preserves boundary snapshots and untouched pages.

```bash
pytest -sv -o junit_family=xunit1 \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kda_recoverssm_npu.py \
  --junitxml=kda_recoverssm.xml
```

Earlier validation on 2026-10-28 with verified vLLM `544f182d9` passed on A3
with Triton-Ascend 3.2.2 and 3.6, and on A5 with 3.2.2. The validated
earlier operator source SHA256 (LF line endings) is
`ef436f90cea2db8e251cb1a0de91acd61b586d460c096af5c22634cb082de903`.
Each stack passed all 144 cases with no failures or skips, including H16
eager/graph and align-boundary regressions. Each produced 1280 arithmetic
comparisons. Every comparison independently passed both accuracy gates;
the A3 results below are identical on both tested Triton versions.

| Device | Output dtype | Comparisons | Minimum pass ratio | Maximum absolute error | Error limit |
| --- | --- | --- | --- | --- | --- |
| A3 | BF16 | 252 | 100% | `0.00195286687` | 1 |
| A3 | FP16 | 48 | 100% | `2.28976024e-05` | 0.1 |
| A3 | FP32 | 980 | 100% | `4.11211216e-07` | 0.01 |
| A5 | BF16 | 252 | 100% | `0.00321757621` | 1 |
| A5 | FP16 | 48 | 100% | `1.51970713e-05` | 0.1 |
| A5 | FP32 | 980 | 100% | `4.04177257e-07` | 0.01 |

A3 used torch 2.10.0, torch-npu 2.10.0.post7, and either an isolated
triton-ascend 3.2.2 package or 3.6.0+dev20261013220622. A5 used torch
2.10.0+cpu, torch-npu 2.10.0.post7.dev20261020 and triton-ascend 3.2.2.
The isolated 3.2.2 run does not replace the A3 container's installed package.

Operator accuracy is evaluated against the independent references above.
RecoverSSM off/on changes the model's algorithm path and is not a before/after
comparison of the same Triton optimization. It is therefore not used to judge
whether that optimization preserves numerical accuracy. For the runtime-stride
change, the same-algorithm microbenchmarks below additionally compared all
committed checkpoint tensors: the maximum before/after absolute difference was
zero in all 24 A3/A5, L11/L12, B11/B12 and accepted-length cases. This checkpoint
comparison complements, rather than replaces, the independent golden checks.

Single-operator graph microbenchmarks compared the candidate with `b5326cd6b`
(before runtime-stride changes), alternating both implementations for nine
rounds on B11/B12, L11/L12 and accepted lengths 1/3/6. Commit latency changes
ranged from -5.30% to +5.39% on A3 and -1.49% to +3.62% on A5. Event-averaged
timings include graph submission gaps and are distinct from pure kernel time.

Separately, the RecoverSSM algorithm-switch comparison used GLM-5.3-Flash W8A8
on A3 (DP8/TP2) and local MXFP8 on A5 (DP8/TP1), MTP5 and FULL_DECODE_ONLY.
At actual decode concurrency 90, three-trial median TPOT changed from 34.5218
to 33.0748 ms/token on A3 and 21.1032 to 20.9797 on A5; A5 trial ranges overlap.
Full GSM8K mixed-prefill workload TPOT regressed by 3.26% and 1.62%, respectively.
These off/on results describe algorithm integration and are not attributed to
the runtime-stride optimization.

The 2026-10-27 dataset audit covered all four active RecoverSSM kernels, recording
shape/dtype/stride, scalar specialization parameters and compiled identifiers.
After warmup, GSM8K introduced no JIT memory misses or new/changed persistent
compiler artifacts: A3 retained five variants and A5 six. This is a warm-cache
result for the tested configuration, not a guarantee for arbitrary shapes or
low-level align serving. Explicit specialization attributes are listed above;
runtime strides may still trigger Triton type/alignment specialization.

### A5 verify and state commit latency with FP32 vector records

Measured on one Ascend950DT with main at `7844c21` and the raw-gate store change at `c08a320`. BF16 activations and FP32 state. Each value is the median of 12 paired samples with 16 graph replays per sample. Each graph includes one verify per layer and the first state commit. State reset, plan and convolution are outside the timed interval. Full means every request accepts Q tokens. The mixed ramp cycles through lengths 0 to Q; the alternating and clustered cases contain equal numbers of zero- and full-acceptance requests.

| B / L / H / K / V / Q | Acceptance per request | main (µs) | FP32 records at `c08a320` (µs) |
|---|---|---:|---:|
| 30 / 23 / 12 / 128 / 128 / 4 | full | 1395.09 | 1318.14 |
| 30 / 23 / 12 / 128 / 128 / 4 | mixed ramp | 1299.83 | 1250.26 |
| 30 / 23 / 12 / 128 / 128 / 4 | 0/full alternating | 1263.42 | 1215.07 |
| 30 / 23 / 12 / 128 / 128 / 4 | 0/full clustered | 1394.67 | 1316.90 |
| 12 / 11 / 32 / 128 / 128 / 6 | full | 901.24 | 867.65 |
| 12 / 11 / 32 / 128 / 128 / 6 | mixed ramp | 834.46 | 818.86 |
| 12 / 11 / 32 / 128 / 128 / 6 | 0/full alternating | 827.20 | 807.53 |
| 12 / 11 / 32 / 128 / 128 / 6 | 0/full clustered | 901.42 | 867.74 |
| 12 / 11 / 64 / 128 / 128 / 6 | full | 1741.84 | 1678.88 |
| 12 / 11 / 64 / 128 / 128 / 6 | mixed ramp | 1612.64 | 1585.68 |
| 12 / 11 / 64 / 128 / 128 / 6 | 0/full alternating | 1587.73 | 1547.29 |
| 12 / 11 / 64 / 128 / 128 / 6 | 0/full clustered | 1741.89 | 1677.84 |

Across all 12 cases, verify outputs matched main elementwise. Raw keys matched their inputs and all tested raw-gate slots retained the NaN sentinel on the optimized path. Direct and context commit state checks and adjacent page guards passed. Maximum absolute checkpoint difference from main was 1.49e-08. The sampled FP64 recurrence had maximum absolute error 1.77e-08.

### Extracted-source validation

This split preserves the latest operator and tests from PR #19133 at
`423bc7e0da6f1d17699a7d4bfa6d2438506101bc`. The operator source SHA256
(LF line endings) is
`4e0e6b174d07931f56df9a69a0ad2e9714808fa23f6bb1e204fe019680b7d1fa`.
The same source passed 144/144 A3 cases and 1280 arithmetic comparisons,
with a 100% mixed-tolerance pass ratio for every comparison and the same A3
maximum errors listed above. The current A5 sequence stopped during the
commit microbenchmark because the device ran out of memory; it did not
complete the full accuracy suite. Earlier A5 results above apply to their
recorded source, rather than proving this extracted version passed.
Model dataset results and compilation audits above are historical integration
evidence; the operator-only split does not enable or revalidate serving.

### Configured-window regression

The caller supplies the window. A3 iterates over the accepted prefix at runtime.
A5 ordinary commit unrolls the window and guards each step by the accepted length.
The 30 path cases check Q1/Q2/Q4/Q6/Q8, H16/H32/H64, eager/graph execution,
FP16/BF16 activations, bounded/unbounded gates, null/zero-acceptance rows,
accepted-prefix recovery, and the actual selected kernel.

Historically, for the original Q6 configuration, six A5 B11/B12 and accepted-length 1/3/6
cases were measured against `b7ec33b35` using the same alternating graph
microbenchmark. Committed checkpoints were identical; grouped commit latency
changes ranged from -0.52% to +0.21%. The tests record that historical comparison.

### UB compatibility regression

The original TP4/H16 ordinary commit required 260 KiB on A3 with
Triton-Ascend 3.2.2, exceeding its 192 KiB UB. Accepted-prefix runtime
iteration and the shared UB budget fix that compilation failure without
halving the normal A3 value tile. The A3 strided-copy path is also validated
for exact results and graph capture. A5 retains static commit expansion.

Final-source graph microbenchmarks against `e6ac48c00` use B12, L11, Q6,
K=V128, FP32 checkpoints/corrections and BF16 activations. Each value is
the median of nine alternating samples, with eight calls per graph capture
and eight replays per timed sample. A3 uses Triton 3.6 for a valid pre-fix
comparison; A5 uses 3.2.2. H32/H64 use recorded serving strides. H16 keeps
those padded strides to exercise ordinary A5 commit. Checkpoints are
bitwise identical in all nine cases.

| Device/path | H | Accepted steps | Before (us) | After (us) | Latency change |
| --- | --- | --- | --- | --- | --- |
| A3 ordinary | 32 | 1 | 705.819 | 574.976 | -18.54% |
| A3 ordinary | 32 | 3 | 962.567 | 763.802 | -20.65% |
| A3 ordinary | 32 | 6 | 1290.735 | 1135.232 | -12.05% |
| A5 grouped | 64 | 1 | 375.868 | 376.889 | +0.27% |
| A5 grouped | 64 | 3 | 478.538 | 479.389 | +0.18% |
| A5 grouped | 64 | 6 | 744.741 | 745.046 | +0.04% |
| A5 ordinary | 16 | 1 | 93.820 | 93.595 | -0.24% |
| A5 ordinary | 16 | 3 | 130.539 | 131.881 | +1.03% |
| A5 ordinary | 16 | 6 | 189.493 | 190.258 | +0.40% |

Including plan and compact, context latency changes range from -20.03% to
-10.44% on A3, -0.11% to +0.19% for A5 grouped, and -1.34% to +0.81%
for A5 ordinary. These are operator graph measurements; serving TPOT/ITL
was not remeasured for this UB compatibility change. `UNROLL_COMMIT` and
`USE_1D_CHANNEL_GATHER` are fixed by device/layout; UB selection reads the shared
device-property cache and does not create a new per-iteration compilation parameter.

## Example

The multi-layer and multi-step cases in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kda_recoverssm_npu.py`
show how to allocate page views, call `kda_recoverssm_verify`, construct a commit
context and commit accepted prefixes. Model activation and configuration are
described in the model-specific feature guide. The operator test does not
establish model dataset accuracy or serving performance.
