# HY4 optimized operator family

## Description

- **Function**: model-specific iHC gates/residuals, rank-local vocabulary and
  expert masks, and executor-owned embedding/position preparation. Shared
  C8/IndexPool/Engram operators belong to prerequisite PR #25711; CATLASS belongs
  to `ops/catlass/hy_v4_flash`.
- **Formula**: for channel c, pre = sigmoid((mix_pre *inverse_rms)* scale_pre +
  bias_pre) + epsilon; post = magnitude *sigmoid((mix_post* inverse_rms) *
  scale_post + bias_post) + epsilon. Reduce pre* hidden in FP32, cast once to
  BF16, and form residual + post * reduced in FP32 before the final cast.
  First-iHC reads these precomputed gates by token ID. Expert masks multiply
  weights by `(expert_map[expert_id] != -1)`, preserving Python negative indices.
  Vocabulary indices map original and added token ranges into a rank-local shard.
- **Algorithm flow**: model adapters select an applicable wrapper; the wrapper
  owns output allocation, strides, grid and compiler options. RoPE positions use
  the staged table for nonlinear prefill, otherwise absolute position + delta.
- **Supported modes**: tested on Ascend 950DT with CANN 9.3, torch/torch_npu 2.13
  and Triton 3.6. A2/A3 and 950PR are unqualified. Existing model dispatch keeps
  unsupported inputs on their established path; these are not global overrides.

Production callers are `models/hy_v4_flash/ihc.py`, `moe.py`, `vocab.py` and
`model_state.py`. Models import public wrappers, not launchable JIT functions.
Model configuration and capability checks stay at those adapters. The wrappers
trust that contract rather than repeat shape/dtype/device checks on every step.
Upstream HYV4HCPreLayer already owns FP32 bias-free gate parameters of the declared
shape; their construction invariants are not rechecked for every decode token.
Live batch, padding, precision and layout eligibility checks remain.

## Parameters

T = active tokens, C = iHC channels, D = hidden width, K = routed experts per
row, E = global expert count, R = request mappings, L = maximum position row.
All tensors are on the selected NPU and use the same device.

| Wrapper / parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| first_ihc_pre.embedding | Input | Token embeddings [T,D] | BF16 | Contiguous |
| first_ihc_pre.token_ids | Input | IDs [T]; invalid IDs use the final zero gate row | INT32/INT64 | Contiguous |
| first_ihc_pre.gates | Input | Precomputed gate table [vocabulary+1,2C], last row zero | FP32 | Contiguous |
| first_ihc_pre returns | Output | Reduced [T,D], post gates [T,C] | BF16, FP32 | New contiguous storage |
| first_ihc_post.hidden | Input | Residual contribution [T,D] | BF16 | Positive row/column strides |
| first_ihc_post.embedding | Input | Original embedding [T,D] | BF16 | Contiguous |
| first_ihc_post.post | Input | Per-channel gates [T,C] | FP32 | Contiguous |
| first_ihc_post returns | Output | Broadcast residual [T,C,D] | BF16 | New contiguous storage |
| fused_ihc_pre_tail.hidden | Input | Channel states [T,4,3072] | BF16 | Contiguous |
| fused_ihc_pre_tail.mixes | Input | Gate projection [T,8] or wider row containing the first eight gates | FP32 | Positive row/column strides |
| fused_ihc_pre_tail.inverse_rms | Input | Per-token inverse norm [T,1] | FP32 | Contiguous |
| fused_ihc_pre_tail.scales / bias | Input | Two scales and eight channel biases | FP32 | Contiguous |
| fused_ihc_pre_tail.magnitude / epsilon | Attribute | Post-gate multiplier and gate epsilon | float | Scalar |
| fused_ihc_pre_tail returns | Output | Reduced [T,3072], post gates [T,4] | BF16, FP32 | New contiguous storage |
| fused_ihc_post.hidden | Input | Reduced state [T,D] | BF16 | Contiguous |
| fused_ihc_post.residual | Input | Residual state [T,C,D] | BF16 | Contiguous |
| fused_ihc_post.gates | Input | Per-channel gates [T,C] | FP32 | Contiguous |
| fused_ihc_post returns | Output | Residual + gated hidden [T,C,D] | BF16 | New storage |
| precise_row_mean.squares | Input | Squared states [T,12288] | FP32 | Contiguous or strided columns |
| precise_row_mean.means | Input/Output | Existing [T,1] means, or None to allocate | FP32 | Contiguous |
| precise_row_mean.rows / workers | Attribute | Ordered precise rows and persistent worker streams | list[int], tuple[Stream,...] | Host metadata |
| precise_row_mean returns | Output | Same means buffer, with only selected rows replaced | FP32 | [T,1] |
| decode_mean_workers.device_index | Attribute | Worker device; cache lifetime is that of the process | int | Scalar |
| decode_mean_workers returns | Output | Three reusable NPU streams on that device | Stream | Host handles |
| mask_local_experts.expert_map | Input | Local expert indices or -1 [E] | INT32 | Contiguous |
| mask_local_experts.ids | Input | Expert IDs [T,K], -E <= id < E | INT32/INT64 | Contiguous |
| mask_local_experts.weights / dtype | Input/Attribute | Routing weights and optional output dtype | FP32, dtype or None | [T,K] contiguous |
| mask_local_experts returns | Output | Masked weights [T,K] | Input dtype or requested BF16 | New storage |
| vocab_indices.tokens | Input | Global token IDs [T] | INT32/INT64 | Contiguous |
| vocab_indices.shard | Attribute | Original/added ranges plus original padding extent | ShardIndices | Host metadata |
| vocab_indices.padding_index | Attribute | Local zero row, or None to emit a mask | int or None | Scalar |
| vocab_indices returns | Output | INT64 indices + BOOL mask, or INT32 indices + None | Integer/BOOL | New [T] buffers |
| prepare_target_embeddings.ids | Input | IDs [T]; discarded negative IDs select row zero | INT32/INT64 | Positive stride |
| prepare_target_embeddings.weight | Input | Registered unquantized table [vocabulary,D] | FP16/BF16/FP32 | Positive strides |
| prepare_target_embeddings.output | Input/Output | Executor buffer [capacity,D], capacity >= T | FP16/BF16/FP32 | Positive strides |
| prepare_prefill_positions.positions | Input/Output | Executor position buffer [3,capacity] | INT64 | Contiguous rows; capacity >= scheduled tokens |
| prepare_prefill_positions.table / row_size | Input/Attribute | Nonlinear prefill positions [requests,3,L] and L | INT64, int | Contiguous table |
| prepare_prefill_positions.deltas / linear | Input | Request deltas and linear-position flags | INT64, BOOL | Contiguous |
| prepare_prefill_positions.mapping / starts | Input | Request indices [R] and cumulative scheduled-token offsets [R+1] | INT32 | Contiguous |
| prepare_prefill_positions.prefill_lens | Input | Prompt lengths indexed by request | INT32 | Contiguous |
| prepare_prefill_positions.input_positions | Input | Absolute positions of scheduled tokens | INT64 | Contiguous |

## Constraints

Model shapes are C=4, D=3072, E=512, K=16. iHC and vocabulary/expert mask
launches require positive T; empty embedding inputs are explicitly a no-op.
First-iHC uses a prepacked zero gate row for invalid or remote token IDs.
Embedding IDs other than discarded negatives must be below the table size.
Nonlinear RoPE table indices must be within L. Mapping entries with no scheduled
tokens do not write output. Callers own all mappings and storage lifetimes.

Reads do not mutate source embeddings, states, masks or routing weights. Mean
preparation changes only selected rows, and input preparation changes only active
rows/positions; output padding and strided backing columns remain untouched.
When means is None, unselected rows are unspecified. The cached mean streams
are process/device-local, with explicit producer/consumer stream waits.

Decode iHC keeps native sigmoid and channel ReduceSum, FP32 arithmetic order and
`enable_fp_fusion=False`; it is checked in eager and NPUGraph replay with changed
inputs and stable output pointers. Precise means retain CANN's single-row order
using validated row tiles, including mixed/unselected rows. Input preparation
runs through ModelState before model execution; it is not a new graph update hook.

## Origin and Differences

The numerical operations originate from #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`. They are model-local wrappers,
so global Triton override registration is N/A. Shared operators are inherited
from #25711. No new environment variable, additional config or warmup registry
is introduced. Compiler/execution errors propagate without catch-all fallbacks.

First-iHC token counts are runtime scalars with `do_not_specialize`, because
they only affect tail masks and launch grids. A derived HAS_TAIL constexpr
keeps the normal full-tile branch free of row-mask comparisons. They no longer create a compiled
variant for every T. Numerical expressions, strides, tiles and compiler options
are retained. The model no longer reexports private JIT definitions.

### JIT specialization

| Kernel family | Remaining compile inputs | Runtime variability |
| --- | --- | --- |
| First-iHC pre | Vocabulary extent, width/channels, full/tail variant, tile=1024, rows=4; FP fusion disabled | Token count is not specialized |
| First-iHC post | Width/channels, hidden strides and full/tail variant; tile=1024, rows=4; FP fusion disabled | Token count is not specialized |
| Decode iHC gate | Channels, mix strides, block=128; FP fusion disabled | Token count is not specialized |
| Decode iHC weighted/post | Width/channels, magnitude/epsilon, blocks=128/1024; FP fusion disabled | Token count changes the grid |
| Expert mask | Expert extent and block=1024 | Number of elements is not specialized |
| Vocabulary | Tile=512 and whether to emit a mask | Token count and shard boundaries are not specialized |
| Target embedding | ID/weight/output strides, width, block=256 | Token count changes only the grid |
| RoPE positions | Dims=3, position stride, max table row, block=1024 | Mapping count and linear/table contents remain runtime inputs |

Pointer dtype/alignment, constexpr values and effective compiler options can
still create variants. Contents and grids alone do not. Newly changed source may
cause a one-time cache miss. Where model dummy/capture executes an operator, it uses these same public
wrappers. Eager first-iHC remains lazy; startup does not precompile every
prefill shape. A separate startup registration is N/A. Cold compilation, new-process
cache restoration and steady execution are reported separately in the PR, using
isolated caches. Operator timings do not imply an end-to-end ITL improvement.

## Test Cases

CPU tests live in `tests/ut/ops/triton/hy_v4_flash/test_{ihc,moe,vocab,native_inputs}.py`.
They cover output dtype/ownership/padding, immutable inputs, strided launch
metadata, sigmoid/sum boundaries, compiler-error propagation, stream reuse and
precise-row updates. JIT launches are mocked; the native CPU mean/sigmoid/sum
operations execute. CPU host-body coverage and whole-file coverage (including
unexecuted JIT statements and import lines) must be reported separately.

NPU cases invoke production wrappers against independent CPU references. Data
movement, token indices, masks and scales are exact. Floating outputs use both
required checks: 99% within combined relative/absolute tolerance and every value
within the maximum error. BF16 uses rtol/atol `2**-6`, max error 1; FP32 uses rtol
`2**-10`, atol `2**-16`, max error 0.01. Precise means additionally compare
bit-for-bit with single-row native reductions.

| Family | Cases |
| --- | --- |
| Decode iHC | 1/48/96/192 tokens, four channels, width 3072, FP32 gates and BF16 rounding |
| First-iHC | 1/5/48/96/4096 tokens, invalid IDs, contiguous and strided hidden states |
| Vocabulary / expert mask | 1/48/96/511/512/513/4096/16384 rows, TP4 shard boundaries, 512 experts, Top-16 and negative IDs |
| Target embedding | Empty/1/48/96 tokens; FP16/BF16/FP32 input/output, strided IDs/weights/output, padding |
| Positions | 1/48/96/1025/4096/16384 tokens/request, permuted mapping, empty mapping entry, text/multiaxis/decode |
| Precise means | 8/16/32/48/96/192 rows, contiguous and strided inputs, selected/unselected spans |
| Graph | Changed decode iHC inputs across two replays, stable allocations and reference outputs |

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/hy_v4_flash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_operators.py
pytest -sv tests/e2e/pull_request/one_card/ops/test_hy4_native_operators.py
```

The PR entry imports the same nightly tests and is registered with A5 routing,
curated selection and an estimated duration. Shared C8/IndexPool/Engram tests
remain in #25711. Whole-model GPQA/AIME and matched AISBench ITL/TTFT/throughput
qualification require exact composed revisions and are separate from these
operator checks; historical scores must retain their original source attribution.

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.ihc import fused_ihc_pre_tail, fused_ihc_post

# hidden/residual: [tokens,4,3072], BF16; gate inputs: FP32 on the same NPU.
reduced, post_gates = fused_ihc_pre_tail(hidden, mixes, inverse_rms, scales, bias, 2.0, 1e-6)
output = fused_ihc_post(reduced, residual, post_gates)
```
