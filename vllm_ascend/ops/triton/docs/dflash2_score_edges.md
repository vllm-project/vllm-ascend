# dflash2_score_edges

## Description

- **Function**: Dispatches the existing upstream DFlash2 candidate-pair scoring
  kernel on Ascend NPUs. The model-specific path fuses codebook-row gathering,
  hidden weighting, the edge dot product, and unary-logit addition into one
  Triton kernel without maintaining a second kernel implementation.
  Unsupported layouts and dtypes retain the upstream PyTorch reference.
- **Formula**: For request `b`, draft step `l`, predecessor candidate `p`, and
  successor candidate `c`:
  `score[b,l,p,c] = unary[b,l,c] + sum_r(predecessor[b,l,p,r] * hidden[b,l,r] * successor[b,l,c,r])`.
  At step zero the predecessor is the clamped anchor token; later steps use the
  preceding step's candidates.
- **Algorithm flow**:
  1. Launch one Triton program per `(request, draft step)` pair.
  2. Load the anchor or previous-step predecessor IDs and current candidate IDs.
  3. Gather the predecessor/successor codebook rows and projected hidden state.
  4. Compute the weighted predecessor in the input dtype, then accumulate the
     edge dot and add unary logits in FP32.
- **Supported modes**: Ascend NPU Triton execution with FP16/BF16 codebooks,
  `top_k <= 32`, and `rank <= 256`. Other dtypes, non-contiguous codebooks, and
  larger tiles use the reference path. Hardware results are not claimed by this
  document.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `predecessor_table` | Input | Predecessor codebook | float16 or bfloat16 | `[vocab_size, rank]`, contiguous |
| `successor_table` | Input | Successor codebook | Same as `predecessor_table` | `[vocab_size, rank]`, contiguous |
| `candidate_ids` | Input | Candidate token IDs per request and step | int32 or int64 | `[batch, steps, top_k]` |
| `unary_logits` | Input | Per-candidate unary scores | Floating point | `[batch, steps, top_k]` |
| `hidden` | Input | Projected hidden state | Same as the codebooks | `[batch, steps, rank]` |
| `anchor_token_ids` | Input | Anchor token IDs used at step zero | int32 or int64 | `[batch]`; row stride is supported |
| output | Output | Edge scores | float32 | `[batch, steps, top_k, top_k]` |

## Constraints

- Candidate IDs must be within `[0, vocab_size)`. Only anchor IDs are clamped;
  candidate IDs are supplied by the model's TopK path.
- Empty batch, steps, or top-k returns a correctly shaped FP32 output without
  launching a kernel.
- `NUM_STEPS`, `TOP_K`, `RANK`, `BLOCK_K`, and `BLOCK_R` are compile-time
  constants. `BLOCK_K` and `BLOCK_R` are at least 16 and rounded up to a power
  of two. Changes to these values, input dtypes, strides, alignment, or launch
  options can create new Triton specializations.
- The wrapper calls `.contiguous()` only for candidate IDs, unary logits, and
  hidden states; codebooks must already be contiguous to select the fused path.
- The custom-op boundary supports fullgraph tracing and outer ACLGraph capture.
  Replay must reuse stable input/output addresses while allowing their contents
  to change. No independent warmup registry is introduced; normal model warmup
  must cover every deployed constexpr variant.
- FP32 accumulation follows vLLM #64916 and can change near-tied candidate
  paths relative to lower-precision accumulation.

## Origin and Differences

- **Origin**: Reuses the fused DFlash2 candidate edge scoring implementation
  introduced in vLLM PR #64916.
- **Differences**:
  - Registers the upstream host wrapper as an Ascend `PrivateUse1` custom
    operator instead of relying on the upstream `candidate_ids.is_cuda` dispatch
    condition; the Triton kernel itself is not duplicated.
  - Adds explicit zero-top-k handling and bounded fused selection for the
    checkpoint's selector geometry.
  - Keeps a separate reference path for unsupported inputs and retains the
    outer DFlash draft graph integration.

## Test Cases

The tests compare against an independent FP32 reference and cover exact FP32
accumulation, anchor clamping, INT32/INT64 indices, BF16/FP32 unary logits,
strided inputs, empty shapes, unsupported dtype/layout fallback, fake-output
metadata, fullgraph compilation, and ACLGraph replay with changed inputs.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash2_score_edges.py
```

CPU-only dispatch, reference, and fake checks are in
`tests/ut/models/test_qwen3_dflash2.py` and use the `selector_edges` filter.

## Example

```python
scores = torch.ops.vllm.ascend_dflash2_score_edges(
    predecessor_table,
    successor_table,
    candidate_ids,
    unary_logits,
    hidden,
    anchor_token_ids,
)
```
