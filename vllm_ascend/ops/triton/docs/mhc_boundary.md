# mhc_boundary

Source: `vllm_ascend/ops/triton/mhc_boundary.py` (public wrapper:
`mhc_boundary_norm`).

## Description

- **Function**: Runs one manifold hyper-connection (mHC) sub-layer boundary in
  a single launch. It recombines the sub-layer output into every residual
  stream, collapses the updated streams with the delayed pre-mix of the
  incoming boundary, and normalizes that collapse. It returns the updated BF16
  residual state and the normalized BF16 input of the next sub-layer. The
  operator replaces the `HcPost` + `HcPreV3` collapse + `RMSNorm` sequence, so
  the collapse output never reaches HBM.
- **Formula**: For token `t`, stream `j`, column `h`, and `m = hc_mult`:

    ```text
    updated[t, j, h] = post[t, j] * sublayer_out[t, h]
                     + sum_i comb[t, i, j] * residual[t, i, h]
    collapsed[t, h]  = sum_j pre_mix[t, j] * updated[t, j, h]
    normalized[t, h] = collapsed[t, h]
                     * rsqrt(mean(collapsed[t] ** 2) + epsilon)
                     * weight[h]
    ```

    `updated` is materialized in BF16 before the collapse reads it, and the
    collapse is materialized in BF16 before the normalization reduction reads
    it, reproducing the BF16 boundaries of the unfused sequence. Recombination,
    collapse, the squared-sum reduction and the affine transform all run in
    FP32.
- **Algorithm flow** (processed row by row, independently):
    1. The wrapper validates shapes, dtypes and contiguity, resolves the column
       part plan for the hidden size, and allocates both outputs.
    2. One program owns one token row. The row is covered by up to three full
       power-of-two column parts plus one optional tail part; the plan covers
       the row exactly whenever the hidden size allows it, and masks only the
       tail otherwise.
    3. Each part loads the sub-layer output row and all four residual streams
       once, then walks the output streams in index order. Per stream it starts
       from the injected sub-layer output, adds the incoming streams in index
       order, rounds to BF16, stores that stream of `updated`, and accumulates
       the rounded value into the FP32 collapse accumulator of its part.
    4. The collapse accumulators of every part stay resident in UB, so the
       squared-sum reduction completes without re-reading `updated`.
    5. After the reduction the kernel applies the reciprocal RMS and the norm
       weight to each resident part and stores the normalized row.
- **Supported modes**: Atlas A3. The capability
  `MHC_BOUNDARY_FUSION` is granted on A3 only; A2 and 950PR&950DT Products keep
  the unfused sequence. NPU eager execution and NPUGraph capture and replay are
  supported. The public wrapper keeps a PyTorch fallback for non-NPU tensors.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `sublayer_out` | Input | Sub-layer output with shape `[tokens, hidden_size]`; production width is `5120` | BF16 | ND, contiguous |
| `residual` | Input | Incoming mHC residual state with shape `[tokens, hc_mult, hidden_size]` | BF16 | ND, contiguous |
| `post` | Input | Per-stream injection weights with shape `[tokens, hc_mult]` | FP32 | ND, contiguous |
| `comb` | Input | Doubly-stochastic inter-stream weights with shape `[tokens, hc_mult, hc_mult]`, indexed `[token, source, target]` | FP32 | ND, contiguous |
| `pre_mix` | Input | Delayed collapse weights of the incoming boundary with shape `[tokens, hc_mult]` | FP32 | ND, contiguous |
| `weight` | Input | RMSNorm weight with shape `[hidden_size]` | BF16 | Contiguous 1-D ND |
| `epsilon` | Attribute | RMSNorm epsilon; DeepSeek V4.1 Flash uses `1e-20` | Float | Scalar |
| First return value | Output | Newly allocated updated residual state with the `residual` shape | BF16 | Contiguous 3-D ND |
| Second return value | Output | Newly allocated normalized sub-layer input with the `sublayer_out` shape | BF16 | Contiguous 2-D ND |
| `HIDDEN_SIZE` | Internal compile-time attribute | Columns per stream; production value is `5120` | Integer | Scalar |
| `HC_MULT` | Internal compile-time attribute | Residual streams in the static loop; production value is `4` | Integer | Scalar |
| `PART_SIZE` | Internal compile-time attribute | Width of each full column part; production value is `2048` | Integer | Scalar |
| `NUM_FULL_PARTS` | Internal compile-time attribute | Full parts before the tail, at most `3`; production value is `2` | Integer | Scalar |
| `TAIL_BLOCK` | Internal compile-time attribute | Width of the masked tail part, or `0` when the full parts cover the row; production value is `1024` | Integer | Scalar |

## Constraints

- `residual` must be 3-D and `sublayer_out` 2-D. Every input must be
  contiguous. Shape, stream-count, hidden-size and contiguity mismatches raise
  `ValueError`.
- The kernel covers exactly four residual streams. The stream loads are
  unrolled so the recombination keeps the index order of the unfused operator;
  other stream multiplicities fall back.
- The hidden size must be at most `MHC_MAX_HIDDEN_SIZE` (8192). One program
  keeps a whole row's FP32 collapse accumulator in UB, and the four BF16
  residual streams plus the FP32 working tiles of one part must fit beside it
  in the 192 KB A3 unified buffer. Larger rows fall back.
- The activation dtype must be BF16. `mhc_boundary_fusion_applies` reports
  coverage for a hidden size, stream count and dtype without allocating.
- The wrapper is out-of-place and mutates no input.
- The arithmetic reproduces the unfused sequence operation by operation, with
  one exception: the squared-sum reduction accumulates one partial sum per
  column part instead of one over the whole row. That changes only the FP32
  reduction order of the normalization statistic.
- NPUGraph replay requires fixed tensor addresses, shapes, strides and launch
  arguments. Refreshing input values before replay is supported and tested.
- Token count is not a kernel argument and only changes the launch grid, so row
  counts never trigger recompilation. The specialization keys are the tensor
  dtypes and address alignment classes, `HIDDEN_SIZE`, `HC_MULT`, `PART_SIZE`,
  `NUM_FULL_PARTS`, `TAIL_BLOCK` and `enable_fp_fusion`. Every compile-time
  value is derived from the model configuration, so one deployment compiles one
  variant. The remaining recompilation risk is the address alignment class of
  `sublayer_out`: the wrapper calls `contiguous()` on it in the model, and the
  other tensors are allocator-returned or parameters, so all of them keep one
  alignment class in practice. If a deployment is observed to compile more than
  one variant, `do_not_specialize_on_alignment` on the pointer arguments
  removes that trigger.
- `enable_fp_fusion=False` keeps the multiply and the add separate, matching
  the accumulation the unfused operators perform.
- No warmup registration is added. The same public wrapper compiles and runs
  the kernel, so normal startup, graph capture, or the first request prepares
  the single variant.

## Origin and Differences

- **Origin**: Developed from scratch for
  [RFC #24242](https://github.com/vllm-project/vllm-ascend/issues/24242),
  which defines the fused pre-layer and post-layer mHC operators, their
  on-chip residency and mixed-precision invariants, and the requirement to
  keep a clean unfused fallback switch.
- **Differences**:
    - The unfused sequence writes the collapse output to HBM only for RMSNorm
      to read it back. This operator keeps the collapse resident in UB and
      emits the normalized row directly.
    - The recombination, collapse and normalization run as one launch instead
      of three, removing two per-boundary dispatches from eager prefill.
    - The coefficient projection is not fused. `npu_hc_pre_v3` still computes
      `post`, `comb` and `pre` from the updated residual state, so those
      tensors stay bitwise identical to the unfused path and no Cube work
      moves into Triton.
- **Replacement plan**: This is a permanent vector-path specialization for
  hidden sizes that fit a row in UB. It is complementary to the AscendC
  `HcPostPreNorm` fusion proposed in
  [#24163](https://github.com/vllm-project/vllm-ascend/pull/24163), which
  covers 1-4096 tokens at hidden size 5120 on the 20-Cube A3 configuration and
  additionally fuses the coefficient epilogue. Where both are available, the
  AscendC operator is expected to win inside its covered range, and this
  operator covers the long-prefill shapes, hidden sizes and builds it leaves
  to the unfused sequence.
- **Production integration**: `DeepseekV41DecoderLayer.hc_attention_boundary`
  in `vllm_ascend/models/deepseek_v41/model.py` selects this wrapper for the
  attention-to-MoE boundary when
  `--additional-config '{"ascend_fusion_config": {"fusion_ops_mhc_boundary": true}}'`
  is set, the hardware grants `MHC_BOUNDARY_FUSION`, batch-invariant mode is
  off, the post-attention norm has no loaded bias, and the residual and
  coefficient tensors are contiguous. A non-contiguous input stays on the
  unfused sequence. The custom op is
  registered as `ascend_mhc_boundary_norm`. The switch defaults to `false`.
  The MoE-to-attention boundary spans two decoder layers and still runs the
  unfused sequence.

## Performance

No Atlas A3 measurement has been taken for this operator yet; hardware numbers
are left to CI and to reviewers with A3 access. The static HBM accounting below
is what the fusion changes, and it is derived from the tensor sizes rather than
measured.

Per token, at hidden size 5120 with four BF16 streams, one `[tokens, hidden]`
tensor moves 10,240 bytes and one `[tokens, 4, hidden]` tensor moves 40,960
bytes. The per-launch read of the coefficient projection weights and the 96
bytes of per-token coefficients are excluded.

| Stage | Unfused (B/token) | With this operator (B/token) |
| --- | ---: | ---: |
| Recombination: read sub-layer output and streams, write updated streams | 92,160 | 102,400 (also writes the normalized row) |
| Collapse: read updated streams, write collapse | 51,200 | 51,200 (collapse output discarded) |
| RMSNorm: read collapse, write normalized row | 20,480 | 0 |
| Total | 163,840 | 153,600 |

The boundary moves 6.25% less data and runs two launches instead of three. The
remaining 51,200 bytes are the coefficient projection: it must stream the
updated residual state, and `npu_hc_pre_v3` also writes a collapse output that
this path discards. A coefficients-only entry point would remove those 10,240
bytes and bring the boundary to 143,360 bytes per token, which is the lower
bound for this split. That belongs to the operator that owns the projection and
is not part of this change.

## Test Cases

The nightly test compares both outputs against the unfused `npu_hc_post`,
collapse and `npu_rms_norm` sequence under the unified BF16 accuracy criteria
(relative or absolute difference within `2^-6` for at least 99% of elements,
maximum absolute difference at most 1):

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mhc_boundary.py
```

Coverage includes the production hidden size at decode batches, odd token
counts, tile edges and long-context prefill chunks up to 8192 tokens; every
supported column part plan including a masked tail; input preservation;
NPUGraph replay with refreshed inputs; and the rejected geometries.

Hardware-independent tests cover the part plan, the coverage predicate, the
PyTorch fallback against the unfused sequence, the launch configuration, the
empty batch, and the rejected shapes and layouts:

```bash
pytest -sv tests/ut/ops/test_mhc_boundary.py
```

Decoder dispatch, including the fallback when the post-attention norm carries a
loaded bias, is covered by:

```bash
pytest -sv tests/ut/models/test_deepseek_v41_hyper_connection.py
```

## Example

```python
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.mhc_boundary import mhc_boundary_norm

tokens = 4096
hc_mult = 4
hidden_size = 5120
sublayer_out = torch.randn((tokens, hidden_size), device="npu", dtype=torch.bfloat16)
residual = torch.randn((tokens, hc_mult, hidden_size), device="npu", dtype=torch.bfloat16)
post = torch.rand((tokens, hc_mult), device="npu", dtype=torch.float32) * 2
comb = torch.rand((tokens, hc_mult, hc_mult), device="npu", dtype=torch.float32)
pre_mix = torch.rand((tokens, hc_mult), device="npu", dtype=torch.float32)
weight = torch.randn(hidden_size, device="npu", dtype=torch.bfloat16)

updated, normalized = mhc_boundary_norm(sublayer_out, residual, post, comb, pre_mix, weight, 1e-20)
assert updated.shape == residual.shape
assert normalized.shape == sublayer_out.shape
```
