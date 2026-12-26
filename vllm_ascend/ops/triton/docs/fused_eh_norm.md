# fused_eh_norm

## Description

- **Location**: `vllm_ascend/ops/triton/linearnorm/fused_eh_norm.py`.
- **Function**: Fuse position-zero embedding masking, two weighted RMS normalizations, and concatenation for GLM MTP and HY4 DFly input projections.
- **Formula** (per token `i`, with reductions and arithmetic in fp32):

  ```text
  e[i] = 0 if positions is not None and positions[i] == 0 else inputs_embeds[i]
  e_norm[i] = e[i] * rsqrt(mean(e[i]^2) + eps) * enorm_w
  h_norm[i] = previous_hidden[i] * rsqrt(mean(previous_hidden[i]^2) + hidden_eps) * hnorm_w
  output[i] = concat(e_norm[i], h_norm[i])
  ```

- **Algorithm flow** (processed row by row, independently):
  1. Launch `min(N, 65535)` Triton programs (returning early for `N == 0`), each striding over token rows with `int64` pointer offsets and a block padded to the next power of two of the hidden size.
  2. Mask out padded channels and zero the embedding at position zero. Previous hidden states are not position-masked.
  3. Normalize the two inputs independently, using their respective weights and the same epsilon by default; `hidden_eps` can supply a distinct second epsilon.
  4. Store the normalized embedding and hidden state side by side, casting to the embedding dtype.
- **Supported modes**: Ascend NPU inference with Triton-Ascend. GLM defaults retain their existing behavior; HY4 uses the unmasked variant.

## Parameters

The first six parameters are required; the keyword-only options have defaults.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `positions` | Input | Position of each token, shape `[N]`; zero masks the embedding. `None` disables masking | int32 / int64 | Contiguous 1D |
| `inputs_embeds` | Input | Token embeddings, shape `[N, H]` | fp16 / bf16 / fp32 | ND, row/column strides supported |
| `previous_hidden` | Input | Previous hidden states, shape `[N, H]` | Same as embeddings in the tests | ND, row/column strides supported |
| `enorm_w` | Input | Embedding RMSNorm weights, shape `[H]` | Same as embeddings in the tests | Contiguous 1D |
| `hnorm_w` | Input | Hidden-state RMSNorm weights, shape `[H]` | Same as embeddings in the tests | Contiguous 1D |
| `eps` | Attribute | Positive finite normalization epsilon | float | Scalar |
| `hidden_eps` | Attribute | Optional second epsilon; defaults to `eps` | float / None | Scalar |
| `enable_fp_fusion` | Attribute | Compiler FP fusion, default True; HY4 passes False to retain its rounding | bool | Scalar |
| Return value | Output | Concatenated normalized values, shape `[N, 2H]` | Same as `inputs_embeds` | Contiguous ND |

## Constraints

- All tensor inputs must be on the same NPU. The wrapper checks matching activation shapes; callers ensure compatible weights and devices.
- The test contract uses matching floating-point dtypes and finite values. Mixed floating-point dtypes are not covered.
- The two activation tensors may have different row and channel strides. Position and weight strides must be one.
- Empty batches (`N == 0`) return an empty `[0, 2H]` tensor without launching a kernel; large batches (`N > 65535`) stride across tokens within the 65535 Ascend 1D grid limit using `int64` token offsets to avoid `int32` pointer overflow when `(N - 1) * 2H >= 2^31`.
- Hidden-size padding is masked and the RMS denominator is `H`, not the padded block width. The block must fit the target device's compilation/resource limits.
- Forward inference only; no autograd backward implementation is provided.
- Graph-mode support: not validated by the added tests, which exercise eager execution.

## Origin and Differences

- **Origin**: Existing GLM MTP implementation in `vllm_ascend/models/glm5next/ops/fused_eh_norm.py`.
- **Differences**:
    - Relocated into the shared Triton normalization directory and updated the model import.
    - The existing kernel also accepts absent positions, independent input column strides and a distinct second epsilon. Existing callers retain masked GLM behavior and the original compiler fusion default. HY4 reuses this kernel with positions=None and compiler FP fusion disabled.

## Test Cases

The test imports the operator from its new location and compares NPU results with a CPU fp32 PyTorch `rms_norm` reference, cast to the output dtype.

- Model-shaped cases use the GLM text config defaults `H=4096` and `eps=1e-5`, with single-token decode, mixed zero/nonzero positions, and 17-token prefill batches.
- A separate boundary case uses `H=513` and `eps=1e-6` to exercise masked channels beyond a non-power-of-two hidden size.
- All cases run with fp16, bf16, and fp32, both contiguous rows and separately padded embedding/hidden-state row strides (21 parameter combinations).
- Checks include output shape/dtype/device, zero embedding output at position zero, zero input rows, and preservation of input activations.
- Tolerances follow the existing normalization tests: `(rtol, atol)` is `(2e-3, 2e-2)` for fp16, `(2e-2, 5e-2)` for bf16, and `(1e-4, 1e-4)` for fp32.
- The single HY4 BF16 B32 case additionally exercises no position masking, different epsilons and non-unit column strides through `test_hy4_dfly_dual_rms_concat.py`.
- Additional boundary tests cover empty batches (`N == 0`, returning `[0, 2H]` without launching a kernel) and long-context grid-striding (`N = 65540 > 65535`).
- The JIT key includes input/weight dtypes, hidden width (`H`, `BLOCK`), input column strides (`EMBEDS_COL_STRIDE`, `PREV_COL_STRIDE`), position-mask presence (`HAS_POSITIONS`) and compiler fusion mode (`enable_fp_fusion`). Row strides (`embeds_stride`, `prev_stride`, `out_stride`) and `num_tokens` are marked `do_not_specialize`, and epsilons are runtime floats, so varying batch sizes and strided views trigger zero runtime recompilation.
- These are NPU tests. Syntax/lint validation on a CPU host does not establish kernel correctness; run the following command in a configured Ascend environment.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_eh_norm.py
```
