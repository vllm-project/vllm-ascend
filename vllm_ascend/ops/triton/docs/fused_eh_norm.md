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
  1. The general kernel launches one program per token and pads the hidden size to the next power of two. On A2, large dense GLM MTP batches use the persistent variant described below.
  2. Mask out padded channels and zero the embedding at position zero. Previous hidden states are not position-masked.
  3. Normalize the two inputs independently, using their respective weights and the same epsilon by default; `hidden_eps` can supply a distinct second epsilon.
  4. Store the normalized embedding and hidden state side by side, casting to the embedding dtype.
- **Supported modes**: Ascend NPU inference with Triton-Ascend. GLM defaults retain their existing behavior; HY4 uses the unmasked variant.

### A2 dense prefill

GLM MTP registers `GLM_MTP_EH_NORM` for warmup and passes the same instance as `persistent_kernel` in forward. The model selects a hidden size of 4,096 and a minimum of 4,096 tokens. Warmup checks the scheduler's token budget. Forward checks the actual number of rows. Callers that omit the argument always use the general kernel, even for a matching shape.

For BF16 activations and weights with contiguous activation rows, the persistent kernel keeps both weight vectors in each program across rows. It launches two programs per vector core to overlap the row loads and reductions. Each program processes a disjoint set of rows at a fixed grid stride. The output uses 64-bit row offsets and requires no additional workspace.

This path requires positions, the default shared epsilon and compiler FP fusion. The wrapper keeps the general kernel for Dynamo tracing, other devices, smaller batches, strided activations, different epsilons and the unmasked HY4 caller.

The GLM MTP layer registers the dense kernel during model construction. For eligible A2 configurations the shared JIT warmup registry prepares the aligned INT64 positions used by the runner. The token count is dynamic. Direct calls with INT32 positions or unaligned storage can compile a separate variant on first use.

## Parameters

The first six parameters are required; the keyword-only options have defaults.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `positions` | Input | Position of each token, shape `[N]`; zero masks the embedding. `None` disables masking | int32 / int64 | 1D |
| `inputs_embeds` | Input | Token embeddings, shape `[N, H]` | fp16 / bf16 / fp32 | ND, row/column strides supported |
| `previous_hidden` | Input | Previous hidden states, shape `[N, H]` | Same as embeddings in the tests | ND, row/column strides supported |
| `enorm_w` | Input | Embedding RMSNorm weights, shape `[H]` | Same as embeddings in the tests | 1D |
| `hnorm_w` | Input | Hidden-state RMSNorm weights, shape `[H]` | Same as embeddings in the tests | 1D |
| `eps` | Attribute | Positive finite normalization epsilon | float | Scalar |
| `hidden_eps` | Attribute | Optional second epsilon; defaults to `eps` | float / None | Scalar |
| `enable_fp_fusion` | Attribute | Compiler FP fusion, default True; HY4 passes False to retain its rounding | bool | Scalar |
| `persistent_kernel` | Attribute | Optional model-owned launcher. Defaults to `None` | PersistentEhNormKernel / None | — |
| Return value | Output | Concatenated normalized values, shape `[N, 2H]` | Same as `inputs_embeds` | Contiguous ND |

## Constraints

- All tensor inputs must be on the same NPU. The wrapper checks matching activation shapes; callers ensure compatible weights and devices.
- The test contract uses matching floating-point dtypes and finite values. Mixed floating-point dtypes are not covered.
- The two activation tensors may have different row and channel strides. The wrapper makes strided position and weight vectors contiguous before either launch. Already contiguous vectors are reused.
- Test coverage uses positive `N` and `H`; empty batches are not covered.
- Hidden-size padding is masked and the RMS denominator is `H`, not the padded block width. The block must fit the target device's compilation/resource limits.
- Forward inference only; no autograd backward implementation is provided.
- The tests below exercise eager execution. Separate A2 checks compared NPU graph replay against the general kernel with updated inputs.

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
- Dense BF16 cases exercise 4,095, 4,096 and 4,097 tokens on A2. They compare against both the CPU reference and the general kernel, including masked positions in the first and last rows.
- The general kernel's JIT key includes input and weight dtypes, hidden width, input column strides, position-mask presence and compiler fusion mode. The dense kernel specializes on the full hidden width. Its token count is a runtime scalar with value specialization disabled. Changing the number of tokens within this path reuses the compiled variant for the same pointer types and alignment. Crossing the cutoff can compile the other kernel on first use. The two position dtypes have different signatures.
- These are NPU tests. Syntax/lint validation on a CPU host does not establish kernel correctness; run the following command in a configured Ascend environment.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_eh_norm.py
```
