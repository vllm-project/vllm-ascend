# fused_pre_fc_norms_split

## Description

- **Location**: `vllm_ascend/ops/triton/linearnorm/fused_pre_fc_norms.py`.
- **Function**: Fuse the two pre-FC Gemma RMS normalizations of the Qwen4Exp MTP drafter into one Triton launch, producing the two contiguous inputs of the drafter's separate `fc_embedding` and `fc_hidden` GEMMs.
- **Formula** (per token `i`, with reductions and arithmetic in fp32):

  ```text
  e_norm[i] = embeds[i] * rsqrt(mean(embeds[i]^2) + eps) * (1 + emb_w)
  h_norm[i] = hidden[i] * rsqrt(mean(hidden[i]^2) + eps) * (1 + hid_w)
  ```

  `embeds` has width `H_EMB` (the token embedding, `hidden_size`) and `hidden` has width `H_HID` (`hc_count * hidden_size`, the multi-stream backbone hidden state). Both norms share the drafter's `rms_norm_eps`.
- **Algorithm flow** (processed row by row, independently):
  1. Launch one Triton program per token, with two blocks padded to the next power of two of `H_EMB` and `H_HID`.
  2. Mask out padded channels of both widths. The RMS denominator is the true width (`H_EMB` / `H_HID`), not the padded block width.
  3. Normalize each input with its own weight using Gemma semantics (scale by `1 + weight`, fp32 accumulation, fp32 multiply before the cast back to the input dtype).
  4. Store the normalized embedding and hidden state into two separate contiguous output tensors.
- **Supported modes**: Ascend NPU inference with Triton-Ascend. Called by `AscendQwen4ExpMultiTokenPredictor.forward` when the local drafter entry runs (no transported intermediates).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `inputs_embeds` | Input | Token embeddings, shape `[N, H_EMB]` | fp16 / bf16 / fp32 | ND, row strides supported, unit channel stride |
| `hidden_states` | Input | Multi-stream hidden states, shape `[N, H_HID]` | fp16 / bf16 / fp32 | ND, row strides supported, unit channel stride |
| `emb_weight` | Input | Embedding norm weight, shape `[H_EMB]` (used as `1 + emb_weight`) | Same as activations | Contiguous 1D |
| `hid_weight` | Input | Hidden norm weight, shape `[H_HID]` (used as `1 + hid_weight`) | Same as activations | Contiguous 1D |
| `eps` | Attribute | Normalization epsilon shared by both norms | float | Scalar |
| Return value | Output | `(emb_out [N, H_EMB], hid_out [N, H_HID])` | Same as the respective inputs | Contiguous ND |

## Constraints

- All tensor inputs must be on the same NPU. The wrapper asserts 2-D unit-channel-stride activations and contiguous weights; callers ensure compatible devices.
- Both activations use the same floating-point dtype family in the covered call path; mixed dtypes produce each output in its own input's dtype.
- Test coverage uses positive `N`; empty batches are not covered.
- Hidden-size padding is masked and the RMS denominator is the true width. The larger block must fit the target device's compilation/resource limits (`H_HID` is `hc_count * hidden_size`, e.g. 10240 for Qwen4Exp).
- Forward inference only; no autograd backward implementation is provided.
- Graph-mode support: the launch is captured into ACL graphs like the surrounding drafter code; replay parity is validated end-to-end, not by the operator tests, which exercise eager execution.

## Origin and Differences

- **Origin**: Upstream vLLM `fused_pre_fc_norms_split` in `vllm/kernels/triton/fused_pre_fc_norms.py` (vllm-project/vllm#67725), which fused the two pre-FC Gemma RMSNorm calls of the NVIDIA Qwen4Exp MTP drafter into one launch.
- **Differences**:
    - The Ascend port drops the CUDA programmatic dependent launch (PDL) hooks (`tl.extra.cuda.gdc_wait` / `gdc_launch_dependents`) and the `launch_pdl` flag, which do not apply to NPU launches.
    - The padded blocks are computed host-side and passed as `BLOCK_EMB` / `BLOCK_HID` kernel arguments instead of in-kernel `constexpr` assignments, matching the other kernels in the `linearnorm` directory.
    - The upstream `num_warps` heuristic (a CUDA warp-count tuning for wide rows) is not applied; the launch uses the backend default like `fused_eh_norm`.
    - Only the split (two-width) variant is ported; the upstream same-width concat variant `fused_pre_fc_norms` serves the Qwen3.5 drafter, which is outside this operator's call path.

## Test Cases

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_pre_fc_norms.py` compares NPU results with a CPU fp32 PyTorch Gemma RMSNorm reference (`x * rsqrt(mean(x^2) + eps) * (1 + w)`).

- Model-shaped cases use the Qwen4Exp drafter widths `H_EMB = 2560`, `H_HID = 4 * 2560` with single-token decode, a 7-token batch and a 17-token prefill batch.
- A tail case (`H_EMB = 513`, `H_HID = 2 * 513`) exercises non-power-of-two widths and the masked denominator.
- A strided hidden input (row-strided backing view) detects accidental reliance on contiguity, and the inputs are checked unchanged after the launch.
