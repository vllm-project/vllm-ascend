# fused_pre_fc_norms_split

## Description

`AscendQwen4ExpMultiTokenPredictor.forward` calls this operator on entry to the
local MTP drafter. The embedding and hidden branches share an epsilon, but
each has its own Gemma RMSNorm weight and reduction width. Both FC projections
consume contiguous matrices. The hidden branch splits the HC streams only
after normalization.

For each row and its corresponding weight vector, compute in FP32 and cast
once on store.

```text
y = (x * rsqrt(sum(x * x) / width + eps)) * (1 + weight)
```

One Triton launch schedules `2 * N` programs. The first half normalizes hidden
rows over all `hc_count * hidden_size` features. The second half normalizes
embedding rows over `hidden_size` features. Each program holds one row.
The two reductions can run independently even for a single token.

The operator targets Triton-Ascend vector execution on Atlas A2, Atlas A3
and 950PR/950DT products.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `inputs_embeds` | Input | Token embeddings `[N, H_EMB]` | FP16, BF16 or FP32 | ND, unit feature stride |
| `hidden_states` | Input | Multi-stream hidden states `[N, H_HID]` | FP16, BF16 or FP32 | ND, unit feature stride |
| `emb_weight` | Input | Raw embedding scales `[H_EMB]` | Embedding dtype | Contiguous 1D |
| `hid_weight` | Input | Raw hidden scales `[H_HID]` | Hidden dtype | Contiguous 1D |
| `eps` | Attribute | Shared positive RMS epsilon | float | Scalar |
| `emb_out` | Output | Normalized embeddings `[N, H_EMB]` | Embedding dtype | Contiguous ND |
| `hid_out` | Output | Normalized hidden states `[N, H_HID]` | Hidden dtype | Contiguous ND |

## Constraints

- Both matrices have the same token count and positive feature widths. Their
  row strides may differ. Put all four tensors on the same NPU.
- The operator leaves all inputs unchanged. Empty batches return two empty
  tensors without launching a kernel. Inference only.
- Widths specialize the kernel. The token count comes from the grid.
  Each row must fit the device's compilation and buffer limits.
- Warm up the kernel before ACL graph capture. Replay uses fixed shapes and
  addresses. Operator replay tests do not establish model-level performance.

## Origin and Differences

Adapted from the split variant in `vllm/kernels/triton/fused_pre_fc_norms.py`
([vLLM #67725](https://github.com/vllm-project/vllm/pull/67725)).
The Ascend vector kernel uses exact feature widths and separate programs for
the two branches. This avoids padding 2560 and 10240 to 4096 and 16384.
The CUDA PDL hooks and warp-count heuristic do not apply to Ascend.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_pre_fc_norms.py
```

The eager tests compare both outputs with a CPU FP32 reference for FP16,
BF16 and FP32. They cover 1, 7 and 129 tokens at widths 2560 and 10240,
unaligned widths 513 and 1026, independent row strides, small and zero
inputs, read-only inputs and empty batches. The BF16 graph test changes
both inputs on each replay and compares with two native Ascend Gemma
RMSNorm calls. Each comparison checks every element against the combined
relative and absolute tolerances and enforces the maximum error from the
[operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md).
