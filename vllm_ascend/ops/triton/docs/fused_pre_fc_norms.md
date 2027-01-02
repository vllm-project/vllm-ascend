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

The wrapper selects one of two schedules for a single Triton launch.

- **Split rows.** The two halves of the grid cover the hidden and embedding
  branches independently. Each program handles one row for small batches.
  The launcher caps each half at 32,767 programs to respect the A2/A3
  launch limit. Only capped launches loop over additional rows.
- **Persistent rows.** For contiguous BF16 inputs and BF16 weights at widths
  2560 and 10240, switch when `N >= 4 * num_vector_cores`. Each vector core
  computes `1 + weight` once in FP32 per branch and reuses that scale
  across its rows. It processes one hidden row at a time and four embedding
  rows per tile, with a separate reduction per row. Up to three remaining
  embedding rows are handled individually.

This threshold gives each vector core at least one full embedding tile.
On the tested 40-vector-core A3, the split schedule handles up to 159
tokens and the persistent schedule starts at 160. All other layouts and
dtypes use the split schedule.

The operator targets Triton-Ascend vector execution on Atlas A2, Atlas A3
and 950PR/950DT products.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `inputs_embeds` | Input | Token embeddings `[N, H_EMB]` | FP16, BF16 or FP32 | ND, unit feature stride |
| `hidden_states` | Input | Multi-stream hidden states `[N, H_HID]` | FP16, BF16 or FP32 | ND, unit feature stride |
| `emb_weight` | Input | Raw embedding scales `[H_EMB]` | Embedding dtype | Contiguous 1D |
| `hid_weight` | Input | Raw hidden scales `[H_HID]` | Hidden dtype | Contiguous 1D |
| `eps` | Attribute | Shared finite positive RMS epsilon | float | Scalar |
| `emb_out` | Output | Normalized embeddings `[N, H_EMB]` | Embedding dtype | Contiguous ND |
| `hid_out` | Output | Normalized hidden states `[N, H_HID]` | Hidden dtype | Contiguous ND |

## Constraints

- Both matrices have the same token count and positive feature widths. Their
  row strides may differ. Put all four tensors on the same NPU.
- Each weight must match its own input dtype. The wrapper rejects unsupported
  input dtypes, mismatched weights and invalid epsilon values before launch.
- The operator leaves all inputs unchanged. Empty batches return two empty
  tensors without launching a kernel. Inference only.
- Both schedules receive the token count as a non-specializing runtime
  scalar. The wrapper selects wide indexing when required by either input
  layout or either contiguous output. Feature widths, capped launches and
  wide indexing can select different compiled variants.
- Each row must fit the device's compilation and buffer limits. Warm up
  each required variant before ACL graph capture. Replay uses fixed shapes
  and addresses. Operator replay tests do not establish model-level performance.

## Origin and Differences

Adapted from the split variant in `vllm/kernels/triton/fused_pre_fc_norms.py`
([vLLM #67725](https://github.com/vllm-project/vllm/pull/67725)).
Both Ascend schedules use exact feature widths. This avoids padding 2560
and 10240 to 4096 and 16384.
The CUDA PDL hooks and warp-count heuristic do not apply to Ascend.

On A5, the native Gemma RMSNorm adapter computes `1 + weight` in the weight
dtype before calling `npu_rms_norm`. Both fused schedules convert the weight
to FP32 first. For a BF16 weight of `1/256`, the native scale rounds to
`1.0` while the fused scale remains `1.00390625`. This can change the final
BF16 output even when the two reductions agree.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_pre_fc_norms.py
```

The eager tests compare both outputs with a CPU FP32 reference for FP16,
BF16 and FP32. They cover 1, 7, 129, 163 and 321 tokens at widths 2560 and 10240,
unaligned widths 513 and 1026, independent row strides, small and zero
inputs, read-only inputs and empty batches. Additional tests cover capped
launches, wide indexing, invalid dtypes and invalid epsilon values.
The BF16 graph test covers 8 tokens, 159 through 161 tokens around the
40-core schedule switch and 320 through 323 tokens for all tile remainders.
It changes both inputs on each replay and compares with two native Ascend Gemma
RMSNorm calls. Each comparison checks every element against the combined
relative and absolute tolerances and enforces the maximum error from the
[operator quality bar](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md).

The dispatch test uses mock launchers with 32 and 40 vector cores to check
the switch at `4 * num_vector_cores` and the fallback when either input has
row padding. On A5, a BF16 case uses alternating `[1, 2]` rows and weights of
`1/256` just below and at the switch. It checks both outputs against the
native adapter and the CPU FP32 reference with the same BF16 tolerances.
