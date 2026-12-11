# HY4 DFly primitives

## Description

- **Function**: Prepare draft C8 rows and compute draft-only normalization,
  residual fusion and sparse MLA. Production callers are
  `models/hy_v4_flash/dfly.py` and the DFly speculator's metadata preparation.
- **Formula**: `RMS(x,w) = x / sqrt(mean(x²)+eps) * w`;
  `dual_rms_concat(a,b) = concat(RMS(a,wa), RMS(b,wb))`;
  `gated_residual(a,b,g) = a + sigmoid(g) * b`. AddRMSNorm first rounds
  `hidden + residual` to the input dtype, then normalizes that rounded value.
- **Algorithm flow**: Compact nonnegative candidate IDs in stable order; gather
  packed history once per request when shared causal history is enabled; append
  temporary query KV; run native C8 sparse attention or the FP32 tensor reference.
  Each normalization program handles one token row; gate programs cover flat tiles.
- **Supported modes**: Native C8/MXFP8 calls target 950PR/950DT. A2/A3 execution
  is not qualified. This split contains no hardware measurements, including A5.

## Parameters

| Wrapper | Input / attributes | Output | Dtype / layout |
| --- | --- | --- | --- |
| `compact_draft_c8_rows` | `rows[B,K,656]`, selected IDs `[B,Q,K]` or `[B,K]`, `share_history` | packed rows, local indices, nonzero lengths, active mask | uint8 packed rows; integer IDs; contiguous outputs |
| `dual_rms_concat` | two `[T,H]` inputs, their norm weights and epsilons | `[T,2H]` | BF16; input row/column strides supported |
| `gated_residual` | anchor and branch `[T,H]`, gate `[H]` | `[T,H]` | BF16; new output storage |
| `rounded_add_rms_norm` | hidden, residual `[T,H]`, norm | normalized and updated residual | BF16; new output storage |
| `gather_paged_field` | packed cache, block table, positions, page size, byte interval | selected field rows | uint8; aligned 32-bit loads |
| `draft_c8_attention` | query `[B*Q,heads,576]`, packed rows, selected IDs, sink, scale | absorbed context | BF16 query/output, uint8 KV; CANN native call |
| `draft_swiglu_quant` | `[T,2I]` gate/up result, scale algorithm | quantized activation and scales | BF16 to MXFP8; CANN native call |

## Constraints

- Packed C8 uses 512 FP8 E4M3 latent bytes, 128 BF16 RoPE bytes and 16 FP32
  scale bytes. The public HiSparse packer is reused without modifying it.
- `share_history=True` requires a shared prefix followed by a causal query tail;
  the final query contains the union of candidate rows. Invalid IDs are negative.
- Empty candidate sets use a dummy row of length one and an inactive mask;
  inactive attention output is zeroed. Lengths and padding remain device tensors.
- Gather offsets and row width must be four-byte aligned. The draft wrapper
  checks dtype, strides, shape and device before selecting the Triton gather.
- Draft attention chunks batch into groups of at most eight, preserving the
  parent implementation's temporary allocation bound at wider graph buckets.
- Triton wrappers allocate fresh outputs and do not mutate target KV or draft
  residual inputs. The model uses a separate ACLGraph pool for draft outputs.
- JIT specialization follows row widths, strides, dtype, query count and causal
  sharing mode. No new startup warmup registry is introduced; required variants
  still need real capture/replay testing before this split is marked ready.

## Origin and differences

These are the existing draft kernels from HY4 PR #24524 at
`a006d90aaf4895c44d41609d31c1710e2959164a`. Small paged-reader and tensor-reference
helpers formerly obtained from the target backend are local to the draft runtime
so this PR can target main without importing the full model adapter. Kernel bodies
are preserved; this split makes no new performance claim. It does not override a
public vLLM kernel or change setup, target attention or shared HiSparse code.

## Test cases

CPU draft-attention tests compare against an independent dense causal reference
and assert target cache immutability. Interpreter tests cover strided metadata,
B1/B3/B9/B33, padding, all-invalid candidates and shared causal compaction.
NPU cases use six-token draft blocks, 1024 recalled candidates and B1/B8/B16,
with stable-order compaction and rounded residual/RMS reference checks:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy_v4_flash_dfly.py
```

The NPU tests have not been executed for this split. Model accuracy, performance,
CANN sparse attention and ACLGraph replay must be validated with real weights.

## Example

```python
from vllm_ascend.ops.triton.hy_v4_flash.dfly import compact_draft_c8_rows

# rows: uint8 [B, K, 656]; selected: integer [B, Q, K]
packed, indices, lengths, active = compact_draft_c8_rows(rows, selected)
```
