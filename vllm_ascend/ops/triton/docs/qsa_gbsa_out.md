# GBSA caller-owned output

Pass a contiguous `out` tensor to `generic_block_sparse_attention` to let
`aclnnGenericBlockSparseAttention` write the result directly into a stable
buffer. Without `out`, the wrapper keeps the CANN allocating path.

The caller must provide storage independent of Q, K and V on the query
device with the same shape as Q. The dtype defaults to the query dtype
for unquantized inputs. Quantized inputs require `attention_out_dtype`.
The wrapper returns `(out, softmax_lse)`. The native schema marks
`attention_out` as mutable and returns only the LSE tensor. This tensor
is empty when LSE is disabled.

The direct path requires a build containing
`_C_ascend.npu_generic_block_sparse_attention_out`. Callers supporting
older builds must select the allocating path themselves. The QSA adapter
in the companion runtime change handles this choice.

## Tests

- CPU dispatch and output identity with a mocked native op:
  `pytest tests/ut/ops/test_gbsa_out.py`
- NPU numerical checks and graph replay with a rebuilt extension:
  `pytest tests/e2e/nightly/single_node/ops/singlecard_ops/test_qsa_gbsa_out.py`

The NPU fixture covers TND queries, FP16/BF16, 1/32 tokens, stock and
Union masks, and empty/nonempty selections.
