# Step5 INT8 region selection on A3

On A3, Step5 quantizes Indexer queries and completed region summaries to
INT8 and scores regions with existing NPU operations. GBSA consumes the
selected region IDs. A5 uses FP8 queries and summaries with the fused Indexer.

## Quantization contract

Queries are quantized after the existing norm/RoPE output has been rounded
to the input dtype. A query is one 256-element vector per token/head.
Summaries retain the existing FP32 aggregation followed by BF16 rounding;
each completed region supplies one 256-element vector. K/Z and the open
region ring retain their existing dtypes.

For each finite vector `x`, use the DeepSeek V4 DynamicQuant arithmetic
order with a bounded maximum for FP16 scale storage:

```text
amax = max(abs(float32(x)))
bounded = clamp(amax, 127.0 * 2**-24, 127.0 * 65504.0)
factor = 127.0 / bounded
q = round_to_nearest_even(clamp(float32(x) * factor, -127, 127))
stored_scale = float16(bounded * (1.0 / 127.0)) if amax > 0 else 0
```

Both integers and stored scale are zero for an all-zero vector. Integer
rounding uses the FP32 multiplier before the scale is stored. This is
different from the V4.1 query helper that rounds its scale before division.
The lower bound keeps the reciprocal finite and the smallest positive
scale at the FP16 subnormal value `2**-24`. The upper bound keeps the stored
scale finite. Both bounds apply before computing the INT8 codes so the codes
and scales use the same range. Very small values can still round to zero,
and large values can saturate at ±127. Either can change region rankings.
The bounds apply to the quantizer input after normalization or aggregation.
INT8 is a new quantization scheme, not a bit-equivalent encoding of FP8.

`quantize_step5_indexer_query(query)` accepts BF16/FP16
`[tokens, heads, 256]` and returns INT8 values and FP16 `[tokens, heads]`
scales. It writes groups of 16 scale entries so each program owns a full
32-byte store block, with allocation padding for the final group.

`fused_indexer_qkz_norm_rope(..., q_output_dtype=...)` keeps its default FP8
output for existing callers. The A3 model requests the input dtype then
calls the INT8 quantizer. The positive query scale is multiplied into the
existing FP32 signed head weight, outside ReLU. No negative head weight is
folded into the query tensor.

## Managed summary pages

The three public summary-update wrappers gain a keyword-only
`mean_scale=None` argument. FP8 callers keep uint8 storage and no scale.
INT8 callers supply INT8 `mean [P,S,256]` and FP16 `mean_scale [P,S,1]`.

Each managed cache row uses 288 bytes: 256 INT8 values followed by a full
32-byte scale block. Only the first FP16 scale entry is meaningful; the
writer clears the remaining scale padding. Separate programs never share a
scale store block. Both views alias the same KV allocation, including the
physical page ID, prefix-cache lifetime, copy/transfer and recycling.

For 128 tokens per page and 8 tokens per region, a summary page grows from
4096 to 4608 bytes. The summary layer's `get_kv_cache_config` retains the
upstream manager and sets the A3 row width before the worker plans the
allocation. Main attention KV and ring geometry are unchanged.
The data and scale views must not be repacked independently after binding.

## Decomposed Indexer

`indexer_score_topk(..., summary_scale=...)` dispatches INT8 inputs to:

1. Device-side request ownership, causal bounds and paged summary gather.
2. `torch_npu.npu_quant_matmul`, INT8 inputs and INT32 output.
3. FP32 conversion, ReLU per head, signed scaled weight and head reduction,
   then the positive region scale.
4. Causal masking, bounded TopK merging and ascending logical-ID output.

The [NPU API contract](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_quant_matmul.md)
documents A3 INT32 output and raw INT8 matrix products when bias is absent;
the required API scale argument does not dequantize that output. Actual
runtime support must still be checked against the installed stack.

With positive query and summary scales, the score formula is
`sum_h((weight_h * query_scale_h) * relu(int32_dot_h)) * summary_scale`.
This preserves the intended signed-weight/ReLU ordering. FP32 multiplication
and reduction order can differ from the original fused implementation.

Working tiles are at most 32 queries by 4096 regions. All tiles in one
call reuse the token indices, region offsets and unit matmul scale.
For a single prefill request, each query tile gathers one key matrix
and one set of scales per region tile. The matmul combines the query
and head dimensions. Each query still has its own causal mask, so a
region that closes during prefill is visible only to later queries.
Multiple requests retain separate page mappings.

The output remains INT32 `[groups * tokens, topk]`, with ascending logical
region IDs and `-1` tail padding. A token's current region is excluded.
Equal scores select the smaller logical ID, without perturbing scores by
an epsilon. Visible unmapped regions retain the existing zero-score rule.

Eager decode and MTP verification use host sequence length upper bounds
to limit the scan. This includes decode rows in mixed prefill/decode
batches under `FULL_DECODE_ONLY`. Captured graphs retain a static bound
and device-side masking so later replays can see longer histories.

## Validation

The CPU regression in `tests/ut/models/test_step5_kv_cache_binding.py` checks
the worker's layer configuration, allocation and binding for A3 and A5.

The single-card tests compare in-range quantization with CANN DynamicQuant
and check extreme rows against explicit codes and scales. The two-token
verify test captures norm/RoPE, query quantization, a summary write, TopK
and GBSA. It compares A/B/A graph replays with eager execution as the
winning region changes. Run on A3 with GBSA available.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_step5_int8_quantization.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_step5_indexer_int8.py
```
