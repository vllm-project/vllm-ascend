# Packed FP8 QSFA for GLM-5.3-Flash prefill

The kernel gathers the causal KeyPool candidates for each query and computes
`softmax(scale * Q @ K.T) @ V`. The dequantized NoPE KV vector supplies both
`K` and `V`. Each row belongs to the first request whose cumulative query
end exceeds the row index. The request's KV length and query end determine the
causal extent for that row.

## Inputs and output

| Tensor | Shape | Dtype |
| --- | --- | --- |
| Query | `[query_rows, 64, 512]` | BF16 |
| Packed KV pages | `[pages, 128, 1, 528]` | FP8 E4M3FN |
| KeyPool candidate indices | `[query_rows, 1, 2051]` | INT32 |
| Request page table | `[requests, pages_per_request]` | INT32 |
| Cumulative query ends and KV lengths | `[requests]` each | INT32 |
| Attention output | `[query_rows, 64, 512]` | BF16 |

Each packed slot has 512 FP8 values followed by four FP32 scale values.
The candidate columns comprise up to 2048 entries from complete KeyPool
groups and up to three entries from the final incomplete group.

## Execution

Each Cube core and its paired Vector cores process query rows across
successive waves. The launcher caps the grid at the device's reported Cube
core count, with a 28-core fallback when the count is unavailable.
The Vector cores resolve logical indices through the request page table,
unpack and dequantize KV, and maintain online softmax state across candidate
tiles. The Cube core computes QK and PV. Buffered KV, scores, and
probabilities let the two stages overlap. The page table cache holds up to
2048 entries on each Vector core, with direct page-table lookup for longer
histories.

Query rows, request counts, page-table width, and the candidate row stride
are runtime dimensions. The attention scale is the warmup specialization key.

## Integration

Enable the optional kernel with
`--additional-config='{"ascend_fusion_config":{"fusion_ops_tilelang_qsfa":true}}'`
on an eager Ascend 950 KV producer with PCP greater than 1 and TP, DP, and
DCP equal to 1. Ascend TileLang must be installed. Eligible steps contain
only PCP-sharded prefill queries. The native operator handles decode, mixed
batches, unsupported layouts, and single-query steps with short KV histories.
