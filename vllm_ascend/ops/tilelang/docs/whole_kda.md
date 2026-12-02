# WholeKDA verification on Ascend 950

`WholeKDA` verifies a uniform window of 1–16 BF16 tokens per request in one
device launch. The kernel runs the merged input projection, two gate projections,
four-tap Q/K/V convolution, ReplaySSM recurrence, gated RMSNorm and output
projection. It updates convolution history and writes correction and key/gate
records. The FP32 checkpoint is read-only.

## Calling the operator

```python
from vllm_ascend.ops.tilelang.megaKda.kda import WholeKDA

verify = WholeKDA(layer)
workspace = verify.allocate(hidden_states)
output = verify(hidden_states, metadata, workspace)
```

The binding takes an unsharded layer with hidden size 4096, 64 heads of width
128, and separate convolution, checkpoint, correction and key/gate cache tensors.
Bind the weights and cache storage before capturing an NPU graph.

| Input | Contract |
| --- | --- |
| `hidden_states` | Contiguous BF16 tensor of shape `[B * T, 4096]` on the bound device, with request-major token order. |
| `metadata` | Contiguous int32 tensor of shape `[3, B]` on the same device. The rows give the convolution page ID, checkpoint page ID and accepted prefix length for each request. |
| `workspace` | Optional scratch tensors returned by `allocate`. The returned output aliases a workspace buffer, so use separate buffers for concurrent calls. |

The binding infers `T` from the number of input rows and requests. Each
request uses the same `T`, and the bound caches must have sufficient capacity.
Supply valid page IDs and accepted lengths for the available convolution history.
Correction and key/gate records are written on the checkpoint page.

The projection and recurrent stages specialize for the verification length.
At small batch sizes, the recurrent stage can compute just the two within-head
checkpoint products and transfer several convolution-history rows per DMA.
For 9–11 tokens and 2–10 requests, the SIMD recurrence also groups those
transfers when the cache has padding between consecutive history rows.
For 7–10 six-token requests on Atlas 850E, two Cube cores produce the F and G
gates while the other cores handle the Q/K/V projection.
The operator is called explicitly and uses the cache interface above.

## Validation

```sh
pytest -q tests/ut/ops/test_tilelang_kda*.py
pytest -qs tests/e2e/pull_request/one_card/test_tilelang_a5.py -k whole_kda
```

The hardware test compares the result, intermediate activations and cache writes
with an unfused reference. It uses distinct convolution and checkpoint pages
and checks that unused record slots and the checkpoint are preserved.
The [PR measurements](https://github.com/vllm-project/vllm-ascend/pull/22370)
include the input and output projections in the measured single-layer latency.
