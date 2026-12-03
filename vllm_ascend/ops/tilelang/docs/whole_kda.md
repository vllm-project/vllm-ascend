# WholeKDA verification on Ascend 950

`WholeKDA` verifies a uniform window of 1–16 BF16 tokens per request with three
ordered launches on the current stream.

1. The merged Q/K/V and gate-input projection writes the projected activations.
2. The fused TileLang KDA stage runs the F/G gate projections, four-tap Q/K/V
   convolution, ReplaySSM recurrence and gated RMSNorm.
3. The output projection reads the normalized activations.

The fused middle updates convolution history and writes correction and key/gate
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
For 7–10 six-token requests on Atlas 850E, the fused middle distributes the F/G
gate projections across Cube cores and stages checkpoints in its recurrent loop.
The standalone input projection uses a schedule tuned for the same shapes.

## Projection backends and graph replay

TileLang GEMMs are the default for the two standalone projections. Set
`WholeKDA(layer, vendor_gemm=True)` to use the platform BF16 GEMMs for both.
`SplitWholeKDA` is an alias for `WholeKDA`.

Compile the chosen verify shape once outside capture. Capture with a fixed
workspace, input tensor and metadata tensor. To replay with new values, copy
inputs and metadata into those tensors in stream order before replay. The
returned view refers to the same output buffer on every replay.

GLM5Next uses its ordinary parallel linear layers around the KDA custom op
when PCP and projection-specific TP are disabled. The piecewise graph path
gives KDA an output buffer with a stable address for the following piece.
Variable-length prefill uses chunked KDA and ordinary
decode uses recurrent KDA. The 1–16 token window limit above applies to the
standalone verification operator.

## Validation

```sh
pytest -q tests/ut/ops/test_tilelang_kda*.py
pytest -qs tests/e2e/pull_request/one_card/test_tilelang_a5.py -k whole_kda
```

The hardware test compares the result, intermediate activations and cache writes
with an unfused reference. It uses distinct convolution and checkpoint pages
and checks that unused record slots and the checkpoint are preserved in eager
execution and NPU graph replay.
The [PR measurements](https://github.com/vllm-project/vllm-ascend/pull/22370)
include the input and output projections in the measured single-layer latency.
