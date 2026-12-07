# Fused KDA on Ascend A5

GLM-5.3-Flash uses its existing merged input projection and F/G gate projections.
For eligible steps, one TileLang kernel performs the four-tap depthwise Q/K/V
convolution with SiLU, the KDA recurrence and
sigmoid-gated RMSNorm. The existing output projection consumes the normalized
BF16 activations.

The kernel reads Q/K/V and raw beta directly from the merged projection buffer.
It reads the two expanded gates from the model. It normalizes Q/K, computes the
decay and beta gates, reads the FP32 checkpoint, updates convolution history,
and writes the speculative correction and key/gate records. Serving also writes
the decay and normalized-key caches for commit. The checkpoint stays read-only
during verification.

## Calling the kernel

```python
from vllm_ascend.ops.tilelang.fused_kda import FusedKDAVerify

verify = FusedKDAVerify(layer)
verify(projected, f_gate, g_gate, metadata, out)
```

For `N = batch * tokens`, `projected` is contiguous BF16 with shape
`[N, 24896]` in the model's Q/K/V, beta, F-input, G-input order. Each expanded
gate and the caller-provided output have shape `[N, 8192]` on the same device.
The metadata is contiguous int32 with shape `[3, batch]`, giving the convolution
page, checkpoint page and accepted prefix length for each request.

The standalone binding supports uniform windows of 1–16 tokens within the
allocated cache capacity. Serving uses the A5 hardware profile, BF16
activations, a BF16 convolution cache, an FP32 VK checkpoint and GLM ReplaySSM.
It requires 64 heads of width 128, TP=PCP=1 and no LoRA or projection TP.

## Prefill, decode and ACL Graph

Uniform eager verification with 1–10 requests and 2–8 tokens per request
selects the tuned TileLang schedule automatically. To also use TileLang for
prefill, ordinary decode, mixed batches and ACL Graph, add this option to
the existing GLM-5.3-Flash ReplaySSM launch configuration:

```shell
--additional-config '{"enable_tilelang_kda_sequences": true}'
```

Use the engine's graph-enabled compilation configuration for capture and
replay. The sequence option is disabled by default because long prefill can
take longer than the native chunked KDA path.

During prefill the kernel initializes fresh requests from zero and resumes
chunked prompts from their convolution and recurrent pages. Prefill and
ordinary decode write the final FP32 checkpoint. Speculative verification
writes request-ordered records for the existing commit step. The metadata
builder updates request lengths, page IDs and accepted-token counts before
each replay. Padding produces zero activations and leaves cache pages untouched.

Eligible KDA layers advertise full-graph support for the BF16/FP32 cache
layout. The engine determines the graph mode for the whole model. Fixed
uniform verification graphs can use a specialized schedule. Other supported
shapes use the packed request table and a variable-length TileLang kernel.
