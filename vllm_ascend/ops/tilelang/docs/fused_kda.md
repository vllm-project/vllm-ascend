# Fused KDA verification on Ascend A5

GLM-5.3-Flash uses its existing merged input projection and F/G gate projections.
For eligible speculative verification steps, one TileLang kernel performs the
four-tap depthwise Q/K/V convolution with SiLU, ReplaySSM verification, and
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
from vllm_ascend.ops.tilelang.megaKda.kda import FusedKDAVerify

verify = FusedKDAVerify(layer)
verify(projected, f_gate, g_gate, metadata, out)
```

For `N = batch * tokens`, `projected` is contiguous BF16 with shape
`[N, 24896]` in the model's Q/K/V, beta, F-input, G-input order. Each expanded
gate and the caller-provided output have shape `[N, 8192]` on the same device.
The metadata is contiguous int32 with shape `[3, batch]`, giving the convolution
page, checkpoint page and accepted prefix length for each request.

The standalone binding supports uniform windows of 1–16 tokens within the
allocated cache capacity. Serving dispatch uses the A5 hardware profile,
ReplaySSM, BF16 activations, 64 heads of width 128, TP=PCP=1 and uniform eager
speculative verification with 1–10 requests and 2–8 tokens per request.
Other steps use the existing model path.
