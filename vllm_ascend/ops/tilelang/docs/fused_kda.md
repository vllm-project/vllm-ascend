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

## Decode and ACL Graph

Uniform eager verification uses TileLang for 1–10 requests with 2–8 tokens
per request. MTP5 and MTP7 verify 6 and 8 positions per request and support
up to 100 requests. To enable ordinary decode and decode graph replay on
eligible layers, add the following option to the GLM-5.3-Flash ReplaySSM
launch configuration.

```shell
--additional-config '{"enable_tilelang_kda_sequences": true}'
```

The option defaults to false. The engine uses native KDA for a batch containing
any prefill request, including chunked or resumed prefill. Eligible decode
batches can use ACL Graph replay with the engine's uniform decode graph mode.

Ordinary decode updates the FP32 checkpoint. Speculative verification writes
request-ordered records for the commit step. Each replay reads the current
request lengths, cache page IDs and accepted-token counts. For MTP5 and MTP7
with 11–100 requests, capture reuses one compiled uniform verifier per window
and cache layout across batch sizes. Padded rows produce zero activations and
leave cache pages untouched.

### A5 decode measurements

The chart compares native KDA, the previous TileLang schedule at `766aae8`,
and the wide-batch schedule on one Ascend 950DT 9581. Each point measures
post-projection KDA for a single layer using a checkpoint from a 131,072-token
synthetic prefix. Each request accepts one token. The plotted value is the
median of 21 interleaved device-event samples per implementation, with eight
verification calls per graph replay.

![MTP5 and MTP7 decode latency across batch sizes 1 to 100](decode_128k_a5.png)
