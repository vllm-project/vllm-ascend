# Overlap the SFA KV Pre-Processing with the q Projection

## Overview

Sparse Flash Attention (SFA) layers pre-process their KV on the way into the
cache. On the native (NoPE) path of GLM-5.3-Flash decode, every layer runs two
strands back to back on the current stream:

* **KV chain** – KV RMSNorm, block quantization of the latent KV, then the
  packed KV concatenation and the cache scatter (all vector work);
* **q chain** – the absorbed q projection after `q_a_layernorm`
  (`q_b_proj` and the transposed q matmul, all cube work).

The two strands only share the fused `qkv_lora` projection upstream. Issued
serially, the cube engine stays idle while the KV chain drains and the vector
engine stays idle while the q projection runs, even though both are on the
critical path of the layer.

`enable_sfa_kv_q_multistream` moves the KV chain to an auxiliary stream so it
runs underneath the q projection instead of in front of it.

## Design

```text
main stream:  qkv_lora -> q_a_layernorm ─┬─ q_b_proj(AIC) -> absorbed q(AIC) ──┬─ rope -> indexer -> attention
                                         │                                     │
aux  stream:                             └─ kv rmsnorm(AIV) -> block quant(AIV) ─> pack + scatter(AIV) ┘
```

Only two synchronization points are added per layer:

1. The main stream records one event after `q_a_layernorm`; the auxiliary
   stream waits on it, so the KV chain starts as soon as its only input exists.
2. The main stream waits on the auxiliary completion event once, right after
   the q projection and before the RoPE step, the indexer, and the attention
   kernels that read the scattered KV cache.

One auxiliary stream is shared by every SFA layer. It is only live inside a
single layer's forward, and the main stream joins it before the next layer
starts, so the layers do not race for it. The stream is created lazily because
a device stream cannot be constructed at import time.

The connector waits (`wait_for_kv_layer_from_connector`,
`layerwise_kv_cache_hook`) stay on the main thread: they block the host, so
relocating them would overlap no device work.

## Enabling

The feature is **disabled by default**. Enable it through `--additional-config`:

```shell
vllm serve <model> \
  --additional-config '{"enable_sfa_kv_q_multistream": true}'
```

## Compatibility and fallback

| Condition | Behaviour |
| --- | --- |
| `enable_sfa_kv_q_multistream = false` (default) | Original single-stream order, unchanged |
| Native SFA pre-processing, PCP disabled | KV chain issued on the auxiliary stream |
| PCP enabled (`prefill_context_parallel_size > 1`) | Single-stream order: the PCP path already overlaps its main KV exchange with the q projection through `defer_wait`, and its cache gather and scatter belong to that same ordering |

The transformation only changes *where* each kernel is issued. Kernel
arguments, dtypes, the KV cache layout and the pack/scatter order are
unchanged, so the bytes written to the cache are identical to the serial path.

## Performance

Measured on GLM-5.3-Flash-W8A8 on Ascend 910C with prefill DP4 / TP4 / EP16 and
decode DP12 / TP4 / EP48:

| Concurrency | Metric | Disabled | Enabled |
| --- | --- | --- | --- |
| 12 | ITL | 37.1 ms | 36.7 ms |
| 12 | TPOT | 14.84 ms | 14.68 ms |
| 24 | ITL | 38 ms | 37.5 ms |
| 24 | TPOT | 15.2 ms | 15 ms |

With the switch enabled, ITL and TPOT improve by approximately 1%.

## Accuracy

Validated on GPQA Diamond at ~89.39 accuracy with the switch enabled, so the
change is accuracy-neutral: the same kernels run with the same arguments on the
same data, only on a different stream, so the numerics are identical to the
serial path.

## Limitations

* The overlap is only profitable while the q projection is longer than the KV
  chain; if a future kernel makes the q projection shorter than the KV chain,
  part of the KV chain becomes exposed again.
* The switch is ignored on PCP ranks by design, because their KV exchange
  already uses the q projection as overlap.
* The shared auxiliary stream is per process, so concurrent attention work on
  the same device has to wait for it to be free, exactly as with the other
  attention-side streams.
