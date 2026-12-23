# Layerwise KV Cache Offloading Design

Layerwise offload reduces the NPU memory needed for long prompts by reusing
a small set of KV buffers across Prefill layers. In a disaggregated deployment,
`AscendStoreConnector` loads and saves the prefix while `MooncakeConnectorV2`
pushes each layer to Decode. Ordinary SFA Decode keeps the active KV cache on
the NPU. [HiSparse](../../user_guide/feature_guide/hisparse.md) manages its own Host pool.

For installation and configuration, see
[Layerwise KV Cache Offloading Guide](../../user_guide/feature_guide/layerwise_kv_cache_offloading.md).

## Layerwise Prefill Offload

![Prefill layers rotate through reusable NPU buffers while transfer overlaps compute](../../assets/layerwise_kv_offload_concept.png)

*Layerwise Prefill Offload. Source [RFC #48203](https://github.com/vllm-project/vllm/issues/48203).*

## Buffer planning

Layerwise Prefill Offload maps many logical cache-bearing layers onto fewer
physical NPU buffers. Some layers can keep dedicated buffers; the remaining
compatible layers share a reusable buffer pool.

For a uniform cache layout:

```text
N = number of cache-bearing layers
I = number of independent layers
R = N - I
B = configured shared-buffer count

physical buffers = I + min(B, R)

main-KV NPU footprint ratio ~= physical buffers / N
```

The footprint ratio assumes a uniform cache layout with equal-size layer
buffers. It describes only main-KV storage and does not include the indexer or
other fixed NPU allocations.

Reusable layers are assigned to the shared buffers in round-robin order.
Compatible KV entries participate in buffer rotation according to the model's
reuse policy. Dedicated layers and MTP draft caches keep resident buffers.
Indexer cache reuse depends on the model's cache layout.

Before tensor descriptors are merged, the planner validates cache
specifications, tensor sizes, and optional indexer layouts. An incompatible
layout fails initialization instead of sharing incorrectly sized storage.

## Execution pipeline

The worker can queue a prefetch while an earlier layer is computing.
Queuing the request does not write to the shared slot. For each layer, the
worker follows these steps.

1. Wait for the previous layer's Store save and PD transfer to finish using the slot.
2. Load the cached prefix into the slot if needed.
3. Run attention and update KV.
4. Start the Store save and PD transfer. Both must finish before the next writer reuses the slot.

Multiple physical buffers let transfer and computation overlap. Prefill has
enough per-layer computation to hide much of the load and save latency, which
is why full-layer transfer is suitable for this stage.

## Reuse invariant

A physical buffer cannot be reused until every consumer of its previous
contents has finished. The Store save and outstanding PD transfer must
complete before reuse. In `MultiConnector`, the layerwise PD connector signals
when the transfer has finished so AscendStore can safely reuse the buffer.

The implementation tracks completion by physical storage slot rather than only
by logical layer name. This matters because several logical layers can refer to
the same NPU address.
