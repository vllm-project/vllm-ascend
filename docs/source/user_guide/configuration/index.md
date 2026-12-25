# Configuration Guide

This section provides a detailed configuration guide of vLLM Ascend.

See [NPU Device Selection](device_selection.md) for `--device-ids`, its
interaction with `ASCEND_RT_VISIBLE_DEVICES`, and DP, PD, and Ray examples.

## Extensible KV cache

On Ascend A3 and A5, pass `--enable-extensible-kv-cache` to size the KV cache after warmup and ACLGraph capture. In offline inference, set `enable_extensible_kv_cache=True` in `LLM`. Ascend reserves virtual addresses before capture and maps HBM for the final block count without moving the cache. Level-1 sleep releases those pages and wake-up maps them again.

The feature is off by default. With the feature enabled, the default `--gpu-memory-utilization` changes from `0.92` to `1.0`. This value caps the memory budget. The worker still reserves space for measured activation peaks and allocator growth. Set a lower limit if another process will need HBM later.

Use a standard worker with Triton and device-resident caches. The worker supports block-interleaved caches such as dense GQA and unpadded contiguous components such as MLA, SFA and indexer keys and scales. Each contiguous component grows independently at a fixed address.

The device and CANN runtime determine the maximum size of a single virtual address reservation, including alignment padding. On A3, keep each reservation within 128 GiB. On A5 (Ascend950DT), a single reservation can exceed 128 GiB. Physical capacity still depends on free HBM after warmup.

For tensor, pipeline and MoE data parallelism, ranks that run in lockstep use the smallest block budget measured across the group. Independent data-parallel replicas can have different capacities.

For same-host prefill/decode disaggregation over Ascend Direct, use the same connector on both instances. For pull, use `MooncakeConnectorV2` or `MooncakePullConnector`. For push, use `MooncakePushConnector` with the layerwise proxy and leave `layerwise_num_shared_buffers` unset. The connector registers the cache after sizing and registers it again on wake-up. Leave headroom for any additional connector buffers allocated after warmup.

Use `--no-enable-extensible-kv-cache` with other connectors, `MooncakeConnectorV2` with `use_layerwise`, shared layer buffers, MemFabric, custom memory pools, legacy IPC, KVPP, sparse KV offload, HiSparse, Xlite graphs, elastic EP, fixed KV memory or block counts, or rotating layer buffers.
