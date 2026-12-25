# Configuration Guide

This section provides a detailed configuration guide of vLLM Ascend.

See [NPU Device Selection](device_selection.md) for `--device-ids`, its
interaction with `ASCEND_RT_VISIBLE_DEVICES`, and DP, PD, and Ray examples.

## Extensible KV cache

On Ascend A3, pass `--enable-extensible-kv-cache` to size the KV cache after warmup and ACLGraph capture. In offline inference, set `enable_extensible_kv_cache=True` in `LLM`. Ascend reserves virtual addresses before capture and maps HBM for the final block count without moving the cache. Level-1 sleep releases those pages and wake-up maps them again.

The feature is off by default. With the feature enabled, the default `--gpu-memory-utilization` changes from `0.92` to `1.0`. This value caps the memory budget. The worker still reserves space for measured activation peaks and allocator growth. Set a lower limit if another process will need HBM later.

Use a standard worker with Triton and device-resident caches. The worker supports block-interleaved caches such as dense GQA and unpadded contiguous components such as MLA, SFA and indexer keys and scales. Each contiguous component grows independently at a fixed address. The total virtual reservation, including alignment padding, must fit within 128 GiB.

For tensor parallelism and MoE data parallelism, ranks that run in lockstep use the smallest block budget measured across the group. Independent data-parallel replicas can have different capacities.

For same-host prefill/decode disaggregation over Ascend Direct, use `MooncakeConnectorV2` in pull mode or its `MooncakePullConnector` alias on both instances. The connector registers the cache after sizing and registers it again on wake-up. Leave headroom for any additional connector buffers allocated after warmup.

Use `--no-enable-extensible-kv-cache` with other connectors, layerwise transfer or buffer reuse, MemFabric, custom memory pools, legacy IPC, KVPP, sparse KV offload, HiSparse, Xlite graphs, elastic EP, fixed KV memory or block counts, or rotating layer buffers.
