# Configuration Guide

This section provides a detailed configuration guide of vLLM Ascend.

See [NPU Device Selection](device_selection.md) for `--device-ids`, its
interaction with `ASCEND_RT_VISIBLE_DEVICES`, and DP, PD, and Ray examples.

## Extensible KV cache

On Ascend A3 and A5, pass `--enable-extensible-kv-cache` to size the KV cache after warmup and ACLGraph capture. In offline inference, set `enable_extensible_kv_cache=True` in `LLM`. Ascend reserves virtual addresses before capture and maps HBM for the final block count without moving the cache. Level-1 sleep releases those pages and wake-up maps them again.

The feature is off by default. When enabled, Ascend uses a memory budget of `1.0` and warns if it overrides a lower `--gpu-memory-utilization` or `gpu_memory_utilization` value. The worker still reserves space for measured activation peaks and allocator growth. If you need to reserve HBM for another process, disable extensible KV cache and set a lower limit. If vLLM falls back to a fixed cache at runtime, the overridden limit reverts to the fixed-cache default of `0.92`.

Use a standard worker with Triton and device-resident caches. The worker supports block-interleaved caches such as dense GQA and unpadded contiguous components such as MLA, SFA and indexer keys and scales. Each contiguous component grows independently at a fixed address.

The device and CANN runtime determine the maximum size of a single virtual address reservation, including alignment padding. On A3, keep each reservation within 128 GiB. On A5 (Ascend950DT), a single reservation can exceed 128 GiB. Physical capacity still depends on free HBM after warmup.

For tensor, pipeline and MoE data parallelism, ranks that run in lockstep use the smallest block budget measured across the group. Independent data-parallel replicas can have different capacities.

Use this option for colocated prefill and decode without a KV transfer connector. The worker rejects `--kv-transfer-config`, KVPP, sparse KV offload, HiSparse, XLite graphs, elastic EP, fixed KV memory or block counts, and rotating layer buffers when extensible sizing is enabled.
