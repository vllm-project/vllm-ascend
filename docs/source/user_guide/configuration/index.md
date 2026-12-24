# Configuration Guide

This section provides a detailed configuration guide of vLLM Ascend.

See [NPU Device Selection](device_selection.md) for `--device-ids`, its
interaction with `ASCEND_RT_VISIBLE_DEVICES`, and DP, PD, and Ray examples.

## Extensible KV cache

On Ascend A3, pass `--enable-extensible-kv-cache` to size the KV cache after warmup and ACLGraph capture. In offline inference, set `enable_extensible_kv_cache=True` in `LLM`. Ascend reserves virtual addresses before capture and maps HBM for the final block count without moving the cache. Level-1 sleep releases those pages and wake-up maps them again.

The feature is off by default. With the feature enabled, the default `--gpu-memory-utilization` changes from `0.92` to `1.0`. This value caps the memory budget. The worker still reserves space for measured activation peaks and allocator growth. Set a lower limit if another process will need HBM later.

Use a standard worker with Triton and device-resident, block-interleaved cache components, such as dense GQA. A single virtual address reservation can span up to 128 GiB. KV transfer, KVPP, sparse KV offload, HiSparse, Xlite graphs, elastic EP, fixed KV memory or block counts, and rotating layer buffers are unsupported. Use `--no-enable-extensible-kv-cache` for these configurations.
