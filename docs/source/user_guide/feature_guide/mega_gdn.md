# Experimental FlashInfer Mega GDN on A3

Enable the fused prefill and speculative decode operators with
`--additional-config '{"enable_mega_gdn": true}'`, TP1 and RecoverSSM
(`--use-replayssm` in the validated vLLM build). Use FP32 SSM state.
The feature is disabled by default.

## Dependencies and execution modes

Install a FlashInfer Ascend A3 wheel with both Mega GDN operators. The tested
packages include strided prefill caches and CPU INT32 slot and offset metadata
from [PR 29](https://gitcode.com/Ascend/flashinfer-ascend-private/pull/29) and
[PR 35](https://gitcode.com/Ascend/flashinfer-ascend-private/pull/35), and shared
paged-cache decoding from [PR 31](https://gitcode.com/Ascend/flashinfer-ascend-private/pull/31).
The Decode package must declare and support graph capture on Ascend910C to run
in a full Decode graph. These dependencies are installed separately.

The validated geometry is hidden size 2048, 16 key heads, 32 value heads,
flat QKVZ, and TP1. Eager execution is supported. In a P/D deployment, the
validated compiled modes are `PIECEWISE` on P and `FULL_DECODE_ONLY` on D.
The P custom operator remains a piecewise boundary so the KV connector's
per-batch callbacks run on the host. With a graph-capable A3 Prefill package,
set `mega_gdn_prefill_graph_shapes` to a list of `[token capacity, request capacity]`
pairs in additional config, for example `[[128, 4]]`. The list is empty by
default because each captured shape retains graph resources. Select token
capacities covered by the worker's Prefill capture sizes. Eligible pure
Prefill batches capture a subgraph on first use and write directly to the
caller's output buffer. Matching batches with the same buffer addresses
replay the subgraph. With FlashInfer PR29's batch metadata API and padding
support, a token bucket can serve shorter pure Prefill batches with empty
request slots. The remaining output rows are cleared before the next graph
segment. Older FlashInfer wheels require exact token and request counts.
Mixed or unlisted batches use the existing paths. D captures uniform
speculative Decode. Internal Prefill checkpoints, other geometries, and other TP sizes are
outside this integration's supported configuration. A2/A5 and prefix caching
were excluded from the current serving validation.

## Cache and metadata handling

Both operators use the global cache views with their actual slot strides.
Prefill writes the selected convolution history and FP32 SSM checkpoint pages
directly. Decode writes convolution history and replay records directly and
reads the checkpoint. RecoverSSM commits the accepted prefix after verification.

Prefill prepares owned host slot and offset metadata once per attention group.
It skips null pages and compacts inactive rows. When the wheel exports
`validate_mega_gdn_prefill_metadata`, eager layers share device metadata
validated once per batch and cache capacity. Ordered pure Prefill can write
straight to the caller's output buffer. Other batches keep the indexed
output path. Decode copies the group page-ID column into a fixed device
buffer before replay. Layers share that buffer, including zero for padding.

## Validation scope

On a deployed A3 r271 2P1D service, 16K Prefill with direct output took 8.919 ms
at P50 versus 10.110 ms for the matched unfused eager GDN block. The 60 recorded
Prefill calls had zero row-copy kernels and zero output TensorMove kernels.
Decode graph replay was exercised with changing slots and RecoverSSM commits.
These are matched kernel measurements and functional serving checks.
