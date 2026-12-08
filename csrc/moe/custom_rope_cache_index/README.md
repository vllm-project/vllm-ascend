# A3 RoPE cache row Index

CustomRopeCacheIndex computes z[a,t,c]=cache[positions[a,t],c].
Cache is contiguous BF16/FP16/FP32 [V,C], V>0, 0<C<=4096; positions are 2D INT64.
Output is contiguous [A,T,C]. Negative indices in [-V,-1] wrap as in torch Index.
An invalid device index triggers AscendC Trap before any invalid cache read.
This preserves fail-on-out-of-bounds behavior; the runtime error code/text can
differ from ACLNN IndexCheck. No CPU value reads or device synchronization.

Index values are DMA-loaded into UB in batches of 32. Only those UB indices are
scalar-read; cache rows and output use DataCopyPad, preserving every data bit.
Output work partitions start on 32-row boundaries (64-byte aligned for supported
types), avoiding cross-core partial cache-line writes. Long rows are tiled.

The Python entry point is vllm_ascend.ops.rope_cache_index.rope_cache_index(cache,positions).
It reuses CustomIndexSlice for strided positions and falls back to cache[positions]
for unsupported cache layouts/dtypes/position ranks. Other advanced Index call
sites are unchanged. The attention adaptation can be removed once the built-in
A3 Index is replaced by an equivalent statically compilable AscendC implementation.

Build: from csrc, bash build.sh --pkg --ops=custom_rope_cache_index --soc=ascend910_93.
Install the run package into vllm_ascend/_cann_ops_rope_cache_index, then execute
python build_rope_cache_index_extension.py. The separate addon keeps the core
extension and existing operator overrides intact. Meta dispatch is provided.
