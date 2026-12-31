# FusedSparseAttentionOverlap on Ascend 950

## Packed C8 overload

`torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8` fuses Host refill with
the A5 quantized SFA tile pipeline. The private Ascend 950 entry
`aclnnFusedSparseAttentionOverlapC8` lives under
`arch35/fused_sparse_attention_overlap_c8`. It does not call or extend the generic
QSFA operator. Deploy the Torch extension and its custom OPP together.

It takes a contiguous BF16 query `[T, N, 576]`
with `1 <= N <= 64`, a mutable device cache `[R, 1, 656]`, and a mapped Host
cache `[H, 1, 656]`. Both caches use the same INT8 or FP8 E4M3FN dtype. Each
row contains 512 quantized NoPE bytes, 64 BF16 RoPE elements, and four FP32 scales.

The resolver compacts valid physical indices into a prefix of [T, 1, K] and
pads the suffix with -1. K is a multiple of 8, up to min(2048, R). The signed
plan has shape [T, 1, K + 8]. A plan entry of -1 reads the device cache. A
nonnegative h reads Host row h and writes the original bytes to the device
destination. All other same-launch references to this destination must read
the same Host row using -2-h, with exactly one writer. Device row 0 is valid.

Initialize the eight trailing INT32 words to zero, then set one bit per group
of 32 compacted positions that contains any Host read. The first two words
cover up to 2048 positions. A clear bit permits skipping the plan loads for
that group, so the producer must keep the bitmap consistent with the plan.
The resolver checks references before publishing refill metadata. A malformed
direct call with an out-of-bounds device row or decoded Host source in the
valid prefix raises a device error. Discard the failed batch and cache state.

Pass two device INT32 tensors of shape `[1]` containing the query end and KV length.
The values must be in [0, T] and [0, R] respectively. For a full batch use T and R. A
shorter KV length can truncate the selection and suppress a required refill. The overload returns BF16 attention `[T, N, 512]` and
two empty softmax tensors. It writes the packed bytes back without conversion
while the vector and Cube pipelines consume adjacent attention tiles.
