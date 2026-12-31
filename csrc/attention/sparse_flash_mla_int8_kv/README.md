# SparseFlashMlaInt8Kv

SparseFlashMlaInt8Kv runs compressed sparse attention on Atlas A2/A3. It uses BF16
query, sliding-window KV and output, TND query layout, PA_BBND cache layout
and one KV head. The compressed cache contains 544 bytes per row.
Each G64 row stores 512 signed INT8 values followed by eight FP32 scales, one per 64 channels.
Paged KV views supply the actual axis-0 stride.

TopK indices are left-aligned and below the query's causal compressed length.
Fill unused indices with -1. Use the existing SparseFlashMlaMetadata operator
to generate the read-only 1024-word metadata.

In mode 1, each call gathers its selected rows from the paged cache,
dequantizes them, and computes attention.
