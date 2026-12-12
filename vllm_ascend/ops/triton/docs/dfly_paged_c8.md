# HY4 DFly paged C8

The HY4 DFly attention wrapper uses these kernels on Ascend 950 with FP8 KV
and locally produced compact cache pages. Other layouts use the model's
existing attention path.

- `prepare_paged_c8_metadata` takes integer candidate positions and query
  positions plus the target page table. It returns front-packed history and
  causal local indices, their page tables and lengths, active partition
  masks, and scratch slot addresses. Large page tables are copied in bounded
  column tiles to limit UB use. Inputs are read-only.
- `merge_paged_c8_partitions` takes contiguous QSFA output and FP32 max/sum
  statistics, ordered with all history queries first and all local queries
  second. It normalizes both partitions together and adds the learned sink
  once. An entirely empty row returns zero. Inputs are read-only.

`draft_paged_c8_attention` calls the target's existing C8 writer only for the
scratch pages, runs one batched QSFA over both partitions, and merges their
outputs. The [model adapter](../../../models/hy_v4_flash/dfly.py) tiles request
batches into groups of at most eight, reusing the same scratch pages on the
execution stream. Target history is never overwritten by draft queries.

The native target adapter must provide the compact mirror allocator/writer.
The speculator reserves mirror and scratch storage before Core plans KV
blocks. The existing gathered path remains in use for KV transfer (including
PD), HiSparse, KVPP, noncompact layouts, BF16 KV, unavailable QSFA/Triton or
insufficient memory. Remote KV writes do not populate the mirror, so enabling
this path for PD without additional connector integration would be incorrect.

Rebuild the Ascend extension with the paired QSFA max/sum event-ordering fix.
Reading the partition statistics requires that their DMA has completed.

Tile dimensions and the unrolled query width are compilation parameters.
Scratch page offsets, request counts and page-table extents are runtime
values. The merge keeps the head count static for query/head addressing.
The draft profile/capture warms these variants before replay; no separate
startup warmup registry is introduced. Changing the draft width, head count
or page-table tile geometry requires a matching captured variant.

Compare indices, page tables and scratch slots exactly against logical
positions. For context values, compare against dense FP32 softmax including
the learned sink, then cast once to the QSFA output dtype. Exercise short
and tiled page tables, empty query rows and an incomplete request tile.
See the [single-card test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dfly_paged_c8.py).
