# Remap Index K slots

`remap_index_slots(source, output, shards, rank)` writes owner-local token slots
into the caller's persistent output and returns it. Inputs are disjoint,
equal-length contiguous 1-D INT32/INT64 tensors on one NPU;
`shards > 0` and `0 <= rank < shards`. Source is read-only.

For nonnegative slot `s`, page `p = s // 128` belongs to rank `p % shards`.
The owner writes `(p // shards) * 128 + s % 128`; negative and nonowner slots
write `-1`. Larger scheduling spans contain consecutive local pages.

Both entry points keep the source integer width for slot arithmetic.
For every valid slot, `0 <= local_slot <= s`. The store converts the result
to the output dtype. The caller must ensure that the local slot fits that
dtype when supplying an INT32 output for an INT64 source.

`AscendMiniMaxM3IndexerMetadataBuilder` validates page/TP geometry, reads the
Index K group's native slot mapping and slices its separate persistent INT64
output to the same length. Raw slots derive from allocated scheduling blocks
before sharding. This call chain guarantees the contract without duplicate
runtime checks. Empty inputs launch nothing; output addresses remain stable.

The physical page size 128 matches the MSA Index K cache/scoring layout.
A conservative power-of-two tile of 256 bounds each program's live slot,
page and owner vectors; it is independent of page geometry, not a tuned optimum.
Only shard count, page size and tile are constexpr; rank and slot count are
runtime arguments. Warmup and graph capture use the same public wrapper.

`test_indexer_dcp_group_slots_on_graph_replay` in
`tests/e2e/pull_request/ops/singlecard_ops/triton/test_msa_m3_index_postprocess.py`
checks TP2/TP4, shared/split tables, cross-page writes, padding and replay
addresses against an independent PyTorch oracle.

## Uniform decode prefix

`prepare_index_decode(source, output, seq_lens, context, local, limits, shards, rank, query_len, local_blocks)`
also remaps the full slot array in a mixed batch. The MiniMax M3 Indexer CP
builder supplies disjoint, contiguous, one-dimensional tensors on the same
NPU. The slot contract above still applies. The remaining tensors are INT32.
The three independent extents are

- The slot span, including prefill and padding. Overwrite every `output`
  slot and map negative slots to -1.
- B decode requests in `seq_lens`. Write `context = seq_lens - query_len`
  and the shard's visible length into `local`. If recent pages are forced,
  exclude the last occupied page before partitioning the keys.
- The capacity of `limits`, at least B times the positive uniform query
  length. Count owned pages before the forced recent pages at each causal
  position. Zero every entry after the decode prefix, even across whole tiles.

Only the four outputs above are mutated. Prefill-only batches use the
slot-only entry. Runtime lengths, capacity and rank are unspecialized.
Run `pytest tests/e2e/pull_request/ops/singlecard_ops/triton/test_remap_index_slots.py -k prepare_index_decode`
for exact comparisons against an independent CPU reference. The test covers
INT32 and INT64 source boundaries, INT64 output, mixed batches and shrinking batches.
The graph replay test changes input values at fixed addresses for all four CP ranks.
It checks all four outputs, including the unused part of an 8,192-entry limit
buffer, with four requests of eight tokens each and INT32 input slots.
