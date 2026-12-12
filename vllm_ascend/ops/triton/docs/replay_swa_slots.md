# DeepSeek V4.1 SWA replay slots

## Description

`build_replay_swa_slots` maps the compact replay suffix of each request to
physical sliding-window KV cache rows. It computes the original-token position
`max(0, min(replay_start + row, original_seq_len - 1))` for each destination
row, then combines the physical page ID and in-page offset into one slot.
The V4.1 DSA metadata builder produces the slot plan once per replay cache
group. The attention implementation reads it with `index_select` when it can
view the cache pool as contiguous rows. A strided pool uses page and offset
indexing, avoiding a contiguous copy of the pool.

## Parameters

| Parameter | Shape or type | Meaning |
| --- | --- | --- |
| `block_table` | `[requests, logical_pages]` int32 | Physical page IDs, including zero for the null block |
| `replay_start` | `[requests]` int32 | First original-token position in each suffix |
| `original_seq_lens` | `[requests]` int32 | KV length before rebasing the suffix |
| `block_size` | int | Rows per page |
| `blocks_per_req` | int | Number of destination pages reserved for each request |
| Return value | `[requests * blocks_per_req * block_size]` int64 | Physical slots in request-major order |

## Constraints

Inputs use one device. The block table covers each position that can be read.
Physical page IDs come from the scheduler and are nonnegative. The Triton path
accepts page sizes of 32, 64, or 128, unit column stride in the table, and
contiguous int32 request vectors. Other layouts use the PyTorch calculation.
The operator allocates an output and writes no input state. Grid size depends on
the request count and capacity. The page size is specialized. Capacity and
table stride are runtime parameters with value specialization disabled.

## Origin and differences

DeepInfer's paged KV loader reads compact ranges directly from device page
tables. This adaptation retains vLLM-Ascend's replay boundaries and existing
SparseFlashMla cache layout. A separate plan lets every layer in a cache group
reuse the same translation.

## Test cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dsv41_replay_swa_gather.py
python benchmarks/benchmark_dsv41_replay_swa_gather.py
```

The test uses an independent CPU reference and requires exact slot and BF16
row contents, including padding, null pages, and updates during ACLGraph
replay. The benchmark measures planning plus row gathering in eager mode.
