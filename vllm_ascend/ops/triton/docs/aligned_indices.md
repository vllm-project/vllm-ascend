# aligned_indices

## Description

`ctx.compute_aligned_state_indices(seq_lens, num_reqs)` gathers physical Mamba state IDs for all cache
groups with native tensor operations. It writes into the output buffer owned by
the vLLM context and returns the view `output[:, :num_reqs]`. An empty batch
returns the empty view without gathering.

For each group, live row and state slot, the result is

```python
first_slot = max((seq_lens[row] - 1) // cache_block_size, 0)
output[group, row, slot] = table[group][row, first_slot + slot]
```

## Parameters

| Parameter | Type and layout | Use |
| --- | --- | --- |
| `ctx.aligned_index_block_tables` | One INT32 matrix per group | Persistent batch-row-ordered block tables used only by the aligned gather |
| `seq_lens` | INT32 or INT64 vector, possibly strided | Current sequence lengths for the live rows |
| `ctx.aligned_state_indices` | Contiguous INT32 tensor shaped `[num_groups, max_reqs, state_slots]` | Caller-owned destination. Rows beyond `num_reqs` retain their contents. |
| `num_reqs` | Integer from zero to `min(max_reqs, len(seq_lens))` | Number of live rows |
| `ctx.block_table_stride_req` | Integer, in elements | Shared physical row stride. Each selected slot must be within the logical table width. |
| `ctx.block_size` | Positive integer | Tokens per physical cache block |

All tensors reside on the same NPU. Initialization saves references to the
persistent tables; it does not snapshot their contents. Graph replay therefore
reads updated lengths and table values while keeping the destination address
stable. The aligned gather tables must not be replaced with the separate
request-slot-ordered tables used by Mamba state copies.

## Ascend implementation

Upstream's Triton kernel forms device addresses from a vector of table
pointers. Triton-Ascend 3.6.0 fails in `TritonToUnstructure` while lowering this
indirect pointer addressing, including both `int_to_ptr` and dynamic vector
pointer-offset variants. This implementation avoids that unsupported lowering
entirely by using `torch.gather` for each group.

Each gather writes with `out=` directly into the corresponding slice of the
persistent output, so no gathered temporary or second destination copy is
needed. The group loop contains only device tensor operations and is capturable
by ACLGraph. No per-step stacking or copying of the complete block tables is
performed. NPU capture/replay and decode latency still need to be measured for
each supported software stack before claiming performance parity with the
upstream kernel.

## Tests

```bash
pytest -q tests/ut/ops/test_gdn_aligned_indices.py
pytest -q tests/ut/worker/test_patch_mamba_utils.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mamba_aligned_indices.py
pytest -q tests/e2e/pull_request/one_card/test_gdn_metadata_reuse_v2.py -k aligned_state_indices
```

The tests compare INT32 IDs bit for bit, check independent aligned tables and
inactive rows, and replay captured work with updated lengths and table contents.
