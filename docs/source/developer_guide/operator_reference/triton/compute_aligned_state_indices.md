# compute_aligned_state_indices

Gather physical Mamba state indices for all cache groups.

[Implementation](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/mamba/aligned_indices.py#L44) · [Caller](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/patch/worker/patch_mamba_utils.py)

## Description

`ctx.compute_aligned_state_indices(seq_lens, num_reqs)` gathers physical Mamba state IDs for all cache
groups in one Ascend Triton launch. It writes into the output buffer owned by
the vLLM context and returns the view `output[:, :num_reqs]`. An empty batch
returns the empty view without launching a kernel.

For each group, live row and state slot, the result is

```python
first_slot = max((seq_lens[row] - 1) // cache_block_size, 0)
output[group, row, slot] = table[group][row, first_slot + slot]
```

## Parameters

| Parameter | Type and layout | Use |
| --- | --- | --- |
| `ctx.aligned_index_block_table_ptrs` (or `ctx.block_table_ptrs` on older contexts) | Contiguous INT64 vector, one pointer per group | Addresses of the groups' INT32 block tables |
| `seq_lens` | INT32 or INT64 vector, possibly strided | Current sequence lengths for the live rows |
| `ctx.aligned_state_indices` | Contiguous INT32 tensor shaped `[num_groups, max_reqs, state_slots]` | Caller-owned destination. Rows beyond `num_reqs` retain their contents. |
| `num_reqs` | Integer from zero to `min(max_reqs, len(seq_lens))` | Number of live rows |
| `ctx.block_table_stride_req` | Integer, in elements | Shared physical row stride. Each selected slot must be within the logical table width. |
| `ctx.block_size` | Positive integer | Tokens per physical cache block |

All tensors reside on the same NPU. For graph replay the caller keeps the table
and buffer addresses stable and updates their contents in place. The aligned
gather tables are batch-row ordered and remain separate from the
request-slot-ordered tables used by Mamba state copies.

## Ascend implementation

Upstream's Triton kernel converts a vector of runtime table addresses into a
pointer tensor for its masked gather. Triton-Ascend 3.6.0 fails in
`TritonToUnstructure` while lowering this indirect pointer addressing. Rebasing
the addresses or moving dynamic offsets into a vector still leaves unsupported
pointer-tensor arithmetic.

This implementation launches a two-dimensional `(num_reqs, num_groups)` grid.
Each program owns one request/group pair and keeps its table address, source,
and destination as scalar pointers. The state-slot loop is unrolled with
`tl.static_range`; every indirect load and store is scalar. No `tl.arange`,
pointer `splat`, pointer tensor, or masked vector gather is created. The same
scalar indirect-access pattern is already used by the Ascend Mamba postprocess
kernel.

The launch reads only the selected INT32 values and writes them directly into
the persistent output. It does not allocate index tensors, launch one native
gather per group, or copy the complete block tables. This minimizes fixed
overhead at larger batch sizes, but NPU compilation and paired TPOT benchmarks
are still required before claiming performance parity with the upstream kernel.

## Tests

```bash
pytest -q tests/ut/ops/test_gdn_aligned_indices.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mamba_aligned_indices.py
pytest -q tests/e2e/pull_request/one_card/test_gdn_metadata_reuse_v2.py -k aligned_state_indices
```

The tests compare INT32 IDs bit for bit, check inactive rows, and replay
captured work with updated lengths and table contents.
