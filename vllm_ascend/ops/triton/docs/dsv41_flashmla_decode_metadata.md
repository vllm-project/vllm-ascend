# DeepSeek V4.1 FlashMLA decode metadata

`_flashmla_build_swa_rows` maps the SWA logical indices through the SWA
cache group's block table. It also writes contiguous int32 positions, int32
KV write slots, a padding mask, and the allowed long-context TopK length for
each query row.
The SWA metadata builder refreshes the same buffers before graph replay.

`_flashmla_map_shared_long_rows` maps logical C1/C2 TopK indices through
the corresponding long KV group's block table using that group's page size.
Consumers share the result within one forward when the index source,
KV source, and tensor views match. An index-source layer refreshes its
mapping after it writes new TopK indices.

Both operators pad the output width to a multiple of 64. Invalid query rows,
indices beyond the effective TopK, out-of-range pages, and the reserved
block zero map to slot -1.

The row-building and sharing algorithms are adapted from the linfeng-yuan
vLLM-Ascend fork at `59943b9`. The reference address calculation is
`block_table[request, logical_index // page_size] * page_size
+ logical_index % page_size`. The single-card test checks exact outputs at
both page sizes with multiple requests, padding, and invalid slots.

```bash
pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dsv41_flashmla_decode_metadata.py
```
