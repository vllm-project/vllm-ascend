# pack_qsa_group_indices_npu

Pack selected groups and visible residual tokens for QSA.

[Implementation of `pack_qsa_group_indices_npu`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/qwen4_exp/qsa.py) · [Caller `qsa_select_paged_tokens_lightning_v2` in lightning_indexer.py](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/qwen4_exp/lightning_indexer.py)

## Calling convention

```python
pack_qsa_group_indices_npu(block_indices, query_positions, sequence_lengths, token_to_req, compress_ratio, token_topk, out=None,
                           *, key=None, value=None, key_cache=None, value_cache=None,
                           slot_mapping=None, source_row_map=None)
```

The indexer supplies one row of complete-group IDs per query, its logical position, the per-request sequence lengths and the token-to-request map. The output is an int32 tensor on the NPU. Pass an output buffer of the same shape to reuse storage.

The row width is `token_topk // compress_ratio + compress_ratio - 1`. With 2048 selected tokens and groups of four, the first 512 slots contain group IDs and the final three contain residual token positions. Invalid lanes contain `-1`. The top-k must be divisible by the compression ratio.

To fuse packing with a cache update, supply `key`, `value`, `key_cache`,
`value_cache` and `slot_mapping` together. Partial sets raise `ValueError`.
The fused path writes the two caches in place. It accepts matching K/V
rows with one local KV head. See [GBSA input preparation](prepare_qsa_gbsa_inputs.md)
for the downstream use of the compact indices.

## Validation

[`test_qsa_pack_supports_non_power_of_two_output_width`](https://github.com/vllm-project/vllm-ascend/blob/main/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py) checks the 515-slot packing layout on NPU.
