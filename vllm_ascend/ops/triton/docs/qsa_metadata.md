# build_qsa_metadata_npu

## Description

- **Function**: Build the per-token QSA indexer metadata for one raw or compressed QSA cache owner in a single NPU kernel launch. The outputs are the request index of every scheduled token, its position in the original uncompressed sequence, the complete compression groups visible to it, and its cache slot. The outputs are written in place into caller-owned persistent buffers.
- **Formula**: For a token `t` in request `r` (the last request whose start is at or before `t`):
    - `token_to_req[t] = r` for `t < num_mapped_tokens`, else `0`.
    - `logical_positions[t] = seq_lens[r] - (query_start_loc[r+1] - query_start_loc[r]) + (t - query_start_loc[r])` for `t < num_mapped_tokens`, else `-1`.
    - `visible_blocks[t] = max(min((logical_positions[t] + 1) // compress_ratio, seq_lens[r] // compress_ratio), 0)`.
    - Raw circular cache: `slot_mapping[t] = physical_block * circular_buffer_size + logical_positions[t] % circular_buffer_size` with `physical_block = block_table[r, 0]`, only when the logical position is nonnegative, `physical_block > 0`, and `t + circular_buffer_size >= query_start_loc[r+1]`; otherwise `-1`.
    - Compressed cache: with `p = max(logical_positions[t], 0) // compress_ratio` and `b = p // storage_block_size`, `slot_mapping[t] = block_table[r, b] * storage_block_size + p % storage_block_size`, only when the logical position is nonnegative, `(logical_positions[t] + 1) % compress_ratio == 0`, `b` is inside the block table, `block_table[r, b] >= 0`, and the main slot mapping of the token is live; otherwise `-1`.
    - No compression and no circular buffer: the main attention slot mapping is returned unchanged.
- **Algorithm flow**: One program owns one `TOKEN_BLOCK_SIZE = 128` token tile. Each lane finds its request with a descending binary search over `query_start_loc` (`ceil(log2(num_reqs))` steps), loads the request's start, end and length, then derives all four outputs. `circular_buffer_size`, `compress_ratio` and `storage_block_size` are compile-time constants, so each cache owner compiles out the other owner's slot rule. Lanes past `num_tokens` use the last valid token's address and are masked off, because Triton-Ascend may validate addresses before applying a mask. The request-search candidate is clamped to the terminal `query_start_loc` entry for the same reason.
- **Supported modes**: Ascend NPU through Triton-Ascend, both eager and ACL-graph decode steps (the builder runs on the host before graph replay). Validated on Atlas A3.

## Parameters

| Parameter | Direction | Description | Type | Format |
| --- | --- | --- | --- | --- |
| common_attn_metadata | Input | vLLM common metadata of the cache group: `query_start_loc` (device), `query_start_loc_cpu`, `seq_lens`, `slot_mapping`, `block_table_tensor` | `CommonAttentionMetadata` | N/A |
| token_to_req_buffer | Input/Output | Caller-owned request-index buffer, at least `num_actual_tokens` rows | int32 | 1D, contiguous |
| logical_positions_buffer | Input/Output | Caller-owned position buffer | int64 | 1D, contiguous |
| visible_blocks_buffer | Input/Output | Caller-owned visible-group buffer | int32 | 1D, contiguous |
| slot_mapping_buffer | Input/Output | Caller-owned slot buffer | int64 | 1D, contiguous |
| storage_block_size | Attribute | Key rows per physical block of the compressed cache | Python `int` | Scalar |
| compress_ratio | Attribute | Original tokens per compressed key | Python `int` | Scalar |
| circular_buffer_size | Attribute | Ring capacity of the raw cache; `0` for the compressed cache | Python `int` | Scalar |
| k_work_metadata_buffer | Attribute | AMD pre-compression work list; accepted for upstream signature compatibility but dropped by the Ascend builder, which publishes an empty metadata field and has no consumer | int32 `[num_k_work, 2]` or `None` | 2D |
| request_capacity | Attribute | Accepted for the upstream signature; unused | Python `int` or `None` | Scalar |

## Constraints

- All tensors live on the same NPU. `query_start_loc`, `seq_lens` and block-table values must fit in int32.
- `num_mapped_tokens = query_start_loc_cpu[-1]`. Rows from `num_mapped_tokens` to `num_actual_tokens` are graph padding and receive `token_to_req = 0`, `logical_positions = -1`, `visible_blocks = 0`, `slot_mapping = -1`. If the optimistic CPU length exceeds `num_actual_tokens`, every scheduled row is treated as mapped, matching the upstream Torch builder.
- The block table must be two-dimensional and must have at least `num_reqs` rows. Strided block tables are supported through explicit row and column strides. A zero-width block table is accepted and yields `slot_mapping = -1` for every row.
- The four buffers must hold at least `num_actual_tokens` rows; only that prefix is written. The production builder allocates `max_num_batched_tokens` rows. A zero-token batch skips the launch.
- `storage_block_size` and `compress_ratio` are power-of-two in the Qwen3.8 configuration so the divisions lower to shifts and masks; other positive values stay correct.
- The production Ascend builder drops the `k_work_metadata_buffer` argument before the fused builder and truncates `metadata.k_work_metadata` to an empty tensor; a direct caller may pass a buffer, but it is ignored. No Ascend production path reads the AMD work list.
- The kernel writes no host-visible state and performs no device-to-host synchronization.
- Off NPU, or without Triton, the wrapper falls back to the upstream Torch builder.

## Origin and Differences

- **Origin**: Derived from `_build_qsa_metadata_kernel` in `vllm/models/qwen4_exp/common/qsa_indexer.py` (upstream vLLM Qwen4Exp).
- **Differences**:
    - NPU adaptation: no CUDA PDL handshake (`gdc_wait` / `gdc_launch_dependents` has no NPU equivalent); masked token and block addresses, plus the request-search candidate, are clamped in bounds for Triton-Ascend.
    - The AMD pre-compression work list (`k_work_metadata`) is not emitted: Ascend compresses groups directly from per-token metadata in `qsa_compress_groups_with_ratio`, no Ascend production path reads the list, and the Ascend builder drops the argument and publishes an empty metadata field.
    - Request indices are produced here instead of a second `compute_token_to_req_indices` launch, so the wrapper replaces one Torch builder invocation (about 25 small operators plus a mapping kernel) with one launch. The `_token_to_req_indices_cache` side effect is preserved for later consumers.
    - Runtime scalars (`num_reqs`, token counts, search width) are `do_not_specialize`; only device configuration constants form compile keys.

## Test Cases

Run `pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_metadata.py`.
The tests require exact integer equality against the upstream `_build_qsa_metadata_torch` for MTP k=1 decode batches on the raw ring and compressed caches, graph-padding rows, mixed prefill chunks, compression boundaries, a single request, a middle zero-length request, a strided block table, an unallocated physical block, a masked main slot, a zero-width block table, an uncompressed cache, and an empty batch.

## Example

For query starts `[0, 2, 4]`, sequence lengths `[5, 9]`, block table `[[7], [8]]`, ring capacity `8`, and `compress_ratio = 1`, the token metadata is:

- `token_to_req = [0, 0, 1, 1]`
- `logical_positions = [3, 4, 7, 8]`
- `visible_blocks = [4, 5, 8, 9]`
- `slot_mapping = [59, 60, 71, 64]` when every request satisfies `token + 8 >= query_end`.
