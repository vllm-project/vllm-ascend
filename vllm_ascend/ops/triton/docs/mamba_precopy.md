# precopy_mamba_align_fused_kernel

## Description

- **Function**: Before a Mamba forward step, copy the running state of requests that crossed a cache-block boundary into their target block; skip when `src_col < 0` or `src_col == dst_col`.
- **Formula**:
    - SD conv: `state[dst, :W-bias, ...] = state[src, bias:, ...]`.
    - DS conv: `state[dst, row, :W-bias] = state[src, row, bias:]`.
    - Temporal: `state[dst] = state[block_table[src_col + bias]]`.
- **Algorithm flow** (processed independently per `(request, state)`):
  1. Read `batch_idx`, `state_idx`, and `tile_idx` from the 3D grid.
  2. Resolve the persistent request slot via `idx_mapping_ptr` when `HAS_IDX_MAPPING=True`, and look up the source and destination physical blocks.
  3. Conv states execute only on `tile_idx == 0`: DS layout uses the shared vectorized `_copy_ds_conv_state` helper (`uint64`/`uint8` bursts for zero-bias full copies, overlap-safe 8 KiB `uint16` tiles with a contiguous prefix mask for `row_stride == 8` 4-element BF16/FP16 shifts, and `[64, 16]` 2D byte tiles for general strides), while SD layout copies one contiguous byte span.
  4. Temporal states partition the copy across `TEMPORAL_TILES` CTAs, with `tile_idx == 0` handling any byte tail.
- **Supported modes**: SD/DS conv layouts, temporal states, V1/V2 request indexing, and single-tile or multi-tile temporal copies.

## Production Entry

- Production symbol: upstream `vllm.v1.worker.mamba_utils.precopy_mamba_align_fused_kernel` is rebound via `vllm_ascend/triton_kernel_overrides.py`, so both upstream and Ascend Mamba state managers (`vllm_ascend/worker/v2/model_states/mamba_hybrid.py`) dispatch to this kernel.
- Production callers invoke the raw Triton kernel directly with `[grid]`.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `mamba_state_idx_ptr` | Input | Target block-table column | INT32 | 1D |
| `src_col_ptr` | Input | Source block-table column; negative values skip the copy | INT32 | 1D |
| `token_bias_ptr` | Input | Conv slice offset or temporal source-column offset | INT32 | 1D |
| `block_table_ptrs_ptr` | Input | Base addresses of per-group block tables | INT64 | 1D |
| `block_table_stride_req` | Input | Request-row stride of each block table | INT64 | Scalar |
| `state_base_addrs_ptr` | Input/Output | Base addresses of state pools; target blocks are updated in place | INT64 | 1D |
| `state_block_strides_ptr` | Input | Byte stride per cache block | INT64 | 1D |
| `state_elem_sizes_ptr` | Input | Element size in bytes | INT32 | 1D |
| `state_inner_sizes_ptr` | Input | Elements per temporal block or inner size for conv states | INT64 | 1D |
| `state_conv_widths_ptr` | Input | Conv width; `0` marks a temporal state | INT32 | 1D |
| `state_group_indices_ptr` | Input | Mapping from state index to block-table group | INT32 | 1D |
| `state_dim_row_count_ptr` | Input | Number of dimension rows for DS conv states | INT32 | 1D |
| `state_dim_row_stride_ptr` | Input | Byte stride per dimension row for DS conv states | INT64 | 1D |
| `idx_mapping_ptr` | Input | Optional mapping from batch row to persistent request slot | INT32 / None | 1D / - |
| `num_reqs` | Input | Number of active requests | INT | Scalar |
| `COPY_BLOCK_SIZE` | Attribute | Vectorized copy width | `tl.constexpr` | Scalar |
| `CONV_STATE_DIM_FIRST` | Attribute | Whether conv states use DS (`dim-first`) layout | `tl.constexpr` | Scalar |
| `HAS_IDX_MAPPING` | Attribute | Whether `idx_mapping_ptr` is active (default `True`) | `tl.constexpr` | Scalar |
| `ZERO_TEMPORAL_TOKEN_BIAS` | Attribute | Zero the token bias for temporal states (`True` for ReplaySSM models) | `tl.constexpr` | Scalar |
| `TEMPORAL_TILES` | Attribute | Number of CTAs per temporal state copy (default `1`) | `tl.constexpr` | Scalar |

## Constraints

- Grid: `(num_reqs, num_layers * num_state_types, TEMPORAL_TILES)` on the bulk path; when `TEMPORAL_TILES=1` the third axis may be omitted (`(num_reqs, num_layers * num_state_types)`, where `program_id(2)` is `0`).
- `COPY_BLOCK_SIZE` and `TEMPORAL_TILES` must be positive integer compile-time constants.
- Active request columns, offsets, and block IDs must be in bounds; conv states require `0 <= token_bias < conv_width`.
- DS layout requires valid `state_dim_row_count_ptr` and `state_dim_row_stride_ptr`; all state metadata arrays must have matching lengths.
- Temporal copies transfer the aligned body as `uint64` and the 0–7 byte remainder as `uint8`.
- Compatible with Ascend NPU Triton JIT and graph capture when grid dimensions and `constexpr` attributes remain fixed.

## Example

```python
grid = (num_reqs, num_layers * num_state_types, temporal_tiles)
precopy_mamba_align_fused_kernel[grid](
    dst_col, src_col, token_bias, block_table_ptrs, block_table_stride,
    state_base_addrs, state_block_strides, state_elem_sizes, state_inner_sizes,
    state_conv_widths, state_group_indices, state_dim_row_count,
    state_dim_row_stride, idx_mapping, num_reqs, COPY_BLOCK_SIZE=128,
    CONV_STATE_DIM_FIRST=False, HAS_IDX_MAPPING=True,
    ZERO_TEMPORAL_TOKEN_BIAS=False,
    TEMPORAL_TILES=temporal_tiles,
)
```

## Validation

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_precopy.py
```
