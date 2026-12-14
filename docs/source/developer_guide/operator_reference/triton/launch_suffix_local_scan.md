# launch_suffix_local_scan

## Description

[`launch_suffix_local_scan`](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/spec_decode/suffix_local_scan.py) implements the [`vllm.v1.worker.gpu.spec_decode.suffix.speculator._suffix_local_scan_kernel` override](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/triton_kernel_overrides.py).

- **Function**: Find the longest, rightmost earlier match in each request's history.
- **Formula**: `score = match_length * Lp1 + end_position`; reduce the maximum per scan block.
- **Algorithm flow**: `launch_suffix_local_scan` scans active request rows and writes packed scores for finalize.
- **Supported modes**: Ascend A3 and A5; eager and graph execution.

## Parameters

`B` is the active batch size, `R` the request capacity, `L` the history capacity and `N` the scan block count.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `token_ids_ptr`, `token_ids_stride` | Input / Attribute | Dense history and row stride | int32, integer | `[R, L]`, scalar |
| `idx_mapping_ptr`, `total_len_ptr`, `num_sampled_ptr` | Input | Request slots, history lengths and sampled counts | int32 | `[B]`, `[R]`, `[B]` |
| `scratch_ptr`, `scratch_stride` | Output / Attribute | Packed best match per block and row stride | int64, integer | `[B, N]`, scalar |
| `Lp1`, `MAX_DEPTH`, `BLOCK`, `launch_options` | Attribute | Position radix, match-depth limit, scan tile and compiler options | Integers / mapping | Host values |

Returns `None`. The wrapper writes scratch for [finalization](launch_suffix_finalize.md). Tensor strides override the supplied stride arguments. Depth and block width specialize the launch.

## Constraints

Histories and scratch have contiguous columns; the wrapper reads their actual row strides.
`Lp1` exceeds every history position. Depth and block width are positive; token IDs are nonnegative.
The launch grid uses `idx_mapping_ptr.shape[0]`, rather than buffer capacity.

## Origin and Differences

- **Origin**: [vLLM #60339](https://github.com/vllm-project/vllm/pull/60339).
- **Differences**: Keep indirect-load masks separate from loop-carried match state for Triton-Ascend lowering.

## Test Cases

- CPU UT [`test_local_scan_uses_active_mapping_and_tensor_strides`](https://github.com/vllm-project/vllm-ascend/blob/main/tests/ut/ops/triton/spec_decode/test_suffix_local_scan.py) checks the launcher with mocked kernels.
- NPU E2E [`test_local_scan_matches_reference`](https://github.com/vllm-project/vllm-ascend/blob/main/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_suffix_local_scan.py) checks device execution. This case launches the kernel directly. A NumPy loop computes exact per-block maxima for depths 8 and 24, including empty histories, block boundaries and ties.

These cases do not establish graph replay coverage for every device listed above.

```bash
pytest -sv tests/ut/ops/triton/spec_decode/test_suffix_local_scan.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_suffix_local_scan.py
```

## Example

For history `[3, 5, 3]` with radix four, the earlier match ends at position one (exclusive). Its packed score is `1 * 4 + 1 = 5`.

With the buffers and attributes from the parameter table:

```python
from vllm_ascend.ops.triton.spec_decode.suffix_local_scan import launch_suffix_local_scan

launch_suffix_local_scan(
    token_ids_ptr,
    token_ids_stride,
    idx_mapping_ptr,
    total_len_ptr,
    num_sampled_ptr,
    scratch_ptr,
    scratch_stride,
    Lp1,
    MAX_DEPTH,
    BLOCK,
    **launch_options,
)
