# _num_nans_kernel

## Description

- **Function**: `_num_nans_kernel` counts the NaNs in logits within the row range of each request and outputs an INT32 count tensor, which is reported on the sampling path as the `num_nans_in_logits` metric (consumed by `raise_if_nan_logits` in `vllm/v1/worker/utils.py` when `VLLM_RAISE_ON_LOGIT_NANS` is enabled, and by the corruption flag in `vllm/v1/metrics/stats.py`). In production, `vllm_ascend/triton_kernel_overrides.py` replaces the whole upstream `vllm.v1.worker.gpu.metrics.logits.get_num_nans` with this implementation (the wrapper function is `get_num_nans`). Each request may correspond to multiple rows or zero rows, and the row range is given by the prefix sums `cu_num_logits`.
- **Formula** (`r` is the request index and `cu_num_logits` has length `num_reqs + 1`):

    $$
    num\_nans[r] = \sum_{row=cu\_num\_logits[r]}^{cu\_num\_logits[r+1]-1} \sum_{i=0}^{vocab\_size-1} \mathbb{1}\left[isnan(logits[row, i])\right]
    $$

  When `cu_num_logits[r] == cu_num_logits[r + 1]`, the request is empty and its count is 0.

- **Algorithm flow** (processed per request in parallel, where `tl.program_id(0)` is the request index):
    1. Read the request's row range `[start, end)` from `cu_num_logits_ptr` (converted to INT64).
    2. Iterate over each row in the range and chunk the row's vocab dimension by `BLOCK_SIZE` (one extra iteration is needed when `vocab_size` is not an integer multiple of `BLOCK_SIZE`).
    3. Load with the mask `block < vocab_size` and fill out-of-range positions with `other=0` (0 is not NaN and does not pollute the count).
    4. Convert the loaded data to FLOAT32, call the CANN libdevice `isnan` to identify NaNs, and convert the result to INT32.
    5. Sum the block with `tl.sum` and accumulate into the scalar `num_nans`.
    6. After processing all rows of the request, store the total count into `num_nans_ptr[r]`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (Triton kernel).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
|:--------|:----------------|:------|:---------|:---------|
| logits_ptr | Input | 2D `[num_rows, vocab_size]` logits tensor, where `num_rows` is the total number of rows across all requests. | FP32/FP16/BF16 | ND |
| logits_stride | Attribute | `stride(0)` of `logits`, i.e. the row stride. | INT | - |
| cu_num_logits_ptr | Input | 1D `[num_reqs + 1]` prefix sums of row ranges; request `r` processes rows `[cu_num_logits[r], cu_num_logits[r + 1])`. | INT32 | ND |
| num_nans_ptr | Output | 1D `[num_reqs]` tensor, the total NaN count within each request's row range. | INT32 | ND |
| vocab_size | Attribute | Length of the vocab dimension. | INT | - |
| BLOCK_SIZE | Attribute | Constant, chunk width for the vocab traversal, fixed to 8192 in production. | constexpr INT | - |

## Constraints

- `logits` must be a 2D floating-point tensor (FLOAT32, BF16, or FP16); each loaded block is upcast to FLOAT32 inside the kernel, and row `row` is addressed as `row * logits_stride + offset`, so layouts with a row stride larger than `vocab_size` are supported.
- `cu_num_logits` must be a 1D INT32 tensor of length `num_reqs + 1`, with a first element of 0, a last element not exceeding `logits.shape[0]`, and monotonically non-decreasing values; empty request ranges are allowed.
- `num_nans` must be a 1D INT32 tensor of length `num_reqs` (that is, `cu_num_logits.shape[0] - 1`).
- `BLOCK_SIZE` is fixed to 8192 in production; when `vocab_size` is smaller than `BLOCK_SIZE` the mask protects the load, and when it is larger the kernel iterates multiple times; both cases are correct.
- Each program handles one request (which may contain multiple rows), so the grid size must be `(num_reqs,)`.
- The output is an exact integer count with no floating-point accumulation error, so comparisons must be bit-exact (`rtol=0, atol=0`).

## Origin and Differences

- **Origin**: Derived from the upstream vLLM `vllm/v1/worker/gpu/metrics/logits.py` implementation (`get_num_nans` / `_num_nans_kernel`), reimplemented as an Ascend NPU Triton kernel.
- **Differences**:
    - libdevice import: upstream imports `tldevice` from `vllm.triton_utils` (which re-exports `triton.language.extra.libdevice`), so `isnan` resolves to CUDA symbols and fails to compile on Ascend. vLLM Ascend calls `tl.extra.cann.libdevice.isnan` from `triton.language.extra.cann.libdevice` directly.
    - Algorithm and launch: upstream aggregates NaNs per request using `cu_num_logits`, launches a 2D grid (`(num_reqs, cdiv(vocab_size, BLOCK_SIZE))`), iterates each request's rows while handling vocab blocks with `tl.program_id(1)`, and accumulates into a zero-initialized output tensor with `tl.atomic_add`. vLLM Ascend launches a 1D grid over requests (`(num_reqs,)`), loops over each request's rows and vocab blocks inside the kernel, accumulates into a scalar, and writes the per-request result with `tl.store`. Unlike upstream's required `cu_num_logits` argument, the Ascend wrapper makes `cu_num_logits` optional and defaults to one row per request via `torch.arange`.
    - Integration: the whole upstream `get_num_nans` is replaced through the kernel dispatcher registration on `vllm.v1.worker.gpu.metrics.logits.get_num_nans`; it can be reverted once the compiler and Triton-Ascend toolkit support the upstream implementation (see the comment in `triton_kernel_overrides.py`).

## Test Cases

The accuracy UT is located at
`tests/e2e/pull_request/ops/singlecard_ops/triton/test_num_nans.py` and tests this Ascend kernel directly, comparing bit-exactly (`rtol=0, atol=0`) against the CPU reference implementation (`torch.isnan(logits).sum(dim=-1).to(torch.int32)`):

- Parameter combinations: `dtype ∈ {fp32, bf16, fp16}` × 7 fixed `SHAPE_CASES` scenes `(num_reqs, vocab_size, layout, frac_nan)` covering vocab 128/5000/8192/10000/16384, prefix/scattered layouts, and `frac_nan ∈ {0.0, 0.1, 0.5, 1.0}` (including tail masking, non-power-of-two, and single-block/multi-block cases), 21 combinations in total; `frac_nan=0.0/1.0` also covers the all-non-NaN and all-NaN boundaries. Data is constructed on CPU in fp32, injected with NaNs, and then converted to the target dtype; the reference is computed on the converted tensor, verifying that low-precision inputs do not lose or falsely produce NaNs after the kernel's `.to(tl.float32)` upcast.
- Special values: `test_num_nans_special_values_not_counted` tiles ±Inf/±0.0/max-finite/min-normal/subnormal across the row and requires a count of 0; another row overlays scattered NaNs on top of them and requires an exact count, preventing CANN `isnan` from degenerating into an infinity/exponent-style check.
- Multi-row requests: `test_num_nans_per_request_rows` covers one request spanning multiple rows and empty request ranges (at the beginning/middle/end and consecutive empty requests), verifying NaN counts are aggregated over the row range given by `cu_num_logits`.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_num_nans.py
```

## Example

```python
import torch

from vllm_ascend.ops.triton.metrics.num_nans import (
    _num_nans_kernel,
    get_num_nans,
)

device = "npu"
num_reqs, vocab_size = 4, 4096

logits = torch.randn(num_reqs, vocab_size, dtype=torch.float32, device=device)
logits[0, :10] = float("nan")  # inject 10 NaNs into request 0

# One row per request: cu_num_logits = [0, 1, 2, ..., num_reqs]
cu_num_logits = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)

# Option 1: production wrapper function (the entry point called by sampler after patching)
num_nans = get_num_nans(logits, cu_num_logits)

# Option 2: launch the kernel directly (same as the accuracy UT)
num_nans = torch.empty(num_reqs, dtype=torch.int32, device=device)
_num_nans_kernel[(num_reqs,)](
    logits,
    logits.stride(0),
    cu_num_logits,
    num_nans,
    vocab_size,
    BLOCK_SIZE=8192,
)
torch.npu.synchronize()
print(num_nans.cpu())  # expected [10, 0, 0, 0]
```
