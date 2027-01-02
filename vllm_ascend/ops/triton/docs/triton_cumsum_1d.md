# triton_cumsum_1d

Source: `vllm_ascend/ops/triton/moe_cumsum.py` (public wrapper:
`triton_cumsum_1d`).

## Description

- **Function**: Computes a 1-D inclusive prefix sum (`cumsum`) on Ascend NPU
  Vector Core for contiguous 1-D `torch.int64` tensors up to `1024` elements,
  avoiding `aclnnCumsum` `AI_CPU` execution observed on Ascend NPUs for
  `int64` inputs (such as MoE `group_list` token counts).
- **Formula**: For a 1-D input tensor `x` of length `n`:

    ```text
    out[i] = sum(x[0 : i + 1])  for i in [0, n)
    ```

- **Algorithm flow**:
    1. `triton_cumsum_1d(x)` checks eligibility: `HAS_TRITON` is true, `x.ndim == 1`,
       `x.is_contiguous()`, `x.device.type == "npu"`, `0 < x.numel() <= 1024`,
       and `x.dtype == torch.int64`.
    2. Eligible inputs dispatch to `torch.ops.vllm.ascend_triton_cumsum_1d(x)`,
       whose implementation (`_triton_cumsum_1d_impl`) defensively falls back
       to `x.cumsum(dim=0)` if `n == 0 or n > 1024`, otherwise allocates
       `out = torch.empty_like(x)` and launches a single-program
       `_cumsum_1d_kernel[(1,)]` with fixed `BLOCK=1024` and
       `do_not_specialize=["n"]`.
    3. The kernel loads `x` with mask `offs < n` (padding `0`), computes
       `tl.cumsum(x, axis=0)`, and stores `y` with mask `offs < n`.
    4. Ineligible inputs (e.g., `n > 1024`, `int32`, non-contiguous, or CPU
       tensors) fall back to `x.cumsum(dim=0)`.
- **Supported modes**: Not gated by hardware profile (enabled whenever
  `HAS_TRITON` is true). Validated on `Ascend910B2C` (Atlas A2) in eager mode
  and NPUGraph capture/replay; Atlas A3, `Ascend950PR`, and `Ascend950DT` were
  not separately validated.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | 1-D tensor (for example MoE `group_list` / expert token counts) | `torch.int64` for Triton fast path; other dtypes fall back to `x.cumsum(dim=0)` | 1-D contiguous ND |
| Return value | Output | Inclusive prefix sum with the same shape and device as `x` | `torch.int64` on Triton fast path; `x.cumsum(dim=0)` dtype on fallback | 1-D contiguous ND |
| `n` | Internal runtime attribute | Number of elements in `x`; marked `do_not_specialize` | Integer | Scalar |
| `BLOCK` | Internal compile-time attribute | Fixed tile width (`_MAX_TRITON_CUMSUM_1D_ELEMS = 1024`) | Integer | Scalar |

## Constraints

- The Triton Vector Core path only runs when `HAS_TRITON` is true and `x` is
  1-D, contiguous, on NPU, `torch.int64`, and `0 < x.numel() <= 1024`.
- Fixed `BLOCK=1024` with `do_not_specialize=["n"]` avoids specializing on `n`
  across expert counts `1..1024` (pointer alignment, dtype, and compiler/device
  settings can still affect Triton cache keys; compile-event reuse is not
  separately asserted in the nightly test).
- Inputs with `n > 1024` (such as `1025`) or `torch.int32` fall back to
  `x.cumsum(dim=0)`.
- Graph-mode support: when `HAS_TRITON` is true, `ascend_triton_cumsum_1d` is
  registered on `PrivateUse1` with `fake_impl = _triton_cumsum_1d_fake`
  (returning `torch.empty_like(x)`), supports NPUGraph capture/replay with
  fixed tensor shape and address, and is covered by repeated-launch and
  NPUGraph replay tests in `test_moe_cumsum.py`.
- Non-NPU tensors use `x.cumsum(dim=0)` directly.

## Origin and Differences

- **Origin**: Developed from scratch for `vllm-ascend` MoE routing in
  `cumsum_group_list` (`vllm_ascend/ops/fused_moe/moe_utils.py`,
  `src_list_type == 1 -> dst_list_type == 0`).
- **Differences**:
    - NPU adaptation for performance: profiling on Ascend 910B2C observed
      `aclnnCumsum` executing `int64` MoE `group_list` prefix sums on `AI_CPU`;
      `_cumsum_1d_kernel` keeps small-vector prefix sums (`<= 1024` elements)
      on `AI_VECTOR_CORE`.
- **Replacement plan**: Permanent until CANN `aclnnCumsum` supports `int64`
  natively on `AI_VECTOR_CORE` with comparable latency.

## Test Cases

The single-operator accuracy suite is located under the nightly single-card
Triton directory and compares exact `int64` prefix sums (`rtol=0, atol=0`)
against CPU `x.cpu().cumsum(dim=0)` for lengths `257` (masked tail) and `1024`
(full tile), verifies the `1025` fallback path without calling
`ascend_triton_cumsum_1d`, and checks repeated eager launches and NPUGraph
capture/replay:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_moe_cumsum.py
```

Unit tests for dispatch and dtype preservation are in:

```bash
pytest -sv tests/ut/ops/test_moe_utils.py
```

## Example

```python
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.moe_cumsum import triton_cumsum_1d

group_list = torch.randint(0, 64, (256,), device="npu", dtype=torch.int64)
offsets = triton_cumsum_1d(group_list)
assert offsets.shape == group_list.shape
assert offsets.dtype == torch.int64
```
