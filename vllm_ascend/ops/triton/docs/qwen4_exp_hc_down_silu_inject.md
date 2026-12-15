# qwen4_exp_hc_down_silu_inject

## Description

A compiled Qwen4 TextGatedResidual block can compute the low-rank activation
and the next block's injection weights in one launch on Ascend A3.
The input is the BF16 output of the merged down projection. For a row with
low-rank width `L` and branch count `C`, the two outputs are

```text
activated = silu(down[:L] / C)
injection = 2 * sigmoid(down[L:L+C] / C)
```

The kernel performs the scaling and sigmoid in FP32. Each output is
rounded to the projection dtype before the next operation.

## Parameters

| Argument | Shape or type | Meaning |
| --- | --- | --- |
| `down` | BF16 tensor `[rows, width]` | Projection output with optional trailing alignment columns |
| `lowrank` | Positive integer | Number of activation columns |
| `hc_count` | Positive integer | Number of injection columns and scale divisor |
| `activated` | BF16 tensor `[rows, lowrank]` | Input to the up projection |
| `injection` | BF16 tensor `[rows, hc_count]` | Final weights consumed by the next combine operation |

## Constraints

The A3 specialization targets hidden size 2,048, four branches and rank 256.
The model selects this path for compiled BF16 residuals with unit inner
stride, 1 to 16 runtime rows and valid packed FRACTAL_NZ projection weights.
The input width must be at least `lowrank + hc_count`. Only those columns
are read. A block without an injection projection uses the existing SiLU
kernel. Larger batches use the CANN operator.

The launch grid uses one program per row. The rank, branch count and rounded
block width are compile-time constants. The row count sets the grid and
does not enter the kernel as a specialization parameter.

## Origin and Differences

The compiled dispatcher chooses the path when the concrete batch arrives.
This lets the same dynamic graph serve the 16-row boundary and a larger
warmup batch. The [combine and normalization kernel](qwen4_exp_hc_combine_norm.md)
takes already-activated weights from TextGR directly. In a padded graph,
only the active prefix receives the pending update.

## Test Cases

- [CPU contract tests](../../../../tests/ut/ops/test_textgr_decomposed_cpu.py)
  cover BF16 rounding with poisoned padding columns, graph reuse, the
  16/17 boundary, padded updates and a strided fallback.
- [NPU comparison and reload tests](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_fused.py)
  compare against the CANN operator and replay after weight changes.

## Example

```python
import torch
from vllm_ascend.ops.triton.qwen4_exp.hc import _hc_down_silu_inject

down = torch.randn((12, 272), device="npu", dtype=torch.bfloat16)
activated, injection = _hc_down_silu_inject(down, lowrank=256, hc_count=4)
assert activated.shape == (12, 256)
assert injection.shape == (12, 4)
```
