# PCP Index and Mask

## Description

- **Function**: Restore or scatter PCP token rows and zero invalid destinations
  in one Triton launch. Qwen3.8-Flash-Next uses it at recurrent block boundaries.
- **Formula**: `output[r, c] = valid[r] ? input[indices[r], c] : 0`.
- **Algorithm flow**: Each program copies one row tile. Invalid source rows are
  not read. Output allocation is fresh; inputs are unchanged.
- **Supported modes**: Device-independent Ascend Triton implementation intended
  for A2, A3 and 950PR/950DT. Hardware qualification is pending. The integrated
  recurrent block currently requires eager execution.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `input_` | Input | `[tokens, width]` source rows | BF16, FP16, FP32 | ND |
| `indices` | Input | Source row per destination | int64 | Contiguous vector |
| `valid` | Input | Valid destination rows | bool | Contiguous vector |
| return value | Output | `[len(indices), width]` selected rows | Same as input | Contiguous ND |

## Constraints

All tensors use the same NPU. Metadata vectors have equal lengths. Valid indices
must lie within the source extent; invalid indices are not dereferenced. An
empty source requires all destinations to be invalid. Non-unit feature strides
are materialized before launch. Production boundary tensors are already dense.
Empty outputs do not launch a kernel.

The row count only changes the launch grid. Width, row strides, dtype and pointer
alignment can produce JIT variants. A fixed 8192-element tile limits repeated
metadata reads for the model's 2560/10240 widths. Row offsets use int64. No
startup warmup registry is added; first-use compilation remains possible.

## Origin and Differences

- **Origin**: Ascend PCP row selection, equivalent to index-select plus mask.
- **Differences**: Fuses selection and zero fill; avoids reading invalid source
  rows, including out-of-range padding indices. It performs no communication.

## Test Cases

Exact data-movement comparison against PyTorch, including the model's HC width,
padding, reversed rows and empty inputs:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_recurrent_pcp.py
pytest -sv tests/e2e/pull_request/two_card/ops/test_pcp_block_layout.py
```

CPU block references substitute row selection for the Triton launch. They do not
qualify the kernel, HCCL, full-model accuracy or performance. No hardware results
are claimed for this revision.
