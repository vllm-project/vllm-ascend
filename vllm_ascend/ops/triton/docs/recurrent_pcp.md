# PCP Token Restore and Scatter

## Description

- **Function**: Restore or scatter PCP token rows and zero invalid destinations
  in one Triton launch. Qwen3.8-Flash-Next uses it at recurrent block boundaries.
- **Formula**: `output[r, c] = valid[r] ? input[indices[r], c] : 0`.
- **Profiler names**: `pcp_index_mask()` launches `_pcp_index_mask_kernel`
  for entry restoration. `pcp_scatter()` launches `_pcp_scatter_kernel`
  for exit row selection, including padding zero fill. Neither performs
  an additional mask launch.
- **Algorithm flow**: Each program copies one row tile. Invalid source rows are
  not read. Output allocation is fresh; inputs are unchanged.
- **Supported modes**: Device-independent Ascend Triton implementation intended
  for A2, A3 and 950PR/950DT. Only A3 was validated for this revision;
  other devices remain unqualified. The integrated recurrent block currently
  requires eager execution.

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
qualify the kernel, HCCL, full-model accuracy or performance.

On A3 with Torch 2.10.0, torch_npu 2.10.0.post7 and CANN 9.3.0.P257:

- Both public wrappers passed 18 NPU data-movement cases, including BF16/FP32,
  widths 2560/10240, empty inputs and invalid masked indices.
- A two-NPU HCCL test passed with uneven token owners and padding.
- Real W4A8 Qwen3.8-Flash-Next requests passed with PCP2/DP4/TP1 and
  `enable_fused_mc2=2`, including 128K inputs and finite generated-token
  logprobs on every DP rank. A separate short chat produced a nonempty answer.
- All eight optimized traces contained 66 entry/exit pairs over six model
  forwards: 11 three-layer blocks per forward, with no intermediate token
  gather/restore/scatter. CSV names distinguished 90 entry/restore kernels and
  72 scatter kernels per rank. The totals include ordinary paths outside the
  66 optimized blocks; those ordinary paths explain the unequal global counts.
  The retained first three GDN layers used 18 fused Norm+Scatter calls.

The serving comparison uses PR #23914 head `c9cb0b504`, based on main
`e4580829d`, with vLLM `65ada0c40`. It retains PR #23914's packed GDN Norm
and Norm+Scatter paths. Each optimized block uses packed Norm without
per-layer Scatter; ordinary layers retain fused Norm+Scatter. No model accuracy
score or performance improvement is claimed. Graph execution and other hardware
remain untested.
