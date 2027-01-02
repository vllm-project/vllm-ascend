# Replicated SFA DCP indexer table

## Description

- **Function**. `try_build_replicated_table` writes the replicated indexer addresses in place.
  It returns true on launch and false before any write when the tensor path is required.
- **Formula**. For column `c`, rank count `D` and sub-block count `S`, read
  `p = local[row, (c // (D * S)) * S + c % S]`. The output is
  `((p // S) * D + (c // S) % D) * S + p % S` for positive lengths and zero otherwise.
- **Algorithm flow**. Each program owns up to 128 consecutive output columns in one request.
  It reads the supplied column IDs and local page IDs, applies the request mask and writes
  the result directly. A partial final tile masks its loads and stores.
- **Supported modes**. Atlas A2 with Triton. The SFA and indexer metadata builders use the
  existing PyTorch implementation on other devices.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| local | Input | Rank-local logical block IDs | int32 | [R, L] |
| lengths | Input | Sequence lengths for at least R requests | int32 or int64 | contiguous vector |
| columns | Input | Replicated column IDs | int32 | contiguous [L * D] |
| output | Output | Preallocated replicated addresses | int32 | [R, L * D] |
| dcp_size | Attribute | DCP ranks D | int | positive scalar |
| sub_blocks | Attribute | Logical blocks S per physical page | int | positive scalar |

## Constraints

All tensors share an NPU and have 16-byte aligned base pointers. The tables have unit
column stride and nonoverlapping rows. Row stride times R must fit in signed int32.
The destination has separate storage. L is divisible by S. Column IDs are in
`[0, L * D)` and the builders supply an arange. Active addresses fit in signed int32.
The fused path handles 1 through 288 tiles. Larger grids use the tensor path because
indirect loads increased A2 replay latency. Empty inputs also use the tensor path.

The builders refresh the same buffers between steps. Graph replay requires fixed geometry
and stable pointers. Warmup registers both length dtypes for the configured D and S.
Changes to either constant or length dtype can select a different binary. Row count,
column count and strides vary at runtime.

## Origin and Differences

- **Origin**. The reference is `build_sfa_dcp_replicated_block_table` in
  `vllm_ascend/attention/context_parallel/sfa_dcp_utils.py`.
- **Differences**. One launch replaces temporary column, page and mask tensors. The
  layout and slot consumers stay the same. The kernel uses floor division for negative
  padding values as in the reference.

## Test Cases

The single-card test compares every integer exactly against a CPU reference, including
the 768-to-128 block split, padded rows, partial tiles and repeated writes.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_sfa_dcp_table.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/model_executor/warmup/test_jit_warmup_sfa_dcp_table.py
git show 51133d998eea2dbfb16d14cadbcc75c7df652dd5:vllm_ascend/attention/context_parallel/sfa_dcp_utils.py > /tmp/sfa_baseline.py
python benchmarks/benchmark_sfa_dcp_table.py --baseline /tmp/sfa_baseline.py --output /tmp/sfa_table.json
```
