# Pad Rows

## Description

- **Function** appends zero rows to a matrix. The SP-only Shared Expert uses it to align the token dimension before TP ReduceScatter.
- **Formula** the output has `T + P` rows for an input of `T` rows and an offset `P`. Output rows with index below `T` match the input. Newly appended rows are zero.
- **Algorithm flow** each Triton block reads a tile of the flattened input with a mask that supplies zeros beyond the input. It writes the tile into a newly allocated output with a mask at the output boundary.
- **Supported modes** the Triton path runs on Ascend devices with Triton. The single-card regression targets the BF16 shape observed in the Kimi Shared Expert workload on A3.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Matrix with shape `[T, H]` | Input dtype, BF16 in the target workload | Converted to contiguous ND for the kernel |
| `num_pad_rows` | Attribute | Number `P` of rows to append. A negative value crops trailing rows. | Integer | N/A |
| Return value | Output | Newly allocated matrix with shape `[T + P, H]` | Same as `x` | Contiguous ND on the Triton path |

## Constraints

- `T + P` must be nonnegative. The Triton path preserves input values and dtype and leaves the input unchanged.
- The wrapper delegates to `torch.nn.functional.pad` for tensors outside the two-dimensional NPU inference path or when Triton is unavailable. The Shared Expert skips the call when `T` is already divisible by the TP size.
- The number of input and output elements are runtime arguments. The block size is fixed. Eager execution and ACLGraph capture launch the Triton kernel directly.

## Origin and Differences

- **Origin** the Triton implementation comes from [vllm-ascend PR #24253](https://github.com/vllm-project/vllm-ascend/pull/24253).
- **Differences** the kernel copies the valid input and writes the zero tail in one launch. This integration invokes the wrapper from the Shared Expert's SP-only ReduceScatter path.
- With `multistream_overlap_shared_expert` enabled, the shared stream pads the output after the down projection. TP ReduceScatter starts after the shared stream waits for routed expert finalization.

## Test Cases

The single-card test requires exact equality with `torch.nn.functional.pad` in eager execution and ACLGraph replay. It covers BF16 shapes `[40, 7168]` to `[48, 7168]` and `[5, 768]` to `[8, 768]`. The second case exercises a partial tile at both the input and output boundaries.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_pad_rows.py
```
