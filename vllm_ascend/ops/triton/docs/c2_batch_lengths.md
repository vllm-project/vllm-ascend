# C2 batch lengths

## Description

- **Function**: Refresh the shared sequence-length, compressed-cache-length and residual buffers used by V4.1 C2 attention.
- **Formula**: For each live request, the three values are `length`, `floor(length / 2)` and `length % 2`. Padded rows are zero.
- **Algorithm flow**: Load each request once and write all three persistent vectors in a tiled launch.
- **Supported modes**: Atlas A2, eager metadata preparation and ACLGraph. Other devices use the existing PyTorch path.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| source | Input | Original sequence lengths | int32 | Contiguous 1D |
| seq_lens | Output | Padded sequence lengths | int32 | Contiguous 1D |
| cache_lens | Output | Completed compression groups | int32 | Contiguous 1D |
| residual | Output | Remaining tokens | int32 | Contiguous 1D |
| num_actual_reqs | Attribute | Number of live requests | int | Scalar |

## Constraints

All four vectors must share one NPU device. Output vectors have equal capacity and distinct storage. The source must cover that capacity. Live request count ranges from zero to capacity. Empty, unsupported or strided inputs decline without writes. The wrapper preserves the output allocation addresses.

## Origin and Differences

- **Origin**: V4.1 native batch metadata in `attention/dsa_v41.py`.
- **Differences**: Prepare all three vectors together, publishing C2 lengths only when a local native cache consumer requires them. The original copy, zero, floor division and remainder path remains available.

## Test Cases

Compare every integer output exactly with a CPU PyTorch reference. The tests cover padded and live rows, invalid layouts and replay with updated sequence lengths.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_c2_batch_lengths.py
```
