# DSA slot formatting

## Description

- **Function** converts flat DeepSeek-V4 DSA cache slots to block and offset pairs.
- **Formula** `(slot // block_size, slot % block_size)` for a nonnegative slot and `(-1, -1)` otherwise.
- **Algorithm flow** each tile loads slots, derives the two coordinates with a shift and mask, and stores interleaved int32 pairs.
- **Supported modes** Atlas A2 eager and ACLGraph.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `slots` | Input | Flat physical slots. Any negative value denotes padding. | int32 or int64 | Contiguous `[num_slots]` |
| `block_size` | Attribute | Physical cache block size. | Python int | Scalar |
| Return value | Output | Block ID and row offset per slot. | int32 | Contiguous `[num_slots, 2]` |

## Constraints

The DSA KV plan uses this path for power-of-two scalar block sizes from 8 to 256. Other shapes, sizes, devices, or configurations without Triton use the existing plan behavior. Pairs use the same int32 conversion as the PyTorch path. An empty input returns an empty result without a launch.

During cache initialization the DSA metadata builder registers its storage block size. When JIT warmup is enabled, both slot dtypes and input alignment classes are compiled before serving. Runtime calls use the same launcher, with slot count as a runtime argument.

## Origin and Differences

- **Origin** [DeepInfer's fused decode metadata](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py) computes physical cache coordinates on device.
- **Differences** This Triton operator starts from the existing flat slot IDs and only changes their representation for the DSA cache writers.

## Test Cases

The test covers page boundaries, signed limits, padded and empty inputs, plan fallbacks, and new slot values on ACLGraph replay. Comparison is bit-exact.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_format_dsa_slots.py
python benchmarks/benchmark_dsa_slot_format.py
```
