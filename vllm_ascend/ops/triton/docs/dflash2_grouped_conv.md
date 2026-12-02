# dflash2_grouped_conv

## Description

- **Function**: Evaluates the request-local grouped temporal convolution used
  twice per DFlash2 decoder layer. The model-specific NPU path replaces the
  per-tap padding, masking, multiplication, and accumulation operators with one
  Triton kernel. Other devices retain the PyTorch reference implementation.
- **Formula**: For request row `r`, channel `c`, group `g = c // group_size`,
  and request-local position `p = r % block_size`:
  `output[r, c] = sum((base[t, c] + delta[r, t, g]) * x[r - t, c])`
  for `0 <= t <= min(p, taps - 1)`.
- **Algorithm flow** (processed row by row, independently):
  1. Partition each row into 512-channel tiles, or 1024-channel tiles when
     there are at least 128 rows and the channel count is divisible by 1024.
  2. Load tap zero and accumulate in FP32.
  3. Unroll the remaining taps at compile time. Mask every coefficient and
     activation load for taps before the request boundary, then accumulate in
     FP32.
  4. Store the result in the input dtype without modifying any input.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products. The NPU
  test suite is the required hardware validation; no hardware result is claimed
  by this document.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Flattened request activations | float32, bfloat16, or float16 | `[num_rows, num_channels]`; row stride is supported, channels must be contiguous |
| `delta` | Input | Per-row, per-tap, per-group coefficient offsets | Same as `x` | `[num_rows, taps, num_channels / group_size]`; row and tap strides are supported |
| `base` | Input | Per-tap, per-channel base coefficients | Same as `x` | `[taps, num_channels]`; row stride is supported, channels must be contiguous |
| `block_size` | Attribute | Number of consecutive flattened rows belonging to each request | int | Positive scalar, fixed for a model configuration |
| `group_size` | Attribute | Number of adjacent channels sharing each delta coefficient | int | Positive scalar dividing `num_channels` |
| output | Output | Grouped-convolution result | Same as `x` | New tensor with the same shape, dtype, and device as `x` |

## Constraints

- The operator is inference-only and requires Ascend NPU Triton execution. The
  Python fake returns an uninitialized `empty_like(x)` tensor for shape and
  metadata propagation only.
- `num_rows` must be divisible by `block_size`; zero rows return an empty
  output without launching a kernel.
- `taps >= 1`, and `base.shape[0] == delta.shape[1]`. DFlash2 uses two taps in
  the target configuration; one-tap and three-tap cases are also covered.
- The flattened rows must be request-major, with exactly `block_size` rows per
  request. The kernel deliberately does not read across these boundaries.
- Accumulation is FP32, so results need not be bitwise identical to the eager
  BF16/FP16 reference. Use the accuracy criteria below.
- The custom-op boundary supports `torch.compile` tracing and outer ACLGraph
  capture. Graph replay must reuse stable input/output addresses; updating the
  contents of captured inputs is supported.
- `NUM_CHANNELS`, `BLOCK_SIZE`, `GROUP_SIZE`, `TAPS`, and `ELEMENT_BLOCK` are
  compile-time constants. They are fixed model dimensions except for the tile
  selection at 128 rows, which can create two serving variants. Tensor dtypes,
  strides, and alignment follow the Triton backend's normal specialization
  rules. No additional warmup registry is introduced; normal model warmup must
  compile every deployed shape variant.

## Origin and Differences

- **Origin**: Adapted from vLLM's fused DFlash2 grouped convolution introduced
  in vLLM PR #55960, which cites LightSeek TokenSpeed PR #1399.
- **Differences**:
    - Registers an Ascend `PrivateUse1` custom operator and dispatches only NPU
      tensors to it; the existing CPU/reference path remains available.
    - Keeps the Ascend request-boundary NaN/Inf protection through masked loads.
    - Retains the upstream FP32 accumulation, strided delta support, and fixed
      stride-order tag required by compilation.

## Test Cases

The tests cover one-tap and multi-tap convolution, power-of-two and
non-power-of-two request widths, irregular group/channel shapes, representative
DFlash2 shapes, strided delta projections, FP32/BF16 accuracy, empty inputs,
request-local NaN/Inf isolation, full-graph compilation, and ACLGraph replay
with changed input contents.

The comparison uses the repository's unified tolerance: BF16
`rtol=atol=2^-6` with maximum absolute error at most 1; FP32
`rtol=2^-10`, `atol=2^-16` with maximum absolute error at most 0.01.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash2_grouped_conv.py
```

CPU-only checks cover the reference implementation, NPU dispatch selection,
and fake-output metadata in `tests/ut/models/test_qwen3_dflash2.py`.

## Example

```python
output = dflash2_grouped_conv(
    hidden_states,
    projected[:, 1],
    base_kernel,
    block_size=8,
    group_size=16,
)
```
