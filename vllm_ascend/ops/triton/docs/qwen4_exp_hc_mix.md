# Qwen4Exp HC combine and mix

## Description

`AscendTextGatedResidual.combine_and_mix` calls `try_hc_combine_mix`
for a full 4096-row prefill chunk. This inference path updates the residual,
normalizes four streams independently, projects the result, and returns
the mixed block input and the next set of injection weights. All operations
run in one mixed Cube and Vector launch.

For each row, let `x` have four streams of 2048 elements. Let `w` be the
four final injection weights and `b` the previous block result. The
following pseudocode uses FP32 arithmetic and explicit BF16 boundaries.

```text
r[c] = bf16(x[c] + b * w[c])
inv[c] = 1 / sqrt(mean(square(r[c])) + 1e-6)
n[c] = bf16((r[c] * inv[c]) * (1 + gamma[c]))
d = bf16(flatten(n) @ down.T) / 4
low = bf16(silu(d[:256]))
injection = bf16(2 * sigmoid(d[256:260]))
gate = bf16(low @ up.T)
mixed = bf16(sum_c(n[c] * sigmoid(gate[c]) / 4))
```

## Parameters

| Tensor | Direction | Shape | Dtype |
|---|---|---|---|
| residual | input | 4096 × 8192 | BF16 |
| block_output | input | 4096 × 2048 | BF16 |
| injection | input | 4096 × 4 | BF16 |
| gamma | input | 8192 | FP32 |
| down | input | 272 × 8192 | BF16 |
| up | input | 8192 × 256 | BF16 |
| combined | output | 4096 × 8192 | BF16 |
| mixed | output | 4096 × 2048 | BF16 |
| next_injection | output | 4096 × 4 | BF16 |

## Constraints

All tensors must have dense ND storage, zero storage offset and the same
NPU device. The merged down weight includes twelve padding rows. Its first
256 rows hold the low-rank projection, and the next four hold the gates.
The model checks four streams, rank 256, per-stream normalization and
epsilon 1e-6. Other shapes, dtypes, devices, compiler versions, partial
rows, missing injection weights and Dynamo tracing retain the original
[combine](qwen4_exp_hc_combine_final.md) and mix dispatch. No inputs are
modified. The wrapper returns `None` when ineligible.

Only Ascend910_9382 with triton-ascend 3.6.0.post3 is enabled. The TLA
module uses private A3 UB instructions and a Cube multiply with explicit
BF16 Fixpipe output. The JIT key includes the private IR. The subblock
binding pass must be skipped because the kernel selects both vector
subblocks itself. The kernel compiles lazily for one shape. Toolchain
upgrades require checking the generated stores and replaying the device
tests before expanding the version guard.

## Origin and Differences

The baseline runs a residual update followed by CANN TextGatedResidual.
The TLA kernel distributes 64 tiles of 64 rows across 24 Cube groups with
two vector subblocks each. Each group handles its own tiles. The first
stage updates and normalizes the residual and performs the down projection.
The second stage computes SiLU, injection and the up projection for the
previous tile. The third mixes the tile from two iterations earlier. Four
block flags coordinate the producers and consumers. The last two iterations
drain the pipeline.

Each subblock loads the injection weights of 32 rows together. The up
projection retains its 64 × 256 input in L1 across 32 output tiles. The
kernel still uses 4096 × (8192 + 272 + 256 + 8192) BF16 elements of
temporary global memory for the normalized rows, down results, activated
values and gates. The four views share a 132.125 MiB allocation.

## Test Cases

The CPU test checks shape, dtype, device, layout and ABI exclusions. The
NPU test compares all three BF16 results with a Triton row-pair combine
followed by CANN TextGatedResidual. It checks zero rows, nonuniform weights,
changed input during graph replay and NaNs in unused padding channels.

```bash
pytest -q tests/ut/ops/test_qwen4_exp_hc.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_moe_tiling.py
```

## Example

The model owns the configuration checks and fallback. For an isolated
operator test with the inputs from the table, call the guarded wrapper.

```python
from vllm_ascend.ops.triton.qwen4_exp.hc import try_hc_combine_mix

result = try_hc_combine_mix(residual, block_output, injection, gamma, down, up)
if result is not None:
    combined, mixed, next_injection = result
```
