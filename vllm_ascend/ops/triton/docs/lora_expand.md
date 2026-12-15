# LoRA BGMV and SGMV Expand

## Description

- **Function**. Apply an adapter's B matrix to a Shrink result or embedding and write the requested output slice.
- **Formula**. For each active row `t` with slot `s`, compute `d[t,j] = sum_r(z[t,r] * b[s,j,r])`. Store `d` or `y[t,offset+j] + d` according to `add_inputs`. Compute in FP32 and round only on store.
- **Algorithm flow**. Narrow projections and short segments use vector reductions. Large BGMV batches with one or two slots project tiles for each slot and select by device ID. SGMV reuses one B matrix across a segment. A device loop covers segments that grow after capture. Dot products keep the FP32 input precision.
- **Supported modes**. A3 and A5 eager execution and graph replay. Punica uses the per-token BGMV schedule at capture even when the batch is marked as prefill. The single-card tests also exercise direct SGMV replay. No native LoRA kernels are required.

## Parameters

[try_lora_expand](../lora_expand.py) returns true after handling the operation and false before launch for unsupported inputs. [Punica bindings](../../../lora/triton_ops.py) normalize four-dimensional weights, supply default slice bounds and handle Torch fallback.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| z | Input | Contiguous projected activations | FP32 | [T, R] |
| b | Input | Contiguous B weights | FP16 or BF16 | [S, V, R] or [S, 1, V, R] |
| y | Input/Output | Unit inner stride, non-overlapping rows | FP16, BF16 or FP32 | [T, W] |
| ids | Input | Slot per row or segment | int64 | [T] or [segments] |
| offset | Attribute | First destination column | int | Scalar |
| width | Attribute | Number of columns to write | int | Scalar |
| add_inputs | Attribute | Accumulate if true, replace otherwise | bool | Scalar |
| lengths | Input | Segment lengths for SGMV, absent for BGMV | int64 | [segments] |
| max_len | Attribute | SGMV launch hint | int | Scalar |
| starts | Input | Optional exclusive prefix of lengths for Eager SGMV | int64 | [segments] |

## Constraints

- All tensors share an NPU. The output does not overlap the inputs. R is 8, 16, 32 or 64. Width may be smaller than R. The slice must fit the destination and span at most V columns. The full form uses the common prefix of V and W to handle vocabulary padding.
- A negative ID leaves the row unchanged, including in replacement mode. Valid slots are less than S. Routing tensors are contiguous. The [Shrink metadata contract](lora_shrink.md) applies to replay. Empty projections are no-ops.
- Rank, width, dtype, tile sizes and the small dot kernel's slot count specialize the JIT. The token count, row stride, slice offset and segment count feed runtime arithmetic or the launch grid. Changing slot values or switching between overwrite and accumulation reuses the same kernel. The write mode masks the load of the previous output.

## Small Eager batches

With one to four tokens and rank 8, Punica can combine both projections in one
Triton launch per slice. Each program computes eight FP32 values and reuses
them for up to 512 output columns. The fused call requires contiguous input,
output and stacked weights of the same FP16 or BF16 dtype, H and W per slice
at most 8192, and additive output. It validates every slice before writing.
For a single prefill segment of 5 to 256 tokens the same layout checks
are shared across both projections. Shrink and Expand still run separately
with the live device length, reusing one FP32 scratch slice. Graph capture,
explicit intermediate buffers and unsupported layouts keep the general paths.

## Origin and Differences

- **Origin**. New Triton kernels for the Punica BGMV and SGMV interfaces.
- **Differences**. Both projections read device metadata. Expand uses independent slot and output strides and masks partial tiles. The paired Shrink and Expand entry points never fall through to native LoRA operators on A3 or A5.

## Test Cases

Single-card tests compare the Eager and graph outputs with per-slot FP32 products. The tests include partial tiles, changed routes, both write modes, mixed output types and exact preservation outside the slice.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_lora_expand.py
pytest -q tests/ut/lora/test_punica_npu.py
```
