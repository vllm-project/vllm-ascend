# LoRA BGMV and SGMV Expand

## Description

- **Function**. Apply an adapter's B matrix to a Shrink result or embedding and write the requested output slice.
- **Formula**. For each active row `t` with slot `s`, compute `d[t,j] = sum_r(z[t,r] * b[s,j,r])`. Store `d` or `y[t,offset+j] + d` according to `add_inputs`. Compute in FP32 and round only on store.
- **Algorithm flow**. Narrow projections and short segments use vector reductions. Large BGMV batches with one or two slots project tiles for each slot and select by device ID. SGMV reuses one B matrix across a segment. A device loop covers segments that grow after capture. Dot products keep the FP32 input precision.
- **Batch invariance**. With `VLLM_BATCH_INVARIANT=1`, BGMV and SGMV use dot products for rank 16 or higher and slices at least 512 columns wide. Other shapes use vector reductions. This choice stays fixed when requests are split or reordered. Eligible rank-eight Eager calls with up to four rows share the Shrink reduction used by segmented prefill.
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
- On A5 the SGMV dot kernel uses `enable_dynamic_cv_pipeline=False`. When a segment grows beyond the launch hint, a program can process several output tiles. With dynamic Cube/Vector pipelining, later tiles can lose the previous output during accumulation. The vector and BGMV kernels keep their default compiler options.

## Warmup and dispatch

The A3/A5 Punica wrapper selects Triton for general dense LoRA projections.
Eligible A3 single-slot packed layers retain their existing fast path.
Unsupported projections use the bounded Torch fallback. Fully sharded layers
keep the collective between Shrink and Expand. Prompt scoring and sampler
row selection belong to the caller.

The [Shrink warmup](lora_shrink.md#eager-dispatch) also covers the paired
Expand kernels. A sampler profile with at least 64 rows additionally exercises
one vector row because large batches can select the dot kernel. Vector kernels
use runtime row and tile counts. Dot kernels specialize tile dimensions, and
the fused Eager kernel specializes both projection widths. Tensor types,
alignment and compiler options can affect binary reuse.

## Batch-invariant scheduling

For wide A3 BGMV dot products with at least 32 rows and at most four slots,
the kernel can write each slot's unrounded projection into contiguous FP32
tiles. A second kernel selects by the live token indices and performs the
masked add or overwrite. The intermediate is capped at 32 MiB per call.
Larger tensors keep the per-token dot schedule. Both schedules use the same
rank reduction, including when a batch crosses the memory limit.

For segmented vector projections, up to eight consecutive tokens in the
same segment share a weight tile. The device lengths control the final
partial tile and can change on replay.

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

Single-card tests compute per-slot FP32 products, apply the write mode and
round once to the output dtype. The fixtures use exactly representable values
and require exact equality, including disabled rows and columns outside the
slice. They cover repeated replay with changed segment lengths and a two-slot
Qwen3.5-27B TP4 projection (5120 → 8 → 4352) through Punica. Unexpected Torch
fallback fails the test. The sampler test rejects further JIT compilation
when a 288-row profile is followed by two rank-8 rows or four rank-16 rows.
For general floating-point inputs, apply the [per-dtype tolerances and maximum error limits](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_lora_expand.py
pytest -q tests/ut/lora/test_punica_npu.py
```
