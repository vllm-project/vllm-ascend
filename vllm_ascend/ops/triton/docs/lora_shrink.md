# LoRA BGMV and SGMV Shrink

## Description

- **Function**. Project each token through its selected LoRA A matrix into the existing FP32 buffer. The Punica caller uses [Triton Expand](lora_expand.md) for the B projection.
- **Formula**. For an active row `t` with slot `s`, compute `out[t, j] = scale * sum_h(x[t, h] * a[s, j, h])`. Inactive rows retain their previous contents.
- **Algorithm flow**. BGMV uses one reduction per output or a block of rank rows sharing one activation. For sufficiently large batches with one or two slots, it projects a tile through each matrix with FP32 accumulation and selects by device ID. SGMV reuses the segment starts computed by Punica. It uses vector reductions through four tokens and tiled dot products otherwise. Each program owns disjoint output elements.
- **Supported modes**. A3 and A5 Eager and graph execution. The existing A3 single-slot packed optimization remains available for eligible same-dtype linear projections.

## Parameters

The Python entry point is [try_lora_shrink](../lora_shrink.py). It returns whether it handled the call. Only SGMV supplies the last three arguments.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Activations, unit inner stride and row stride at least H | FP16 or BF16 | [T, H] |
| a | Input | Contiguous A weights with S slots | Same as x | [S, R, H] or [S, 1, R, H] |
| out | Input/Output | Contiguous caller-owned buffer | FP32 | [T, R] |
| ids | Input | Contiguous adapter IDs or flattened adapter and expert IDs | int64 | [T] or [segments] |
| scale | Attribute | Multiply after reduction | float | Scalar |
| lengths | Input | Contiguous segment lengths, omitted for BGMV | int64 | [segments] |
| max_len | Attribute | Capture-time hint for SGMV tiling | int | Scalar |
| starts | Input | Optional exclusive prefix of lengths for Eager SGMV | int64 | [segments] |

## Constraints

- All tensors reside on one NPU. Output must not alias any input. H exceeds R. Supported R values are 1, 2, 4, 8, 16, 32 and 64, including TP-local ranks. Empty input is a no-op.
- The caller supplies slots below S, with negative IDs for disabled rows. Nonnegative active lengths sum to T. Shapes and addresses stay fixed during replay. IDs and lengths may change in place. The dot kernel loops over additional tiles when a segment grows beyond the hint.
- Punica normally uses SGMV for Eager prefill. At capture it uses the per-token BGMV route so that merging many short segments into a single long segment cannot serialize the work. Padding and retired rows have slot -1. Direct SGMV replay requires fixed metadata capacity. During direct graph capture, or when the caller omits starts, each multi-segment projection computes one exclusive prefix sum on device. Replay can update lengths without refreshing starts. Each tile loads its segment start, clips work at T and skips stale segments.
- Launch dimensions are capped at 65535 programs. Vector BGMV uses a grid-stride loop. Unsupported layouts or grid sizes return false before launch and use the bounded Torch fallback. No host read of device routing data is required.
- Hidden size, rank and tile dimensions determine the reduction layout. The BGMV dot kernel also specializes the slot count to unroll the per-slot loop. Tensor types select the load and store instructions. Changing adapter IDs in place requires no new specialization.

## Eager dispatch

With `VLLM_BATCH_INVARIANT=1`, A3/A5 Punica uses per-token slot IDs for
both prefill and decode. Direct segmented calls derive the row IDs from
the device metadata. The reduction depends on the local weight shape.
For ranks 1, 2 and 4, a vector kernel reduces one output at a time with
a tile set by the hidden size. For ranks 8, 16, 32 and 64, each program
reduces eight rank rows with a fixed hidden-dimension tile of 1024.
Neither schedule switches to a dot product as the batch grows.

For example, a fully sharded column-parallel layer with rank 8 and TP4
uses the rank-2 vector reduction on each device. AllGather assembles
the FP32 results before [Expand](lora_expand.md#small-eager-batches).
Warmup covers per-token projections beyond the maximum sequence count.

During the model runner's startup profile, A3/A5 exercise representative
decode and prefill tile sizes once per observed linear layout. Inactive
IDs preserve the dummy output and routing. This shifts compilation into
initialization. Unseen layouts and operators outside the profiled linear
and sampler paths may still compile on first use.

The linear operation keeps its graph boundary under Dynamo. Eager calls
use vLLM's direct Python entry point. A single segment starts at zero, so
only its current length and slot need to be read on device. The projection
launchers cache up to 256 compiled launch configurations across both
projections. Each call supplies the current tensors and uses the active
stream. Dynamo tracing skips the launcher cache. The cache key includes the
grid, scalar arguments, tensor types, device, pointer alignment and launch
options. A launcher cache miss can reuse an existing Triton binary.

For logits, `warmup_logits` probes 1, 4, 16, 32, 33, 64, 129 and 256 rows
below the profiled batch size. The profile itself covers the actual batch.
With batch invariance disabled, one and two rank-8 rows use the same
vector kernel with 8 and 16 jobs.
Four rows switch to the row-block kernel. Segmented kernels exclude row and
tile counts from specialization. New dtypes, alignments, shapes or tile
choices outside the profiled window can still trigger compilation.

## Origin and Differences

- **Origin**. New Triton implementations of the direct Punica Shrink operations. [Punica bindings](../../../lora/triton_ops.py) use a static-shape Torch fallback when Triton is unavailable or a layout is unsupported.
- **Differences**. The kernels accept padded input rows, accumulate in FP32 and read changing adapter routes on device. [Expand](lora_expand.md) uses the same routing metadata. Graph capture selects the per-token schedule. The stacked weights and output storage are reused.

## Test Cases

Run the single-card replay tests on A3 or A5. The reference selects each
adapter independently and computes the scaled FP32 matrix product. Every
element must pass `atol=1e-5` and `rtol=1e-5`, with exact preservation of
disabled rows. The matrix includes TP-local ranks 1, 2 and 4 and changes
the segment boundaries after capture. A separate batch-invariance test
requires exact FP32 agreement across single-row, 32-row decode and
segmented calls at every supported rank. The [operator accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria)
also bound the maximum FP32 absolute error at 0.01.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_lora_shrink.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_lora_linear.py::test_lora_linear_batch_invariance
pytest -q tests/ut/lora/test_punica_npu.py
```
