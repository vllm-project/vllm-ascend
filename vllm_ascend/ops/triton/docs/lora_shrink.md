# LoRA BGMV and SGMV Shrink

## Description

- **Function**. Project each token through its selected LoRA A matrix into the existing FP32 buffer. The Punica caller still runs AscendC Expand.
- **Formula**. For an active row `t` with slot `s`, compute `out[t, j] = scale * sum_h(x[t, h] * a[s, j, h])`. Inactive rows retain their previous contents.
- **Algorithm flow**. BGMV uses one reduction per output or a block of rank rows sharing one activation. For sufficiently large batches with one or two slots, it projects a tile through each matrix with FP32 accumulation and selects by device ID. SGMV finds segment starts from device lengths. It uses vector reductions through four tokens and tiled dot products otherwise. Each program owns disjoint output elements.
- **Supported modes**. A3 and A5 graph capture on the direct LoRA path, with Triton installed and native Expand registered. The existing Eager, Torch, single-slot fused and packed paths keep their dispatch. A decode-only graph does not capture Eager prefill.

## Parameters

The Python entry point is [try_lora_shrink](../lora_shrink.py). It returns whether it handled the call. Only SGMV supplies the last two arguments.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Activations, unit inner stride and row stride at least H | FP16 or BF16 | [T, H] |
| a | Input | Contiguous A weights with S slots | Same as x | [S, R, H] or [S, 1, R, H] |
| out | Input/Output | Contiguous caller-owned buffer | FP32 | [T, R] |
| ids | Input | Contiguous adapter IDs or flattened adapter and expert IDs | int64 | [T] or [segments] |
| scale | Attribute | Multiply after reduction | float | Scalar |
| lengths | Input | Contiguous segment lengths, omitted for BGMV | int64 | [segments] |
| max_len | Attribute | Capture-time hint for SGMV tiling | int | Scalar |

## Constraints

- All tensors reside on one NPU. Output must not alias any input. H exceeds R. Supported R values are 1, 2, 4, 8, 16, 32 and 64, including TP-local ranks. Empty input is a no-op.
- The caller supplies slots below S, with negative IDs for disabled rows. Nonnegative active lengths sum to T. Shapes and addresses stay fixed during replay. IDs and lengths may change in place. The dot kernel loops over additional tiles when a segment grows beyond the hint.
- Punica can update fewer segments than it captured. Entries after the live prefix may still contain earlier lengths and start offsets. SGMV sums lengths in blocks of 128 to match native Expand, clips work at T and skips stale segments before matrix multiplication. A replay that needs more segments than the captured metadata capacity needs a different graph.
- Launch dimensions are capped at 65535 programs. Vector BGMV uses a grid-stride loop. Unsupported layouts or grid sizes return false before launch and retain the native implementation. No host read of device routing data is required.
- Hidden size, rank, tile dimensions and the small BGMV dot slot count specialize the kernels. A new combination can incur JIT compilation on first use. Token counts, strides and segment counts are runtime inputs or grid dimensions.

## Origin and Differences

- **Origin**. New Triton implementations of the direct Punica Shrink operations. [lora_ops.py](../../../lora/lora_ops.py) retains the original native calls as the fallback.
- **Differences**. The kernels accept padded input rows, accumulate in FP32 and read changing adapter routes on device. Expand, routing, weight storage and the output allocation are unchanged.

## Test Cases

Run the single-card replay tests on A3 or A5. They compare the projection to a per-adapter FP32 reference, check exact preservation of disabled rows and change the segment boundaries after capture.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_lora_shrink.py
pytest -q tests/ut/lora/test_lora_ops.py
```
