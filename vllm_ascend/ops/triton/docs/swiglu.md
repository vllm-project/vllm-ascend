# swiglu

## Description

- **Function**: Computes the dense SwiGLU activation `silu(x[..., :N]) * x[..., N:]` for a row-major tensor whose last dimension concatenates the gate and up halves. It replaces the CANN `SwiGlu` operator (`torch_npu.npu_swiglu`) inside `AscendSiluAndMul.forward_oot` for BF16/FP16 activations on the dense MLP path (and shared-expert MLPs that use `SiluAndMul`).
- **Formula**:
    - For each row `m` and column `n` (`0 <= n < N`):
        - `gate = x[m, n]`, `up = x[m, N + n]`
        - `out[m, n] = (gate * sigmoid(gate)) * up`
    - All arithmetic is evaluated in FP32 and rounded once to the input dtype (`bfloat16` / `float16`), matching `torch_npu.npu_swiglu` bit for bit.
- **Algorithm flow** (processed tile by tile, independently):
  1. Flatten leading dimensions to `M = prod(x.shape[:-1])` rows of `2N` columns; allocate a contiguous `[M, N]` output.
  2. Launch a 2D grid `(cdiv(N, BLOCK_N), cdiv(M, BLOCK_M))` with `BLOCK_M = 16`, `BLOCK_N = 256`.
  3. Each program loads the `BLOCK_M x BLOCK_N` tile of the gate half (`x[m, n]`) and the matching tile of the up half (`x[m, N + n]`), masks out-of-range rows and columns, computes `(gate * sigmoid(gate)) * up` in FP32, and stores the tile to `out[m, n]`.
  4. `num_tokens` is a runtime argument marked `do_not_specialize`; the grid dimensions follow the runtime token count, so one compiled variant per `(dtype, N)` serves both decode and prefill.
- **Supported modes**: Atlas A2 and Atlas A3 (the same Triton kernel path; accuracy and performance in this PR were validated on Atlas A3, Atlas A2 and 950PR&950DT validation is N/A), eager and ACL graph capture. The operator is also registered as `torch.ops.vllm.swiglu_triton` (`PrivateUse1`) so compiled models treat the Triton launch as an opaque custom op. When Triton is unavailable, or the input is not contiguous / not BF16 or FP16, `AscendSiluAndMul.forward_oot` falls back to `torch_npu.npu_swiglu`. 310P keeps its `AscendSiluAndMul310` override and is unaffected.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Concatenated gate/up activations `[..., 2N]`, contiguous | bfloat16 / float16 | ND |
| `out` | Output | SwiGLU result `[..., N]`, contiguous | same as `x` | ND |
| `num_tokens` | Input (attribute) | Flattened row count `M = prod(x.shape[:-1])` | int32 | scalar |
| `HALF` | Input (attribute) | Output width `N = x.shape[-1] // 2` (`constexpr`) | int32 | scalar |
| `BLOCK_M` | Input (attribute) | Token tile height, fixed at 16 (`constexpr`) | int32 | scalar |
| `BLOCK_N` | Input (attribute) | Column tile width, fixed at 256 (`constexpr`) | int32 | scalar |

## Constraints

- `x` must have at least one dimension, an even last dimension, and be contiguous; leading dimensions may be arbitrary (1D, 2D, 3D, ...).
- Contiguous views with any storage offset are accepted and verified bit-exact. Triton specializes on pointer alignment: 16-byte-aligned activations (normal linear-layer outputs) share the warmed variant, while a misaligned view compiles a separate variant on first use.
- `N` does not need to be a multiple of `BLOCK_N` or 32 bytes: tail tiles are masked, and values are verified bit-exact for shapes such as `N = 1000`, `1152`, `64`.
- Empty inputs (`M == 0` or `N == 0`) return an empty tensor without launching a kernel.
- `num_tokens` is dynamic and not specialized; `HALF`, `BLOCK_M`, `BLOCK_N` are compile-time constants, so only one variant per `(dtype, N)` is compiled per process.
- Supported in ACL graph capture; the same compiled variant replays across graph replay.

## Origin and Differences

- **Origin**: Written from scratch for vLLM-Ascend as a drop-in replacement for the `SiluAndMul` activation (`vllm/model_executor/layers/activation.py`, native formula `F.silu(x[..., :d]) * x[..., d:]`) and the CANN `SwiGlu` operator (`torch_npu.npu_swiglu`).
- **Differences**:
    - NPU adaptation for performance: CANN `SwiGlu` assigns one row block per program and spends most of its small-batch device time in scalar address setup and MTE2 waits (8.75 us at `16 x 9216`, 11.35 us at `16 x 12288` on A3). The Triton kernel tiles both tokens and columns, uses `multibuffer` and FP32 math, and runs in 3.19 us at `16 x 9216` and 3.57 us at `16 x 12288` (2.7x-3.2x faster) while staying slightly ahead at prefill sizes (`1032 x 9216`: 34.78 us vs 36.03 us; `8192 x 9216`: 377.58 us vs 384.96 us).
    - Modified for vllm-ascend integration: registered as an `AscendTritonJitKernel` warmup wrapper whose keys are derived from the model's `intermediate_size` / `shared_expert_intermediate_size`, so the kernel is precompiled during model construction and does not compile inside ACL graph capture.

## Test Cases

Single-operator accuracy test uses real inference shapes (Qwen3-8B dense MLP `N = 12288`, Qwen3.5-4B dense MLP `N = 9216`, decode and prefill token counts), FP16 inputs, masked tail widths, 3D inputs, extreme magnitudes, empty inputs and ACL graph replay. The output is compared exactly against both the FP32 reference rounded to the input dtype and `torch_npu.npu_swiglu` (the kernel is bit-exact on A2/A3, so the tolerance is `rtol = 0, atol = 0`).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_swiglu.py
```

Warmup registration and compile-key coverage are covered by CPU unit tests:

```bash
pytest -q tests/ut/model_executor/warmup/test_jit_warmup_swiglu.py
```

## Example

```python
import torch
from vllm_ascend.ops.triton.activation.swiglu import swiglu_triton

x = torch.randn(16, 2 * 9216, dtype=torch.bfloat16, device="npu")
out = swiglu_triton(x)  # [16, 9216], bit-exact with torch_npu.npu_swiglu(x)
out = torch.ops.vllm.swiglu_triton(x)  # same operator through the custom-op boundary
```
