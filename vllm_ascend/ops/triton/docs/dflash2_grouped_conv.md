# dflash2_grouped_conv

## Description

- **Function**: Performs DFlash2 two-tap grouped causal convolution over per-request draft query blocks (`[B * block_size, hidden_size]`).
- **Implementation**:
    - `vllm_ascend/ops/triton/spec_decode/dflash2_grouped_conv.py` defines `_ascend_dflash2_grouped_conv_taps2_kernel` and registers custom op `torch.ops.vllm.ascend_dflash2_grouped_conv`.
    - `vllm_ascend/models/qwen3_dflash2.py` (`DFlashGroupedConv._convolve`) dispatches to `ascend_dflash2_grouped_conv` with automatic fallback to upstream `dflash2_grouped_conv` when shapes fall outside the fast-path constraints (`taps == 2`, power-of-2 `num_groups` and `group_size`, `hidden_size <= 4096`, `block_size <= 16`, contiguous last dim, NPU device).
- **Formula**:
    - For each request block `blk` and intra-block position `pos in [0, block_size)` (`row = blk * block_size + pos`), group `g`, channel `c = g * group_size + s`:
    `out[row, c] = (base[0, c] + delta[row, 0, g]) * x[row, c] + I(pos >= 1) * (base[1, c] + delta[row, 1, g]) * x[row - 1, c]`,
    accumulated in FP32 and cast back to `x.dtype`.
- **Algorithm flow**:
  1. Launch 1D grid `(cdiv(num_rows, block_size),)`, one program per request block (with `HAS_TAIL` bounds guard when `num_rows % block_size != 0`).
  2. Load `base[0]` and `base[1]` once per program as contiguous `[NUM_GROUPS, GROUP_SIZE]` tiles into UB.
  3. Loop statically over `pos in [0, BLOCK_SIZE)`: load `x[row]` contiguously, load `delta[row, tap]` as a contiguous 1D `[NUM_GROUPS]` vector (eliminating upstream CUDA indirect `channels // GROUP_SIZE` gather), broadcast across `GROUP_SIZE` in UB, accumulate FMA in FP32, store `out[row]`, and carry `x_cur` in registers as `prev_x` for `pos + 1`.
- **Supported modes**: Atlas A2, Atlas A3, and Ascend 950. Validated on Atlas A3 (50-op in-ACLGraph kernel time, `H=2048, G=16, taps=2`, bf16): `0.0` bitwise max abs diff vs upstream Triton across all shapes; `8.2x` speedup at `N=64, block_size=8` (`6.78` vs `55.66 us`), `8.0x` at `N=64, block_size=7` (`6.41` vs `51.04 us`), and `22.2x` at `N=256, block_size=8` (`8.58` vs `190.55 us`).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Draft hidden states `[num_rows, hidden_size]` | `bfloat16` / `float16` | ND |
| `delta` | Input | Per-token per-group dynamic deltas `[num_rows, taps, num_groups]` | `bfloat16` / `float16` | ND |
| `base` | Input | Static base kernel weights `[taps, hidden_size]` | `bfloat16` / `float16` | ND |
| `block_size` | Attribute | Number of query slots per request block | `int` | Scalar |
| `group_size` | Attribute | Channels per delta group | `int` | Scalar |
| `out` | Output | Convolved hidden states `[num_rows, hidden_size]` | Same as `x` | ND |
