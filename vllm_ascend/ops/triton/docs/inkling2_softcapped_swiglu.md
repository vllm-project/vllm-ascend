# inkling2_softcapped_swiglu

## Description

- **Function**: Fused Inkling 2 softcapped SwiGLU activation with routed weight multiplication and optional symmetric per-token INT8 dynamic quantization. Replaces the multi-op FP32 PyTorch activation chain (and separate `apply_act_quant` pass on `W8A8_DYNAMIC` INT8 experts) in `vllm_ascend/models/inkling2/moe.py` with a single Ascend Triton vector kernel.
- **Formula** (per row `r`, column `c in [0, N)`, computed in FP32):
    - `gate = x[r, c]`, `up = x[r, N + c]` for row-major `x[M, 2N]`
    - `y[r, c] = (gate_cap * tanh(gate / gate_cap) * sigmoid(gate)) * (up_cap * tanh(up / up_cap)) * gamma[r]`
    - `tanh(z)` is evaluated via the identity `2 * sigmoid(2 * z) - 1` with argument clamping to `[-40, 40]` in FP32.
    - When `need_quant=False`: `output[r, c] = cast(y[r, c], x.dtype)`, `scale = None`.
    - When `need_quant=True`: `scale[r] = max(max_c |y[r, c]| / 127, 1e-12)`, `output[r, c] = int8(clamp(round_half_away(y[r, c] / scale[r]), -127, 127))`.
- **Algorithm flow** (processed row by row, independently):
    1. Launch a persistent 1D grid of size `min(M, num_vectorcore)` with `multibuffer=True`, partitioning `M` rows into contiguous per-core ranges (`rows_per_prog = ceil(M / num_progs)`).
    2. When `need_quant=False`, each program tiles columns in `BLOCK_N <= 2048`, computes softcapped SwiGLU and `gamma` scaling in FP32, and stores the `N`-element row in `x.dtype`.
    3. When `need_quant=True` (`N <= 2048`), each program loads, activates, reduces `row_max`, writes the FP32 per-row scale, quantizes to INT8, and stores the `N`-element INT8 row in a single unified-buffer pass.
    4. Inputs outside the Triton eligibility contract (non-NPU device, `HAS_TRITON=False`, FP32 inputs, `fp64` `gamma`, or `need_quant=True` with `N > 2048`) execute an equivalent FP32 PyTorch fallback.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (Triton kernel validated on Atlas A3 `Ascend910_9362`), called from `AscendInkling2MoE.run_experts` in `vllm_ascend/models/inkling2/moe.py`; works in eager and graph-capture modes (runtime `num_rows` without host sync).

## Parameters

> [!NOTE]
> `x`, `gamma`, `gate_cap`, and `up_cap` are required; `need_quant` is optional and defaults to `False`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Concatenated gate and up projections of shape `[num_rows, 2 * N]` | bf16 / fp16 (fp32 via fallback) | ND |
| `gamma` | Input | Per-row routed expert weights of shape `[num_rows]` | fp32 / bf16 / fp16 | ND |
| `gate_cap` | Attribute | Positive softcap bound for the gate branch (`4.0` in Inkling 2 Mini) | fp32 | scalar |
| `up_cap` | Attribute | Positive softcap bound for the up branch (`25.0` in Inkling 2 Mini) | fp32 | scalar |
| `need_quant` | Attribute | Enable fused per-token symmetric INT8 quantization (default `False`) | bool | scalar |
| `output` | Output | Activated (or INT8-quantized) tensor of shape `[num_rows, N]` | int8 if `need_quant` else `x.dtype` | ND |
| `scale` | Output | Per-token FP32 quantization scale `[num_rows]` when `need_quant=True`, else `None` | fp32 / None | ND |

## Constraints

- `x` must be 2D with an even last dimension `2 * N`; `gamma` must be 1D with length `x.shape[0]`.
- `gate_cap` and `up_cap` must be strictly positive.
- Non-contiguous `x` or `gamma` inputs are made contiguous by the wrapper before kernel launch.
- When `num_rows > 1` and row byte stride is not 32-byte aligned, the wrapper pads the internal output row stride to 32 bytes to keep cross-core stores disjoint and slices back to `N` columns. For Inkling 2 Mini (`N = 1152`, TP2 `576`, TP4 `288`), both BF16 and INT8 rows are naturally 32-byte aligned with zero padding overhead.
- `num_rows`, `intermediate_size`, `stride_in`, and `stride_out` are marked `do_not_specialize`, avoiding JIT recompilation across dynamic token counts.
- All-zero rows clamp `scale` to `1e-12` and emit zero INT8 outputs without producing `NaN`.
- `need_quant=True` runs in one UB pass on Triton for `N <= 2048` and falls back to PyTorch for `N > 2048`.

## Origin and Differences

- **Origin**: Developed from scratch for `vllm_ascend/models/inkling2/moe.py` (following the persistent 1D vector-core pattern of `swiglustep.py` and `swiglu_quant.py`).
- **Differences**:
    - Fuses Inkling 2's dual-softcap SwiGLU (`gate_cap`, `up_cap`), per-row router weight `gamma`, and optional per-token INT8 dynamic quantization into a single vector-core kernel launch without materializing FP32 or intermediate BF16 tensors in HBM.
    - Uses contiguous per-core row partitioning for full vector-core occupancy at small batch sizes (e.g. `BS=1`, `M=8`) and guards all-zero activation rows against divide-by-zero `NaN`.

## Test Cases

Single-operator NPU accuracy tests cover Inkling 2 Mini actual shapes (`N = 1152`, TP2 `576`, TP4 `288`, TP8 `144`; `gate_cap = 4.0`, `up_cap = 25.0`) plus the `N = 2560 > 2048` multi-tile / quantized-fallback boundary across `M in {0, 8, 9, 16, 17, 32, 64, 512, 4096}`, both `need_quant=False` and `need_quant=True`, all-zero rows, extreme saturation (`+-100`), and non-contiguous views against an independent FP32 PyTorch reference (`atol=2e-2, rtol=2e-2` for BF16, `atol=5e-3, rtol=5e-3` for FP16, `atol=1` for INT8 quantized outputs).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_inkling2_softcapped_swiglu.py
```
