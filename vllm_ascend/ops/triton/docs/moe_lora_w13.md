# moe_lora_w13_fused_swiglu_quant

## Description

- **Function**: Fuses routed-expert MoE `w13` (`gate_up_proj`) LoRA shrink + expand, SwiGLU activation (with optional clamp limit), and per-row symmetric dynamic INT8 quantization into a single 48-AIV persistent Triton kernel launch, eliminating intermediate `gate_up_out` HBM write-backs and `shrink_out` round-trips.
- **Formula**:
    - For each active row $r < \text{active\_rows}$ with adapter slots $(s_a, s_b)$:
    - If $0 \le s_a < N_a$ and $0 \le s_b < N_b$:
            - $z_0 = x_r A_{0, s_a}^\top$ (FP32); $z_1 = z_0$ when `shared_a=True`, else $z_1 = x_r A_{1, s_a}^\top$ (FP32).
            - $g = \text{cast}_{\text{dtype}}(g_{\text{base}, r} + z_0 B_{0, s_b}^\top)$, $u = \text{cast}_{\text{dtype}}(u_{\text{base}, r} + z_1 B_{1, s_b}^\top)$.
    - Else: $g = g_{\text{base}, r}$, $u = u_{\text{base}, r}$.
    - Optional clamp when `swiglu_limit > 0`: $g = \min(g, L)$, $u = \text{clip}(u, -L, L)$.
    - $a_r = \text{cast}_{\text{dtype}}(g \cdot \sigma(g) \cdot u)$ stored to `act_out[r]` (reused by `w2` LoRA).
    - $\text{scale}_r = \max_j |a_{r, j}| / 127.0$, $q_{r, j} = \text{clip}(\text{nearbyint}(a_{r, j} / \max(\text{scale}_r, \mathbb{1}_{\text{scale}_r = 0})), -127, 127) \in \text{int8}$.
- **Algorithm flow** (processed row by row, independently across 48 persistent AIV programs):
    1. Derive `active_rows` on-device from `group_list` (`cumsum` for `group_list_type=0` or `sum(counts)` for `group_list_type=1`) with zero host synchronization.
    2. Stream `hidden_states[r]` in `BLOCK_H` tiles (`512` when `shared_a=True` or `rank <= 8`, else `256`) to accumulate FP32 shrink vectors `s0` (and `s1` when `not shared_a`).
    3. Load `gate` and `up` halves of `gate_up_out[r]` into UB, apply LoRA expand + dtype-parity rounding, compute SwiGLU, store `act_out[r]`, and compute symmetric dynamic INT8 quantization + scale in-register without re-reading `act_out` from HBM.
- **Supported modes**: Atlas A2 and Atlas A3.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `hidden_states` | Input | Dispatched routed activations `[num_rows, hidden_size]` | `bfloat16`, `float16` | Contiguous 2D (ND) |
| `gate_up_out` | Input | Base expert `w13` GMM output `[num_rows, 2 * inter_size]` | `bfloat16`, `float16` | Contiguous 2D (ND) |
| `w13_a0` | Input | Gate (or shared 3D) LoRA-A stack `[num_a_slots, rank, hidden_size]` | `bfloat16`, `float16` | 3D (ND) |
| `w13_a1` | Input | Up LoRA-A stack `[num_a_slots, rank, hidden_size]` (aliased to `w13_a0` when `shared_a=True`) | `bfloat16`, `float16` | 3D (ND) |
| `w13_b0` | Input | Gate LoRA-B stack `[num_b_slots, inter_size, rank]` | `bfloat16`, `float16` | 3D (ND) |
| `w13_b1` | Input | Up LoRA-B stack `[num_b_slots, inter_size, rank]` | `bfloat16`, `float16` | 3D (ND) |
| `shrink_idx` | Input | Per-row LoRA-A slot index (`-1` skips LoRA) `[num_rows]` | `int64` | Contiguous 1D (ND) |
| `expand_idx` | Input | Per-row LoRA-B slot index (`-1` skips LoRA) `[num_rows]` | `int64` | Contiguous 1D (ND) |
| `group_list` | Input | Per-local-expert row cumsum or count `[num_local_experts]` | `int32`, `int64` | Contiguous 1D (ND) |
| `group_list_type` | Attribute | `0` for cumsum, `1` for per-expert counts | `int` | Scalar |
| `swiglu_limit` | Attribute | Positive clamp limit (`<= 0.0` disables clamping) | `float` | Scalar |
| `shared_a` | Attribute | `True` for 1-slice 3D shared LoRA-A (`s1 = s0`), `False` for distinct 2-slice LoRA-A | `bool` | Scalar |
| `act_out` | Output | SwiGLU output `[num_rows, inter_size]` (preserved for `w2` LoRA) | `bfloat16`, `float16` | Contiguous 2D (ND) |
| `q_out` | Output | Dynamically quantized INT8 activations `[num_rows, inter_size]` | `int8` | Contiguous 2D (ND) |
| `scale_out` | Output | Per-row symmetric quantization scale `[num_rows]` | `float32` | Contiguous 1D (ND) |

## Constraints

- `hidden_states` and `gate_up_out` must be contiguous 2D NPU tensors with matching `num_rows` and dtype in `{bfloat16, float16}`.
- `inter_size = gate_up_out.shape[1] // 2` must satisfy `1 <= inter_size <= 2048`.
- `rank` must be in `{1, 2, 4, 8, 16}` with `max(64, next_pow2(inter_size)) * rank <= 16384` to stay within the 192 KiB AIV UB budget.
- `1 <= group_list.numel() <= 512` and `group_list_type in {0, 1}`.
- Registered via `direct_register_custom_op` with a FakeTensor meta implementation and `AscendTritonJitKernel` warmup (`MoeLoraW13FusedKernel`), supporting `torch.npu.NPUGraph` / ACLGraph capture and replay with zero host synchronization.

## Origin and Differences

- **Origin**: Developed from scratch for `vllm-ascend` quantized MoE LoRA (`W4A8` / `W8A8`).
- **Differences**:
    - Replaces 6 sequential launches (`2x bgmv_shrink` + `2x bgmv_expand_slice` + `npu_swiglu` + `npu_dynamic_quant`) with 1 persistent 48-AIV kernel launch;
    - Supports both 1-slice 3D shared-A (`SHARED_A=True`) and 2-slice 2D (`SHARED_A=False`) MoE LoRA layouts;
    - Keeps `gate_up_out` read-only and computes dynamic INT8 quantization directly in UB.

## Test Cases

```bash
pytest -sv tests/e2e/pull_request/one_card/lora/test_moe_lora_w13_triton.py
```

## Example

- **Operator implementation**: `vllm_ascend/ops/triton/moe_lora_w13.py`
- **Caller integration**: `vllm_ascend/lora/quant_moe.py` (`_try_fused_w13_swiglu_quant`)
- **Warmup integration**: `vllm_ascend/model_executor/warmup/kernel_warmup.py` (`register_moe_lora_w13_warmup_from_runner`)
