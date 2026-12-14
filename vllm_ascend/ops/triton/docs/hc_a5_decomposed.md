# qwen4_exp_hc_a5_decomposed

## Description

- **Function**: Full-core decomposed HyperConnection (`TextGatedResidual`) execution on Atlas A5 (28 AIC / 56 AIV) for Qwen4Exp decoder layers. Replaces the 16-AIC/32-AIV-limited CANN `TextGatedResidual` call across both eager prefill (`M = 1..2048+`) and ACLGraph decode (`M = 1..256`) using two full-core ND `MatMulV3` (`F.linear`) projections and four 1D-DMA Triton glue kernels with zero duplicate NZ weight buffers.
- **Formula**:
  For multi-stream hidden states $X \in \mathbb{R}^{M \times (C \cdot H)}$ (`C = 4`, `H = 2048`), norm affine $\gamma \in \mathbb{R}^{C \cdot H}$ (FP32), down+gate projection $W_{\text{down}}$ (`[r + C (+ pad), C*H]`, `r = 256`), and up projection $W_{\text{up}}$ (`[C*H, r]`):
  1. **Optional fused combine** (`combine_and_mix` path):
     $$X'_{m, sH+h} = X_{m, sH+h} + \text{inj}_{m, s} \cdot B_{m, h} \quad (\text{or } X_{m, sH+h} + B_{m, h} \text{ if } \text{inj} \text{ is None})$$
  2. **Grouped Gemma RMSNorm** (independent per stream $s \in [0, C)$, with UB-resident $\gamma$):
     $$\hat{X}_{m, sH+h} = \frac{X'_{m, sH+h}}{\sqrt{\frac{1}{H}\sum_{j=0}^{H-1}(X'_{m, sH+j})^2 + \epsilon}} \cdot (1 + \gamma_{sH+h})$$
  3. **Down projection + fused SiLU & final injection**:
     $$Z = \hat{X} W_{\text{down}}^T, \quad u = \frac{Z_{:, :r}}{C}, \quad A = u \cdot \sigma(u), \quad \text{inj}_{\text{out}} = 2 \cdot \sigma\!\left(\frac{Z_{:, r:r+C}}{C}\right)$$
  4. **Up projection + gated stream reduction**:
     $$G = A W_{\text{up}}^T, \quad Y_{m, h} = \frac{1}{C}\sum_{s=0}^{C-1} \sigma(G_{m, sH+h}) \cdot \hat{X}_{m, sH+h}$$
- **Algorithm flow** (4 opaque custom-op Triton kernels + 2 ND `F.linear` calls):
  1. `_grouped_gemma_rmsnorm_ubgamma_kernel` (`mix`) or `_hc_combine_final_norm_ubgamma_kernel` (`combine_and_mix`): launches `min(num_aiv // HC, M) * HC` programs; each AIV core owns one stream `s = pid % HC`, loads its 8 KiB FP32 $\gamma$ slice once into UB registers outside the token loop, and streams contiguous `H`-element 1D DMA tiles.
  2. `F.linear(xn, w_down_merged)`: utilizes all 28 AIC cores on ND weights directly (accepting padded output rows without slicing).
  3. `_hc_silu_and_inj_1d_kernel`: persistent 1D-DMA kernel computing low-rank scaled SiLU and final injection weights in one launch.
  4. `F.linear(low, w_up)`: utilizes all 28 AIC cores on ND weights directly.
  5. `_hc_gate_mix_1d_kernel`: persistent 1D-DMA kernel reducing all `HC` streams (`BLOCK=512` for small decode `M <= 16`, `BLOCK=2048` for prefill `M > 16`).
- **Supported modes**: Atlas A5 (gated by `HardwareCapability.QWEN4EXP_HC_DECOMPOSED_TEXTGR`, enabled on `AscendDeviceType.A5`; Atlas A2 and Atlas A3 retain the existing `AscendTextGatedResidual` path).

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `hidden_states` | Input | Multi-stream residual tensor `[M, C*H]`. | `bfloat16`, `float16` | `ND` (unit inner stride) |
| `prev_block_output` | Input | Pending block output `[M, H]` for `combine_and_mix`. | `bfloat16`, `float16` | `ND` (unit inner stride) |
| `prev_injection` | Input | Optional final per-stream injection weights `[M, C]` for `combine_and_mix`, or `None`. | `bfloat16`, `float16`, or `None` | `ND` |
| `w_down_merged` | Input | Down (or merged down+gate+pad) linear weight `[r (+ C + pad), C*H]`. | `bfloat16`, `float16` | `ND` |
| `w_up` | Input | Up linear weight `[C*H, r]`. | `bfloat16`, `float16` | `ND` |
| `gamma` | Input | Derived FP32 grouped Gemma RMSNorm affine `[C*H]`. | `float32` | `ND` |
| `lowrank` | Attribute | HyperConnection bottleneck dimension `r` (power of two, e.g. `256`). | `int` | Scalar |
| `hc_count` | Attribute | Number of HyperConnection streams `C` (power of two, e.g. `4`). | `int` | Scalar |
| `eps` | Attribute | RMSNorm numerical stability epsilon. | `float` | Scalar |
| `use_combine` | Attribute | Whether this mixer produces final injection weights for the next block. | `bool` | Scalar |
| `updated_hidden`, `mixed`, `injection` | Output | Updated residual `[M, C*H]`, mixed block input `[M, H]`, and optional final injection `[M, C]`. | `bfloat16`, `float16` | `ND` |

## Constraints

- Dispatched only when `get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_HC_DECOMPOSED_TEXTGR)` (automatically disabled when `VLLM_BATCH_INVARIANT` is enabled), `hidden_states.device.type == "npu"`, `hidden_states.ndim == 2`, `hidden_states.dtype in (bfloat16, float16)`, `hc_count > 0` is a power of two, `512 <= hidden_size <= 4096` is a power of two, `0 < lowrank <= 1024` is a power of two, and `hidden_states.shape[-1] == hc_count * hidden_size`.
- Runtime token count `M` and row strides are marked `do_not_specialize`; all four Triton glue ops are registered via `direct_register_custom_op(..., dispatch_key="PrivateUse1")` with fresh-output `fake_impl` hooks, ensuring zero serving recompilations across dynamic `M` and compatibility with both `FULL_DECODE_ONLY` and `FULL_AND_PIECEWISE` graph compilation.
- Consumes existing ND linear weights directly without allocating private NZ weight copies or altering checkpoint/sleep reload invariants.

## Specialization and Compilation Analysis

### White-Box Parameter Specialization Table

| Parameter | Kind | Compile-Time Cardinality | Rationale |
| --- | --- | --- | --- |
| `M` | Runtime (`do_not_specialize`) | 1 (dynamic) | Eliminates serving recompilations across varying prefill and decode token counts |
| `stride_x`, `stride_y`, `stride_res`, `stride_blk`, `stride_inj`, `stride_out`, `stride_xn`, `stride_in`, `stride_low`, `stride_g`, `stride_o` | Runtime (`do_not_specialize`) | 1 (dynamic) | Handles strided 2D row layouts without recompiling while keeping inner unit stride contiguous for 1D DMA |
| `H`, `HC`, `R`, `EPS` | `tl.constexpr` | Fixed per model (e.g., `H=2048`, `HC=4`, `R=256`, `EPS=1e-6`) | Model-static geometry enabling UB-resident gamma loading and static stream unrolling (`tl.static_range`) |
| `HAS_INJ` | `tl.constexpr` | 2 (`True` / `False`) | Dead-code eliminates optional injection math when `prev_injection` is `None` or `use_combine=False` |
| `BLOCK` (`_hc_gate_mix_1d_kernel`) | `tl.constexpr` | 2 (`512` for `M <= 16`, `min(H, 2048)` for `M > 16`) | Balances AIV occupancy on small decode batches against wide 1D DMA bursts on prefill; both tiles compute identical left-to-right stream reductions |

### Black-Box Compilation Count Verification

| Kernel (`C=4, H=2048, r=256, BF16, use_combine=True`) | Dynamic `M` Sweep | Startup Compiles | Serving Recompiles |
| --- | --- | --- | --- |
| `_grouped_gemma_rmsnorm_ubgamma_kernel` | `1, 3, 8, 16, 33, 128, 512, 982` | 1 | 0 |
| `_hc_combine_final_norm_ubgamma_kernel` | `1, 3, 8, 16, 33, 128, 512, 982` | 1 | 0 |
| `_hc_silu_and_inj_1d_kernel` | `1, 3, 8, 16, 33, 128, 512, 982` | 1 | 0 |
| `_hc_gate_mix_1d_kernel` | `1, 3, 8, 16, 33, 128, 512, 982` | 2 (`BLOCK=512` / `2048`) | 0 |

## Origin and Differences

- **Origin**: Developed for Atlas A5 Qwen4Exp HyperConnection execution in `vllm_ascend/models/qwen4_exp/hc_fused.py`.
- **Differences**:
    - Unlike the CANN `TextGatedResidual` AscendC operator (which caps utilization at 16 AIC / 32 AIV on A5), this path executes both low-rank GEMMs on all 28 AIC cores via `F.linear` on existing ND weights and runs UB-resident-gamma 1D-DMA Triton glue across all 56 AIV cores.
    - Fuses `combine_final` directly into `GroupedGemmaRMSNorm` on `combine_and_mix` boundaries, eliminating 80 separate `combine_final` launches per step while preserving final injection semantics (`2 * sigmoid(logit / hc_count)`).

## Test Cases

> [!NOTE]
> **Test Case Instructions**
>
> - Single-operator accuracy, NPUGraph, and zero-recompilation tests are placed under `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_a5_decomposed.py`.
> - CPU dispatch, non-A5 fallback, and FakeTensor shape tests are placed under `tests/ut/ops/test_hc_a5_decomposed.py`.
> - Uses Qwen4-35B-A3B production dimensions (`C = 4`, `H = 2048`, `r = 256`, `BF16`, `M = 1..2048`, plus `FP16` and `H = 4096` UB upper bound) compared against the FP32 PyTorch golden reference and `cann_ops_transformer.text_gated_residual` + `combine_final`.
> - **Precision gates**: `combine_final` residual output enforces exact `torch.equal`; decomposed `mix` and `combine_and_mix` outputs enforce the Triton dual-gate threshold (`BF16`: `rtol = atol = 2^-6 = 0.015625`, `>= 99%` elements within tolerance and `max_abs <= 1.0`; `FP16`: `rtol = atol = 2^-9 = 0.001953125`, `>= 99%` elements within tolerance and `max_abs <= 0.1`).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_a5_decomposed.py
pytest -sv tests/ut/ops/test_hc_a5_decomposed.py
```

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.hc_a5_decomposed import (
    a5_decomposed_hc_combine_and_mix,
    a5_decomposed_hc_mix,
)

# mix() on multi-stream hidden states [M, C * H]
updated_hidden, mixed, injection = a5_decomposed_hc_mix(
    hidden_states,
    w_down_merged,
    w_up,
    gamma,
    lowrank=256,
    hc_count=4,
    eps=1e-6,
    use_combine=True,
)

# combine_and_mix() fusing pending block output [M, H] and injection [M, C]
updated_hidden, mixed, injection = a5_decomposed_hc_combine_and_mix(
    hidden_states,
    prev_block_output,
    prev_injection,
    w_down_merged,
    w_up,
    gamma,
    lowrank=256,
    hc_count=4,
    eps=1e-6,
    use_combine=True,
)
```
