# Fused shared-expert decode output gate

## Description

- **Function**: Fuse the shared-expert scalar output-gate linear projection (`hidden_states @ gate_weight.T`), `sigmoid`, elementwise multiplication with `shared`, and optional addition of an already-reduced `routed` MoE output into a single decode-sized Triton kernel. Production caller: `AscendSharedExperts._apply_output_gate` in `vllm_ascend/ops/fused_moe/shared_experts.py` (model-neutral; applies to MoE models with an unquantized local `nn.Linear(H, 1, bias=False)` shared-expert output gate such as Qwen3-Next and Qwen4Exp).
- **Formula**:
    - `fused_shared_expert_gate_mul`: `output[m, h] = cast_dtype(shared[m, h] * cast_dtype(sigmoid(cast_dtype(sum_k(hidden_states[m, k] * gate_weight[0, k])))))`
    - `fused_shared_expert_gate_mul_add`: `output[m, h] = cast_dtype(cast_dtype(shared[m, h] * scale[m]) + routed[m + o, h])`, where `routed` rows past `routed.shape[0]` in an explicit shard contribute `0`.
- **Algorithm flow** (processed row by row, independently):
  1. The Python wrapper checks decode-size eligibility (`1 <= M <= 128`, `1 <= H <= 8192`, contiguous last dimension, matching floating-point dtype/device); ineligible or prefill-sized inputs fall back transparently to PyTorch `F.linear` + `F.sigmoid` (+ shard-safe addition).
  2. One 1-D Triton grid `(rows,)` launches one program per token row, loading `[BLOCK_N]` slices of `hidden_states`, `gate_weight`, and `shared` in FP32 with masking `offs < WIDTH`.
  3. The dot-product logit and `sigmoid` are rounded through `x_ptr.dtype.element_ty` in FP32 with `enable_fp_fusion=False` to match reference low-precision rounding, multiplied with `shared`, optionally added to `routed[row + routed_row_offset]`, and stored to a fresh output buffer.
- **Supported modes**: Model-neutral Triton kernel without device-specific branches. Validated on Atlas A3 (910C) for FP16/BF16/FP32 and ACLGraph replay; Atlas A2 and 950PR/950DT preserve functional parity via the same Triton kernel and PyTorch fallback (independent device benchmarking belongs in per-platform CI).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `hidden_states` | Input | Layer input activations `[M, H]` | FP16/BF16/FP32 | ND; contiguous last dim (`stride(-1) == 1`) |
| `gate_weight` | Input | Unquantized scalar gate weight `[1, H]` | Same as `hidden_states` | ND; contiguous last dim |
| `shared` | Input | Shared-expert output `[M, H]` | Same as `hidden_states` | ND; contiguous last dim |
| `routed` | Input (`mul_add` only) | Already-reduced routed MoE output `[R, H]` | Same as `hidden_states` | ND; contiguous last dim |
| `routed_row_offset` | Optional attribute (`mul_add` only) | `None` requires `R == M`; nonnegative integer selects contiguous shard starting at `routed[offset:]` | Optional `int` | Scalar |
| Return value | Output | Fresh contiguous `[M, H]`; inputs are never mutated | Same as `shared` | ND |

## Constraints

- Eligibility bounds: `FUSED_GATE_MAX_ROWS = 128`, `FUSED_GATE_MAX_WIDTH = 8192`. Inputs outside these bounds (including large prefill batches `M > 128` where Cube GEMM saturates better), strided inner dimensions, quantized gates, biased gates, or TP-sharded gates fall back cleanly to the PyTorch / `shared_expert_gate_add` path with identical semantics.
- Out-of-place, inference-only; inputs are never mutated. Registered as `torch.ops.vllm.fused_shared_expert_gate_mul` and `torch.ops.vllm.fused_shared_expert_gate_mul_add` with matching FakeTensor meta implementations for `torch.compile` / ACLGraph capture.
- When `routed_output` is pending, the caller (`AscendSharedExperts._apply_output_gate`) waits on the routed-ready event before invoking `fused_shared_expert_gate_mul_add`, preserving routed-vs-shared overlap.

### Compilation, specialization, and warmup

- **Constexpr keys**: `WIDTH` (`H`), `BLOCK_N` (`next_power_of_2(H)`), and `HAS_ROUTED` (`False` for `mul`, `True` for `mul_add` inside the unified `_fused_shared_gate_kernel`). For a fixed model hidden width (e.g., `H=2048` on Qwen4-35B-A3B or `H=2560` on Qwen4Exp), `WIDTH` and `BLOCK_N` are invariant across all decode batch sizes `M in [1..128]`.
- **Runtime `do_not_specialize`**: Row strides (`stride_xm`, `stride_sm`, `stride_rm`, `stride_om`), `routed_rows`, and `routed_row_offset` are marked in `do_not_specialize` so changing batch size, padded tensor views, or TP shard offsets never triggers Triton JIT recompilation.
- **Grid-only variation**: `rows` (`M`) only affects the 1-D launch grid `(rows,)` and is not passed as a scalar argument, resulting in **1 compiled binary per `(dtype, H)`** across all decode shapes.
- **Warmup**: No separate warmup registration is required; model warmup / ACLGraph capture compiles the single `(dtype, H)` specialization once during startup, with zero runtime recompilations during serving. Persistent workspace: N/A.

## Origin and Differences

- **Origin**: Developed in vLLM Ascend as a model-neutral shared-MoE decode primitive (building on the rounding conventions of `shared_expert_gate_add`).
- **Differences**:
    - Fuses the `1 x H` gate projection (`F.linear`), `sigmoid`, elementwise multiply, and optional routed addition into 1 Triton launch instead of 3–4 separate launches per MoE layer.
    - Preserves FP32 accumulation with input-dtype intermediate rounding (`enable_fp_fusion=False`) and supports replicated-weight TP sharding (`routed_row_offset`).
    - Automatically falls back to Cube `F.linear` for prefill batches (`M > 128`) where GEMM saturates better.

## Test Cases

Accuracy follows the repository dtype-specific quality bar (`assert_dcp_close`: BF16 `rtol=atol=2^-6`, FP16 `2^-9`, FP32 `rtol=2^-10, atol=2^-16`, `>=99%` pass rate and bounded max absolute error).

```bash
# Single-card NPU accuracy, shard, prefill-fallback, and NPUGraph replay tests:
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_shared_expert_gate.py

# CPU unit tests (eligibility, dispatch, FakeTensor, prefill fallback, CPU-safe npu mock):
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_fused_shared_expert_gate.py
```
