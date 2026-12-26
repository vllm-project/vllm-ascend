# fused_vocab_parallel_embedding

## Description

- **Function**: Fuses vocabulary-range masking (original and optional added vocabulary), shard-local row index calculation, embedding table gather, and out-of-range zero-filling into a single Triton kernel for standard tensor-parallel (`tp_size > 1`) `AscendVocabParallelEmbedding` in `vllm_ascend/ops/vocab_parallel_embedding.py`.
- **Formula**: Given flattened token IDs $x_m$ (`m in [0, M)`), shard weight $W \in \mathbb{R}^{V_{\text{shard}} \times H}$, original shard range $[s_{\text{org}}, e_{\text{org}})$, original-vocab padding $p_{\text{org}}$, and optional added shard range $[s_{\text{add}}, e_{\text{add}})$:
    - Let $a_{\text{off}} = s_{\text{add}} - (e_{\text{org}} - s_{\text{org}}) - p_{\text{org}}$.
    - If $s_{\text{org}} \le x_m < e_{\text{org}}$: $r_m = x_m - s_{\text{org}}$, $Y_{m, :} = W_{r_m, :}$.
    - Else if $s_{\text{add}} < e_{\text{add}}$ and $s_{\text{add}} \le x_m < e_{\text{add}}$: $r_m = x_m - a_{\text{off}}$, $Y_{m, :} = W_{r_m, :}$.
    - Otherwise (owned by another TP rank, negative, or out of range): $Y_{m, :} = 0$.
    - Output tensor $Y$ has shape `(*input_.shape, H)` and dtype matching `weight`.
- **Algorithm flow** (processed per `(token, hidden_tile)` work item, independently):
  1. Handle empty shapes (`M == 0` or `H == 0` -> empty output; `weight.shape[0] == 0` -> zero output) without launching a kernel.
  2. Resolve fallback predicates (`HAS_TRITON`, NPU device co-location `weight.device.type == "npu"` and `input_.device == weight.device`, `weight.stride(1) == 1`, `not is_internal_npu_format(weight)`, and device vector-core/UB property query) **before** allocating the fused output tensor; unsupported devices, layouts, or failed device queries fall back directly to `_pytorch_vocab_parallel_embedding` with no duplicate `[M, H]` allocation.
  3. Select `BLOCK_H = min(max(next_power_of_2(H), 128), ub_cap)` where `ub_cap <= 8192` is bounded by `ub_size_bytes // 24`, keeping every standard model hidden dimension `H <= 8192` in a single contiguous vector tile per token (`num_h_tiles == 1`) while tiling wider dimensions cleanly.
  4. Launch a persistent 1D grid of `min(M * num_h_tiles, num_vectorcores)` programs. Each program iterates over assigned tiles in a grid-stride loop, loads `tok = input_ptr[m]` in `int64`, evaluates range predicates and `int64` row stride addresses, gathers `weight[safe_idx, offs_h]` with `mask = (offs_h < hidden_size) & valid, other = 0.0`, and stores into `output[m, offs_h]`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT (A5) Products in eager execution, `torch.compile(..., fullgraph=True, dynamic=True)`, and ACLGraph/NPUGraph capture and replay. Ascend 310P (`HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS`) is excluded at the caller and stays on the PyTorch path. **Hardware validation status**: validated on Ascend 910B4-1 (Atlas A2); Atlas A3 and A5 hardware were not run locally in this PR.

## Parameters

The public wrapper is `fused_vocab_parallel_embedding(...)` in `vllm_ascend/ops/triton/vocab_parallel_embedding.py`, which invokes the registered custom op `torch.ops.vllm.ascend_fused_vocab_parallel_embedding`. All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `input_` | Input | Global token IDs of arbitrary shape `(*batch_shape)` | int32 / int64 | ND (contiguous or non-contiguous; flattened to contiguous 1D if needed) |
| `weight` | Input | Local vocabulary shard embedding table `[V_shard, H]` on the same NPU as `input_` | bf16 / fp16 / fp32 | Contiguous 2D ND (`stride(1) == 1`; non-ND falls back to PyTorch) |
| `org_vocab_start_index` | Attribute | Inclusive start of this rank's original vocabulary range | Python int | scalar |
| `org_vocab_end_index` | Attribute | Exclusive end of this rank's original vocabulary range | Python int | scalar |
| `num_org_vocab_padding` | Attribute | Padding rows between the local original and added vocabulary slices | Python int | scalar |
| `added_vocab_start_index` | Attribute | Inclusive start of this rank's added vocabulary range | Python int | scalar |
| `added_vocab_end_index` | Attribute | Exclusive end of this rank's added vocabulary range (equal to `added_vocab_start_index` when unused) | Python int | scalar |
| return value | Output | Newly allocated shard embedding contribution `(*input_.shape, H)` with out-of-range rows zeroed | same as `weight` | ND |

## Constraints

- **Caller eligibility (`AscendVocabParallelEmbedding._forward_standard` / `AscendUnquantizedEmbeddingMethod`)**: Unquantized embedding layers resolve to `AscendUnquantizedEmbeddingMethod`, which exposes `supports_fused_vocab_parallel_embedding(layer, input_)` and `fused_embedding(layer, input_)`. The fused kernel is dispatched only when `tp_size > 1`, `HAS_TRITON` is true, hardware does not require `HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS` (excluding Ascend 310P), `input_` and `weight` reside on the same NPU device, `input_.dtype in (torch.int32, torch.int64)`, and `weight` is contiguous 2D in `bf16`, `fp16`, or `fp32`. Custom `UnquantizedEmbeddingMethod` subclasses (such as 310P or quantized/custom overrides) and subclasses returning `False` from `supports_fused_vocab_parallel_embedding` stay on `quant_method.embedding(...)`.
- **Device, internal format & device query fallback**: If `HAS_TRITON` is false, `weight.device.type != "npu"`, `input_.device != weight.device`, `weight.stride(1) != 1`, `is_internal_npu_format(weight)` is true, or per-device Triton device property queries (`triton.runtime.driver.active.utils.get_device_properties(device_index)`, cached per device index) fail, the op falls back to `_pytorch_vocab_parallel_embedding` before allocating the fused output tensor.
- **Boundary values**: Out-of-shard and negative token IDs are masked and zero-filled without out-of-bounds memory access. Empty inputs (`M == 0` or `H == 0`) return an empty tensor; empty shards (`weight.shape[0] == 0`) return zeros without launching the kernel.
- **No in-place side effects**: Neither `input_` nor `weight` is mutated; the returned tensor is newly allocated.
- **Graph-mode & recompilation behavior**: Registered via `direct_register_custom_op(..., dispatch_key="PrivateUse1")` with an explicit fake meta implementation so `torch.compile(..., fullgraph=True, dynamic=True)` and ACLGraph/NPUGraph capture trace cleanly. All 10 runtime integer parameters (`hidden_size`, strides, vocab bounds, tile counts) are listed in `do_not_specialize`, and `input_ptr` is listed in `do_not_specialize_on_alignment` so varying batch sizes and unaligned slices (such as `input_ids[1:]`) do not trigger serving-time recompilations. Only compile-time `tl.constexpr` parameters (`HAS_ADDED` and `BLOCK_H`, both fixed by model construction) and tensor dtypes specialize the kernel; no dedicated warmup registration is required because the single model variant compiles during startup warmup.

## Origin and Differences

- **Origin**: Developed from scratch in `vllm-ascend` to fuse the standard tensor-parallel embedding sequence in `AscendVocabParallelEmbedding._forward_standard` (`_mask_input_for_vocab_range` + `.long()` cast + `F.embedding` + `masked_fill_(..., 0)`), which mirrors upstream `vllm.model_executor.layers.vocab_parallel_embedding.VocabParallelEmbedding.forward`.
- **Differences**:
    - **NPU adaptation for performance**: Replaces 4 separate NPU kernels and intermediate HBM allocations/passes (`org_mask`, `masked_input`, `F.embedding` write, `masked_fill_` read-modify-write) with one persistent Triton vector-core kernel sized to `min(total_tiles, num_vectorcores)` and UB-aware single-row tiling (`BLOCK_H`), keeping `int64` index math in registers.
    - **vLLM-Ascend integration**: Registered as a `PrivateUse1` custom op with runtime non-ND (`is_internal_npu_format`) fallback executed prior to output allocation, preserving `torch.compile(fullgraph=True)` and ACLGraph compatibility without host-side format checks in the traced FX graph.

## Test Cases

- **Reference implementation**: `_pytorch_vocab_parallel_embedding` in `vllm_ascend/ops/triton/vocab_parallel_embedding.py` (exact PyTorch mask + `F.embedding` + `masked_fill_`, plus full-table `F.embedding` after TP shard sum).
- **Accuracy criterion**: Pure index-masking and data-movement operator (no floating-point arithmetic); required tolerance is **bit-exact** (`rtol=0, atol=0`, verified via `torch.equal`).
- **Test entry points**:
    - Two-card multi-rank TP=2 E2E test (A2/A3/A5) exercising base/added vocabulary boundaries where added tokens are owned by a single rank (with poisoned padding rows and a rank having no added vocabulary), zero-added-vocab layers, and split added vocab with `num_org_vocab_padding > 0` across real HCCL `all_reduce`:
      ```bash
      pytest -sv tests/e2e/pull_request/two_card/test_vocab_parallel_embedding.py
      ```
    - Single-card NPU E2E accuracy, tile-boundary (`H = 128..9216`), unaligned slice, empty shard, and compiled `AscendVocabParallelEmbedding.forward` FX graph (`ascend_fused_vocab_parallel_embedding` + `all_reduce`, plus non-contiguous fallback) tests:
      ```bash
      pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_vocab_parallel_embedding.py
      ```
    - CPU unit tests covering empty inputs, fake meta implementation, zero-extra-allocation fallback on non-NPU/device-mismatch, internal NPU format, and failed device query, tile sizing, asymmetric single-rank added-vocab TP boundary, and CPU-fallback `fullgraph=True` FX graph compilation + TP reduction verification:
      ```bash
      pytest -sv tests/ut/ops/test_vocab_parallel_embedding.py
      ```

## Example

```python
import torch
from vllm_ascend.ops.triton.vocab_parallel_embedding import fused_vocab_parallel_embedding

weight = torch.randn((4096, 2560), dtype=torch.bfloat16, device="npu")
input_ids = torch.randint(0, 8192, (32,), dtype=torch.int64, device="npu")

output_parallel = fused_vocab_parallel_embedding(
    input_ids,
    weight,
    org_vocab_start_index=0,
    org_vocab_end_index=4096,
    num_org_vocab_padding=0,
    added_vocab_start_index=4096,
    added_vocab_end_index=4096,
)
```
