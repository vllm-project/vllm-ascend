# hierarchical_lm_head (`selected_logits`)

## Description

- **Function**: Fused sparse dot product for `vllm.model_executor.layers.hierarchical_lm_head.HierarchicalLMHead` (Gemma4 / NemotronH MTP with `use_ordered_embeddings=True`). Avoids materializing `[T, K, H]` gathered weights and `@torch.compile` cold compilation on Ascend NPUs.
- **Formula**:
  $$\mathrm{out}[t, k] = \operatorname{cast}_{\mathrm{dtype}}\!\left(\sum_{h=0}^{H-1} \operatorname{fp32}(W[\mathrm{sel}[t, k], h]) \cdot \operatorname{fp32}(\mathrm{hidden}[t, h])\right)$$
- **Algorithm flow**: Partition `T * cdiv(K, BLOCK_K)` tiles across a persistent 1D grid of `min(total_blocks, get_vectorcore_num())` vector-core programs; cast `sel` indices to `int64`; accumulate FP32 dot products over an unmasked main loop of full `BLOCK_H` tiles followed by a single masked tail tile when `H % BLOCK_H != 0`; cast to `hidden.dtype` on store.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products; eager execution and ACL Graph replay.

## Parameters

| Parameter | Direction | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| `lm_head_weights` | Input | Vocabulary weight matrix `[V, H]` | `float32`, `float16`, `bfloat16` | 2D arbitrary stride (`stride(1) == 1` fast path) |
| `sel` | Input | Selected row indices `[T, K]` | `int32`, `int64` | 2D arbitrary stride (`stride(1) == 1` fast path) |
| `hidden` | Input | Draft hidden states `[T, H]` | `float32`, `float16`, `bfloat16` | 2D arbitrary stride (`stride(1) == 1` fast path) |
| `return` (`out`) | Output | Sparse logits `[T, K]` matching `hidden.dtype` and `hidden.device` | Same as `hidden` | 2D contiguous (`ND`) |

## Constraints

- **Shapes**: 2D inputs with `hidden.shape[0] == sel.shape[0] == T` and `lm_head_weights.shape[1] == hidden.shape[1] == H`. `T == 0` or `K == 0` returns an empty `[T, K]` tensor; `H == 0` returns zeros.
- **Index range guarantee for `sel`**: The kernel does not bounds-check `sel`. In production, `HierarchicalLMHead.load_weights` validates `token_ordering` as a permutation of `[0, vocab_size)` and `_select_and_score` checks `lm_head_weight.shape[0] >= vocab_size`, guaranteeing `0 <= sel[t, k] < V`. Standalone callers must ensure valid indices.
- **Supported strides**: Arbitrary 2D strides are supported; `CONTIG_INNER=True` specializes the fast path when all operands have `stride(1) == 1`.
- **Precision & output dtype**: Loads are promoted to `float32` for multiplication and reduction; the accumulator is cast to `hidden.dtype` on store.
- **Eager fallback**: Falls back to `(lm_head_weights[sel] * hidden[:, None, :]).sum(-1)` when `HAS_TRITON` is `False` or any input is not on an `npu` device.
- **Specialization & recompilation**: All 12 runtime dimensions and strides (`num_tokens`, `num_selected`, `hidden_size`, `num_programs`, `stride_*`) are in `do_not_specialize`. Compile-time keys are pointer dtypes, pointer alignment classes, and `(BLOCK_K, BLOCK_H, EVEN_H, EVEN_K, CONTIG_INNER)`. Dynamic `T` reuses a single compiled kernel with zero recompilation for fixed `(H, K)`, layout, and pointer alignment class.
- **Tiling**: `BLOCK_K = 16`. `BLOCK_H` fits the 192 KiB UB on A2/A3: `64` for `H <= 64`, `128` for `H <= 128`, `256` for `H <= 256`; `1024` with `multibuffer=False` when `H >= 4096`, `element_size <= 2`, and `H % 512 != 0` (e.g., Gemma4-31B `H=5376`); otherwise `512` with `multibuffer=True` (e.g., Gemma4-E4B `H=2560`).

## Origin and Differences

Replaces upstream `vllm.model_executor.layers.hierarchical_lm_head.selected_logits` (vLLM `#67300`) via `vllm_ascend/triton_kernel_overrides.py`. Upstream relies on `@torch.compile`, which does not fuse the gather on Ascend NPU; this kernel fuses gather and FP32 accumulation in a persistent Triton-Ascend kernel compatible with ACL Graph replay.

## A3 measurements

Ascend 910_9382 (A3), `torch_npu 2.13.0.post1+dev20261216`, `triton 3.6.0`, `V=262144, K=4096, bf16`, ACL Graph replay (mean of 25 × 10 replays):

| Shape | T | Eager (µs) | Dense (µs) | Triton (µs) | BW | vs Eager | vs Dense | Max Diff |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| Gemma4-E4B (`H=2560`) | 1 | 127.5 | 1,016.9 | **29.2** | 0.72 TB/s | **4.37x** | **34.83x** | 0.00006 |
| Gemma4-E4B (`H=2560`) | 8 | 997.9 | 1,040.7 | **133.2** | 1.26 TB/s | **7.49x** | **7.82x** | 0.00006 |
| Gemma4-E4B (`H=2560`) | 32 | 3,553.0 | 1,108.5 | **537.1** | 1.25 TB/s | **6.62x** | **2.06x** | 0.00049 |
| Gemma4-E4B (`H=2560`) | 64 | 6,893.4 | 1,259.1 | **1,065.6** | 1.26 TB/s | **6.47x** | **1.18x** | 0.00098 |
| Gemma4-31B (`H=5376`) | 1 | 163.7 | 2,078.1 | **43.1** | 1.02 TB/s | **3.79x** | **48.17x** | 0.00000 |
| Gemma4-31B (`H=5376`) | 8 | 1,829.8 | 2,111.8 | **309.5** | 1.14 TB/s | **5.91x** | **6.82x** | 0.00002 |
| Gemma4-31B (`H=5376`) | 32 | 6,958.1 | 2,311.1 | **1,212.8** | 1.16 TB/s | **5.74x** | **1.91x** | 0.00098 |
| Gemma4-31B (`H=5376`) | 64 | 13,761.1 | 2,451.0 | **2,411.6** | 1.17 TB/s | **5.71x** | **1.02x** | 0.00098 |

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hierarchical_lm_head.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv \
  tests/ut/ops/triton/spec_decode/test_hierarchical_lm_head.py \
  tests/ut/ops/test_triton_kernel_overrides.py
```
