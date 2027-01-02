# fused_qkvzba_split_reshape_cat

## Description

- **Function**: Splits and re-arranges the fused QKVZ and BA projections of the GDN (Gated Delta Network) linear attention into type-contiguous layouts. It replaces the host-side `split` + `reshape`/`cat` chain in the `gqa_interleaved_layout=True` path with a single fused Triton kernel wrapped in the functional custom op `torch.ops.vllm.ascend_fused_qkvzba_split_reshape_cat`.
- **Formula**: Pure data movement (load/store only, no arithmetic):
    - Input `mixed_qkvz`: `[num_tokens, num_heads_qk * (Q + K + V + Z)]`, where each head block is `[Q(head_qk), K(head_qk), V(v_heads_per_qk * head_v), Z(v_heads_per_qk * head_v)]` and `v_heads_per_qk = num_heads_v // num_heads_qk`
    - Input `mixed_ba`: `[num_tokens, num_heads_qk * (B + A)]`, where each head block is `[B(v_heads_per_qk), A(v_heads_per_qk)]`
    - Output `mixed_qkv`: `[num_tokens, Q_all | K_all | V_all]` (concatenated by type, `Q_all = K_all = num_heads_qk * head_qk`, `V_all = num_heads_v * head_v`)
    - Output `z`: `[num_tokens, num_heads_v, head_v]`
    - Output `b`, `a`: `[num_tokens, num_heads_v]`
- **Algorithm flow** (processed across flattened `(row_tile, head_chunk)` tasks):
  1. Select UB-aware tiling `(HEAD_CHUNK, ROWS_PER_ITER, max_progs, SPLIT_BA_BY_CHUNK)` from `get_ub_size_bytes()` (3/4 physical UB budget accounting for 32-byte UB inner-axis slice padding and unaligned slice repack buffers) and 32-byte Ascend DMA/cache-line alignment rules. For small-batch decode (`num_tokens <= 8`) or wide rows exceeding a single-row UB budget, the selector attempts to partition `NUM_HEADS_QK` into 32-byte-aligned `HEAD_CHUNK` groups when alignment and UB constraints permit (otherwise falling back to full-row tiling, `max_progs = 1` serial tiling, or PyTorch fallback for single-head / non-splittable shapes); for larger batches (`num_tokens >= 9`) whose full row fits in UB, `HEAD_CHUNK = NUM_HEADS_QK` coalesces up to `ROWS_PER_ITER <= 4` rows when QKVZ inner sub-slices are 32-byte aligned (restricting `ROWS_PER_ITER = 1` on unaligned inner sub-slices, and serializing onto `max_progs = 1` when `ROWS_PER_ITER` is smaller than the 32-byte row-alignment multiple). When no tile configuration satisfies both the UB budget and 32-byte alignment requirements (e.g. an oversized single head or prime head count with wide unaligned dimensions such as `Hq=Hv=3, Dq=Dv=5001`), execution falls back cleanly to a non-aliasing device-side PyTorch `view`/`reshape`/`clone`/`cat` path.
  2. Partition `total_tasks = ceil(num_tokens / ROWS_PER_ITER) * (NUM_HEADS_QK // HEAD_CHUNK)` evenly across `min(max_progs, total_tasks)` vector cores using `int64` task arithmetic. Empty batches (`num_tokens == 0`) return empty outputs without launching a kernel.
  3. For each assigned task, load one coalesced `[ROWS_PER_ITER, HEAD_CHUNK * QKVZ_HEAD_DIM]` slice from `mixed_qkvz` using `int64` row and column offsets, and de-interleave `Q`, `K`, `V`, and `Z` in UB via `extract_slice` with immediate per-slice contiguous stores to `mixed_qkv` and `z`.
  4. De-interleave `B` and `A` in UB via `extract_slice`: per head chunk (`SPLIT_BA_BY_CHUNK=True`) when `HEAD_CHUNK < NUM_HEADS_QK` and each chunk's `B`/`A` output span is a multiple of 32 bytes; otherwise once per row tile on `chunk_id == 0` (`SPLIT_BA_BY_CHUNK=False`, covering both full-row tiles where `HEAD_CHUNK == NUM_HEADS_QK` and head-split tiles whose per-chunk `B`/`A` span is not divisible by 32 bytes).
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products (Triton kernel with CPU/fallback support), used by the GDN linear attention `gqa_interleaved_layout=True` path (e.g. Qwen3-Next) in `vllm_ascend/attention/gdn.py`; supports eager execution, `torch.compile(..., dynamic=True)`, and ACL Graph (`NPUGraph`) capture and replay.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `mixed_qkvz` | Input | Fused QKVZ projection in interleaved GQA layout `[num_tokens, num_heads_qk * (Q + K + V + Z)]` | fp32 / fp16 / bf16 | ND |
| `mixed_ba` | Input | Fused BA projection in interleaved GQA layout `[num_tokens, num_heads_qk * (B + A)]` | fp32 / fp16 / bf16 | ND |
| `num_heads_qk` | Input (attribute) | Number of Q/K head groups per TP rank (`cdiv(num_k_heads, tp_size)`) | int32 | scalar |
| `num_heads_v` | Input (attribute) | Number of V/Z heads per TP rank (`cdiv(num_v_heads, tp_size)`) | int32 | scalar |
| `head_qk` | Input (attribute) | Head dimension of Q/K (`head_k_dim`) | int32 | scalar |
| `head_v` | Input (attribute) | Head dimension of V/Z (`head_v_dim`) | int32 | scalar |
| `mixed_qkv` | Output | QKV concatenated by type `[num_tokens, num_heads_qk * head_qk * 2 + num_heads_v * head_v]` | same as `mixed_qkvz` | ND |
| `z` | Output | Z state `[num_tokens, num_heads_v, head_v]` | same as `mixed_qkvz` | ND |
| `b` | Output | B decay `[num_tokens, num_heads_v]` | same as `mixed_ba` | ND |
| `a` | Output | A decay `[num_tokens, num_heads_v]` | same as `mixed_ba` | ND |

## Constraints

- `num_heads_qk > 0`, `num_heads_v > 0`, `head_qk > 0`, `head_v > 0`, and `num_heads_v` must be divisible by `num_heads_qk` (`v_heads_per_qk = num_heads_v // num_heads_qk >= 1`).
- `mixed_qkvz` and `mixed_ba` must be 2D tensors on the same device with matching `shape[0]`, `mixed_qkvz.shape[1] == num_heads_qk * (head_qk * 2 + v_heads_per_qk * head_v * 2)`, and `mixed_ba.shape[1] == num_heads_v * 2`. Each input independently supports `fp16`, `bf16`, or `fp32` (including mixed floating-point dtypes); non-contiguous views are materialized contiguously, and all outputs own fresh storage that never aliases the inputs.
- `NUM_HEADS_QK`, `NUM_HEADS_V`, `HEAD_QK`, `HEAD_V`, `HEAD_CHUNK`, `ROWS_PER_ITER`, and `SPLIT_BA_BY_CHUNK` are compile-time `constexpr`, while `total_rows` and `total_tasks` are marked `do_not_specialize`. For fixed model geometry, input dtypes (`mixed_qkvz` and `mixed_ba`), target backend, compiler options, and runtime integer scalar types (`int32` below `2**31`), varying `num_tokens` selects `0` Triton tile configurations (fallback shapes), `1` configuration (wide-row or unaligned/non-splittable shapes), or at most `2` configurations (`num_tokens <= 8` decode vs `num_tokens >= 9` batch/prefill).
- All task, row-stride, and column-chunk offset products use `int64` arithmetic inside the kernel, supporting sequences and wide rows whose element offsets exceed `2**31 - 1`. Whenever `grid[0] > 1`, inter-program write boundaries across `mixed_qkv`, `z`, `b`, and `a` fall on disjoint 32-byte boundaries (the final masked tail row or single-program run may write fewer than 32 valid bytes without cross-core contention).
- Registered as `torch.ops.vllm.ascend_fused_qkvzba_split_reshape_cat` (`PrivateUse1` for NPU, `CPU` for host execution, and a branch-free `FakeTensor` implementation) so `torch.compile(..., dynamic=True)` introduces no `8/9`-token threshold Dynamo guards or AOT empty-buffer clones, and ACL Graph (`NPUGraph`) capture/replay is supported.

## Origin and Differences

- **Origin**: Based on the fused split/reshape logic of the flash-linear-attention project (MIT license, see header of the source file), rewritten as an Ascend NPU Triton kernel. It replaces the torch `split` + `reshape`/`cat` chain in the GDN attention `gqa_interleaved_layout=True` path of `vllm_ascend/attention/gdn.py`.
- **Differences**:
    - NPU adaptation for performance: coalesces `HEAD_CHUNK` QKVZ head blocks and `mixed_ba` slices into wide 32-byte-aligned UB transfers and de-interleaves `Q`/`K`/`V`/`Z` and `B`/`A` on chip with `extract_slice` (eliminating per-head global-memory traffic and sub-32B `B`/`A` DMA degradation); accounts for aligned and unaligned UB slice staging buffers with a safe PyTorch fallback for out-of-UB geometries; balances `(row_tile, head_chunk)` tasks across vector cores for both small-batch decode and long prefill;
    - Modified for a specific vllm-ascend logic or different input parameters: consumes the interleaved GQA layout `[seq, num_heads_qk, (Q, K, V, Z)]` / `[seq, num_heads_qk, (B, A)]` produced by the `gqa_interleaved_layout` linear projections, and outputs the type-contiguous `mixed_qkv`, `z`, `b`, and `a` tensors consumed by `torch.ops.vllm.qwen_gdn_attention_core_norm_with_output`.

## Test Cases

The single-card accuracy and regression suite covers Qwen3-Next (`gqa_interleaved_layout=True`, TP=1/TP=4/TP=8 across `7/8/9`-token crossover cases) and Qwen3-GDN-10B (`num_heads_qk=16`, `num_heads_v=128`, `head_qk=512`, `head_v=512`), mixed floating-point dtypes, empty batches, non-power-of-two / asymmetric / non-32B-aligned dimensions, A2 & A3 offline backend compilation and oversized/unaligned fallback non-aliasing (`torch.library.opcheck`), non-contiguous views, `int64` row and single-row column offsets exceeding `2**31 - 1`, and `torch.compile(dynamic=True)` AOT graph + `NPUGraph` replay. Outputs are verified with `rtol=0, atol=0`; special-value tests verify exact raw bits on all non-NaN IEEE-754 values (`±0.0`, `±inf`, subnormals) and exact NaN positions (Ascend FP32 vector moves canonicalize NaN payloads).

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_fused_qkvzba_split_reshape_cat.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/fla/test_fused_qkvzba_split_reshape.py
```
