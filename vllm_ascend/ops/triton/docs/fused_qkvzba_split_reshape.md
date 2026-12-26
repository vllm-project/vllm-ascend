# fused_qkvzba_split_reshape_cat

## Description

- **Function**: Splits and re-arranges the fused QKVZ and BA projections of the GDN (Gated Delta Network) linear attention into type-contiguous layouts. It replaces the host-side `split` + `reshape`/`cat` chain in the `gqa_interleaved_layout=True` path with a single fused Triton kernel.
- **Formula**: Pure data movement (load/store only, no arithmetic):
    - Input `mixed_qkvz`: `[num_tokens, num_heads_qk * (Q + K + V + Z)]`, where each head block is `[Q(head_qk), K(head_qk), V(v_heads_per_qk * head_v), Z(v_heads_per_qk * head_v)]` and `v_heads_per_qk = num_heads_v // num_heads_qk`
    - Input `mixed_ba`: `[num_tokens, num_heads_qk * (B + A)]`, where each head block is `[B(v_heads_per_qk), A(v_heads_per_qk)]`
    - Output `mixed_qkv`: `[num_tokens, Q_all | K_all | V_all]` (concatenated by type, `Q_all = K_all = num_heads_qk * head_qk`, `V_all = num_heads_v * head_v`)
    - Output `z`: `[num_tokens, num_heads_v, head_v]`
    - Output `b`, `a`: `[num_tokens, num_heads_v]`
- **Algorithm flow** (parallelized across `(row_tile, head_id)` tasks):
  1. Validate 2D shapes, head counts, and device alignment; materialize `.contiguous()` only when `stride(-1) != 1`, preserving zero-copy row-strided views (`stride(-1) == 1`); return empty outputs immediately when `total_rows == 0`.
  2. Compute padded power-of-two block widths (`HEAD_QK_BLOCK`, `V_DIM_BLOCK`, `V_HEADS_BLOCK`), then choose power-of-two `rows_per_iter` from the per-head padded UB budget (`get_ub_size_bytes() // 4`), vector-core occupancy (`total_rows * num_heads_qk`), and minimum 32-byte `b`/`a` row-tile ownership, capped at `MAX_ROWS_PER_ITER = 32`.
  3. Flatten `(num_row_tiles, NUM_HEADS_QK)` into `total_tasks = cdiv(total_rows, rows_per_iter) * num_heads_qk` and launch `grid = (min(num_vectorcore, total_tasks),)` with `multibuffer=True`, assigning each core a balanced contiguous task range so heads of the same row tile stay warm in L2 while low-batch decode fans out across all Q/K heads.
  4. For each assigned `(row_tile, head_id)` task, advance base and tile row offsets in 64-bit integer arithmetic (`int64`) to prevent int32 overflow on long prefills or large row-strided views. Each `(row_tile, head_id)` task extracts Q/K/V/Z for its own head; only `head_id == 0` extracts all heads of `b` and `a` for the row tile so neighboring cores never race on sub-32-byte output cache lines.
- **Supported modes**: Atlas A2 and Atlas A3 (Triton kernel; E2E tests currently target A2/A3), used by the GDN linear attention `gqa_interleaved_layout=True` path in `vllm_ascend/attention/gdn.py`; works in both eager and graph-capture (`NPUGraph`) modes.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `mixed_qkvz` | Input | 2D fused QKVZ projection in interleaved GQA layout `[num_tokens, num_heads_qk * (Q + K + V + Z)]` (row-strided `stride(-1) == 1` accepted zero-copy; non-unit inner stride copied) | fp32 / fp16 / bf16 | ND |
| `mixed_ba` | Input | 2D fused BA projection in interleaved GQA layout `[num_tokens, num_heads_qk * (B + A)]` (row-strided `stride(-1) == 1` accepted zero-copy; non-unit inner stride copied) | fp32 / fp16 / bf16 | ND |
| `num_heads_qk` | Input (attribute) | Number of Q/K head groups per TP rank (`cdiv(num_k_heads, tp_size)`) | int32 | scalar |
| `num_heads_v` | Input (attribute) | Number of V/Z heads per TP rank (`cdiv(num_v_heads, tp_size)`) | int32 | scalar |
| `head_qk` | Input (attribute) | Head dimension of Q/K (`head_k_dim`) | int32 | scalar |
| `head_v` | Input (attribute) | Head dimension of V/Z (`head_v_dim`) | int32 | scalar |
| `mixed_qkv` | Output | QKV concatenated by type `[num_tokens, num_heads_qk * head_qk * 2 + num_heads_v * head_v]` | same as `mixed_qkvz` | ND |
| `z` | Output | Z state `[num_tokens, num_heads_v, head_v]` | same as `mixed_qkvz` | ND |
| `b` | Output | B decay `[num_tokens, num_heads_v]` | same as `mixed_ba` | ND |
| `a` | Output | A decay `[num_tokens, num_heads_v]` | same as `mixed_ba` | ND |

## Constraints

- `mixed_qkvz` and `mixed_ba` must be 2D tensors on the same device with matching row counts (`num_tokens`).
- `num_heads_qk`, `num_heads_v`, `head_qk`, and `head_v` must be positive, and `num_heads_v` must be divisible by `num_heads_qk` (`v_heads_per_qk = num_heads_v // num_heads_qk >= 1`).
- `mixed_qkvz.shape[1]` must equal `num_heads_qk * (head_qk * 2 + v_heads_per_qk * head_v * 2)`.
- `mixed_ba.shape[1]` must equal `num_heads_v * 2`.
- Output dtypes are inherited independently from inputs (`mixed_qkv`/`z` from `mixed_qkvz`; `b`/`a` from `mixed_ba`).
- Compile-time specialization keys (`tl.constexpr`): `NUM_HEADS_QK`, `NUM_HEADS_V`, `HEAD_QK`, `HEAD_V`, `ROWS_PER_ITER`, `HEAD_QK_BLOCK`, `V_DIM_BLOCK`, and `V_HEADS_BLOCK`. Runtime arguments marked `do_not_specialize`: `total_rows`, `total_tasks`, `qkvz_row_stride`, and `ba_row_stride`. Because `ROWS_PER_ITER` is chosen from power-of-two buckets bounded by `MAX_ROWS_PER_ITER = 32` and UB budget, dynamic token counts compile at most one variant per active power-of-two bucket rather than per batch size.
- Production Q/K and V/Z head widths (`head_qk * elem_size >= 32 B`, `v_dim_per_qk * elem_size >= 32 B`) keep cross-head stores 32-byte aligned; `b`/`a` stores are owned by a single core per row tile.

## Origin and Differences

- **Origin**: Based on the fused split/reshape logic of the flash-linear-attention project (MIT license, see header of the source file), rewritten as an Ascend NPU Triton kernel. It replaces the torch `split` + `reshape`/`cat` chain in the GDN attention `gqa_interleaved_layout=True` path of `vllm_ascend/attention/gdn.py`.
- **Differences**:
    - NPU adaptation for performance: fuses the split + reshape/cat into a single Triton kernel to avoid multiple device-side memory copies; parallelizes across `(row_tile, head_id)` tasks with padded-width UB-aware row tiling (`rows_per_iter`) and `multibuffer=True` to eliminate single-core decode stalls;
    - Modified for a specific vllm-ascend logic or different input parameters: consumes the interleaved GQA layout `[seq, num_heads_qk, (Q, K, V, Z)]` / `[seq, num_heads_qk, (B, A)]` produced by the `gqa_interleaved_layout` linear projections, and outputs the type-contiguous `mixed_qkv` expected by the `qwen_gdn_attention_core` custom op.

## Test Cases

- **CPU unit tests** (`tests/ut/ops/test_fused_qkvzba_split_reshape_cat.py`): UB tiling invariants across aligned and non-power-of-two shapes, empty-batch zero-init guard, head-parallel launch/multibuffer check, row-strided zero-copy vs non-unit-inner-stride copy fallback, and input validation.
- **NPU E2E tests** (`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_qkvzba_split_reshape_cat.py`): bit-exact (`rtol=0, atol=0`) verification across TP=1/TP=4 GDN inference shapes, FP16/BF16/FP32, `v_heads_per_qk=1`, non-power-of-two masked dimensions, aligned/odd row-strided views, non-unit inner strides, mixed QKVZ/BA dtypes, and `NPUGraph` capture + dynamic replay.

```bash
pytest -sv tests/ut/ops/test_fused_qkvzba_split_reshape_cat.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_qkvzba_split_reshape_cat.py
```
