# QSA paged KV cache store

## Description

- **Implementation**: `qsa_store_cache_rows` wraps `_store_qsa_rows_kernel` in
  `vllm_ascend/ops/triton/qwen4_exp/qsa.py`.
- **Caller**: Qwen4Exp / Qwen3.8 QSA attention (`AscendQSAImpl.do_kv_cache_update`)
  and QSA indexer cache updates (`_store_qsa_cache_rows` in
  `vllm_ascend/models/qwen4_exp/qsa.py`).
- **Algorithm**: launches a 1-D Triton grid `(num_updates,)` with compile-time
  head unrolling (`tl.static_range(NUM_HEADS)`). Each program loads `slot` and
  computes `(block, token)` once per token, then stores all `NUM_HEADS` head
  vectors of width `WIDTH` in place into the strided 4-D paged `cache` at
  `(slot // PAGE_SIZE, head, slot % PAGE_SIZE, :)` when `is_hnd=True` or
  `(slot // PAGE_SIZE, slot % PAGE_SIZE, head, :)` when `is_hnd=False`.
  Out-of-range slots (`slot < 0` or `slot >= num_blocks * PAGE_SIZE`, such as
  ACLGraph padding slots) are clamped before address calculation and masked off
  on load/store so physical addresses remain in bounds.
- **Devices**: requires Ascend NPU and Triton. The kernel uses standard Triton
  load/store primitives with no SoC-specific instructions (compatible with A2/A3;
  verified on Ascend A3 with CANN 9.3.0).

## Parameters

| Parameter | Role | Shape / meaning |
| --- | --- | --- |
| `cache` | Input / Output | 4-D strided NPU tensor modified in place: `[pages, page_size, heads, width]` (NHD, `is_hnd=False`) or `[pages, heads, page_size, width]` (HND, `is_hnd=True`) |
| `slot_mapping` | Input | Integer slot indices (flattened internally); invalid slots (`< 0` or `>= pages * page_size`) are masked off |
| `rows` | Input | `[num_tokens, heads, width]`, or `[num_tokens, width]` when `heads == 1` |
| `is_hnd` | Attribute | Keyword-only `bool`, default `False`. Selects HND (`[pages, heads, page_size, width]`) vs NHD (`[pages, page_size, heads, width]`) cache stride order |
| Return | Output | `None` (updates `cache` in place) |

## Constraints

- Requires `cache.device.type == "npu"` and Triton enabled.
- `cache` must be 4-D with all nonzero dimensions. Interleaved K/V outer page
  strides (e.g. `2 * page_elems`) are supported via explicit `cache.stride(0)`.
- `rows` must have matching `(num_heads, width)` after normalizing 2-D single-head
  inputs via `unsqueeze(1)`; mismatched shapes raise `ValueError`.
- Empty updates (`min(slot_mapping.numel(), rows.shape[0]) == 0`) return without
  launching a kernel.
- Active valid slots within a single call must be unique to avoid concurrent
  write races.
- `@triton.jit(do_not_specialize=("num_rows", "num_blocks"))` suppresses runtime
  value/alignment specialization on dynamic token counts and block counts to
  avoid serving-time recompilation.

## Origin and Differences

Extends the existing single-head NHD `_store_qsa_rows_kernel` with compile-time
head unrolling (`NUM_HEADS: tl.constexpr`) and explicit `stride_cache_head` /
`stride_cache_token` parameters on the same 1-D `(num_updates,)` grid, enabling
native multi-head HND (`PA_BNBD`) and NHD (`PA_BBND`) stores without flattening
heads into the feature dimension or doubling program launch count.

## Test Cases

- Unit tests (`tests/ut/models/qwen4_exp/test_qsa_hnd.py`): verify 1-D grid,
  `NUM_HEADS` dispatch, NHD/HND stride selection, layout resolution, and
  connector-resolved HND cache allocation without `VLLM_KV_CACHE_LAYOUT` override.
- Single-card NPU bounds test (`tests/ut/ops/test_qwen4_exp_qsa_cache_store.py`):
  verifies strided cache writes with invalid/padding slots (`-1`, `capacity`,
  `2**35`) against CPU golden references with exact bitwise equality
  (`rtol=0, atol=0`).

```bash
pytest -sv tests/ut/models/qwen4_exp/test_qsa_hnd.py
pytest -sv tests/ut/ops/test_qwen4_exp_qsa_cache_store.py
```
