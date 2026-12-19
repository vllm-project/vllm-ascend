# topk_topp_pyramid

## Description

- **Function**: In-place exact top-k and/or top-p (nucleus) logit masking on Ascend NPU for large-vocabulary decoding (`V = 4,096..1,048,576`, including `V = 248,320` Qwen4, `V = 151,936` Qwen3, and `V = 129,280` DeepSeek vocabularies) with native arbitrary `mask_value` support and zero host synchronization.
- **Formula**:
  For each row $b \in [0, B)$ with effective $k_b = \max(1, k[b])$ (or $V$ when `k is None`) and $p_b = p[b]$ (or $1.0$ when `p is None`):
  1. **Top-k**: keep every token whose logit is $\ge$ the $k_b$-th largest value in row $b$ (ties at the boundary are kept identically to `apply_top_k_top_p_pytorch`).
  2. **Top-p**: compute FP32 softmax probabilities over the tokens surviving top-k, sort ascending (breaking ties by token ID), and mask tokens whose inclusive cumulative probability is $\le 1 - p_b$ (always retaining at least the top-1 / highest-ID token).
  3. **Masking**: replace every filtered-out position with `mask_value` while leaving every kept position untouched (preserving legitimate kept `-inf` logits).
- **Algorithm flow** (non-cooperative multi-launch 1D-DMA pipeline, safe for ACLGraph/NPUGraph capture):
  1. `_pyramid_stats_kernel` (`grid=(B, splits)`): streams contiguous 1D `BLOCK=4096` slices across all AIV cores in hoisted branch-free loops to build a 2-level max pyramid (`level1` per 32 tokens, `level2` per 512 tokens), zero per-group 32-bit popped bitmasks, and accumulate vector-reduced online FP32 softmax and range stats `(max, min, fin_cnt, sum)` for fallback-eligible rows. Rows with `k > 128` skip pyramid writes entirely.
  2. `_select_fast_kernel` (`grid=(B,)`): loads the `level2` supergroup maxima once into UB registers (`SUPERGROUPS_P2=512` covers up to `V=262,144` in 2 KiB) and lazily pops exact global maxima using a dynamic-bound `scf.for` loop without any `tl.sort`. Rows with `k <= 128` (and top-p-only rows whose nucleus resolves within 128 tokens) complete entirely in this fast tier; all-equal rows resolve in O(1), and wide-nucleus flat top-p-only rows abort immediately via exact upper-bound mass checks without wasted pops.
  3. Multi-split 256-bin pure-32-bit radix fallback (`_fallback_hist_kernel` + `_fallback_reduce_kernel` when `splits >= 2`, followed by `_fallback_radix_kernel`): immediate 1-cycle no-op for rows resolved in fast tier; resolves `k > 128` or flat wide-nucleus top-p rows on-device without CPU sync using parallel 256-bin `tl.histogram` passes (pure FP32 linear and disjoint ordered `int32` bit-shift binning with fused `sum_exp` + top-p Pass-0 for `k > 128` + `p < 1.0`, single-token exact early exit, and a 1-bit midpoint safety step for adversarial wide-gap inputs). For top-p fallback rows with genuine boundary ties, computes the exact tie quota at `fallback_tau` and locates the deterministic descending-ID boundary `fallback_eq_first_idx` (keeping the highest token IDs, matching stable ascending sort + left-mask in `apply_top_k_top_p_pytorch` and `torch_npu.npu_top_k_top_p`); for top-k-only rows, sets `fallback_eq_first_idx = 0` to preserve the inclusive tie rule.
  4. `_apply_mask_scatter_kernel` (`grid=(B, splits)`): for fast-tier rows, fills `mask_value` write-only across disjoint split ranges `[lo, hi)` (zero HBM reads of `logits`) and scatters the `<= 128` kept `(index, value)` pairs back; for fallback rows, masks against the exact device predicate `(x > fallback_tau) | ((x == fallback_tau) & (idx >= fallback_eq_first_idx))`.
- **Supported modes**: Atlas A2, Atlas A3, and Atlas A5

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input/Output | 2D logit tensor `[B, V]` modified in place with `mask_value` at filtered positions. | `float32`, `bfloat16`, `float16` | `ND` (unit inner stride) |
| `k` | Input | Optional 1D per-row top-k tensor `[B]`, or `None` to disable top-k. Values `>= V` disable top-k on that row; values `< 1` clamp to `1`. | `int32`, `int64`, or `None` | `ND` |
| `p` | Input | Optional 1D per-row top-p tensor `[B]`, or `None` to disable top-p. Values `>= 1.0` disable top-p on that row. | `float32`, `bfloat16`, `float16`, or `None` | `ND` |
| `mask_value` | Attribute | Scalar fill value written to filtered-out positions (default `-inf`). | `float` | Scalar |

## Constraints

- `logits` must be a 2D NPU tensor with `logits.dtype in (float32, bfloat16, float16)` and `4096 <= V <= 1048576` (smaller vocabularies or unsupported devices/dtypes transparently fall back via `vllm_ascend.worker.v2.sample.apply_top_k_top_p`).
- Inner stride `logits.stride(1)` must be `1` and multi-row views must have non-overlapping rows (`logits.stride(0) >= V`); the wrapper materializes a contiguous copy otherwise.
- Runtime arguments `stride`, `vocab`, `chunk`, `groups`, `supergroups`, `splits`, and `pass_idx` are marked `do_not_specialize`, and `SUPERGROUPS_P2` is floored at `512` (`V <= 262,144`), ensuring zero serving-time Triton recompilations across dynamic batch sizes `B`.
- Fully compatible with ACLGraph / NPUGraph capture and replay (zero `.item()`, zero host-device sync). In eager execution, scratch buffers are packed into one 256-byte-aligned 1D `uint8` high-water slab cached per `(device, stream_id)` for zero per-step steady-state allocations; during `torch.npu.is_current_stream_capturing()`, caching is bypassed so each captured graph allocates an isolated packed slab from its own capture pool. When a slab grows or is FIFO-evicted (`_MAX_CACHED_STREAMS = 8`), releasing the Python reference relies on PyTorch/`torch_npu`'s stream-ordered caching allocator, which defers reusing the underlying device block until all previously enqueued kernels on that stream complete.
- **Tie-breaking & exactness scope**:
    - Top-k boundaries preserve the inclusive tie rule (all logits `>= tau_k` kept).
    - Top-p boundaries break equal-logit ties deterministically in **descending token-ID order** (keeping the highest token IDs first across both fast-tier lazy-pop and radix fallback), matching both stable ascending `torch.sort(descending=False, stable=True)` + left-masking in `apply_top_k_top_p_pytorch` and `torch_npu.npu_top_k_top_p`. Upstream `apply_top_k_top_p_pytorch` invokes `torch.sort(..., stable=False)`, which does not formally guarantee tie order across backends; because equal logits carry identical softmax probability, sampling distributions are invariant to tie permutation.
    - Outputs are bit-exact against the stable ascending reference on all top-k-only rows, all top-k-active fast-tier rows (`<= 128` kept), top-p-only fast-tier rows whose non-zero probability mass resolves within `<= 128` tokens (including near-boundary tie cases such as 2/3/4/6-tie, where the fast loop drains non-zero mass and evaluates the ascending per-token normalized `tl.cumsum`), and all rows whose boundary cumulative probability is separated from `1 - p` beyond FP32 reduction/cumsum rounding. On top-p-only or fallback rows with more than 128 non-zero-probability tokens whose unpopped-tail cumulative probability sits within FP32 rounding of `1 - p`, tail-mass reduction vs full sorted left-to-right `cumsum` can differ by at most 1 boundary token (a single token at the `1 - p` cutoff, whose individual probability depends on the row's logit distribution).

## Origin and Differences

- **Origin**: Developed from scratch for Ascend NPU as a drop-in backend for `vllm_ascend.worker.v2.sample.apply_top_k_top_p` (overriding upstream `vllm.v1.sample.ops.topk_topp_triton.apply_top_k_top_p_triton`).
- **Differences**:
    - Upstream `vllm/v1/sample/ops/topk_topp_triton.py` relies on cooperative grid barriers and `tl.float64` reductions that are unsupported or inefficient on Ascend NPU; this operator uses a non-cooperative multi-launch 1D-DMA pyramid plus pure-32-bit multi-split 256-bin `tl.histogram` fallback with zero `tl.sort`.
    - Unlike `torch_npu.npu_top_k_top_p` (`aclnnApplyTopKTopP`), this operator avoids full-vocabulary sorting on large vocabularies (`V = 248,320`), natively supports custom `mask_value != -inf` without falling back to PyTorch full-vocab sorting, and accepts both `int32` and `int64` `k` tensors.

## Test Cases

> [!NOTE]
> **Test Case Instructions**
>
> - Single-operator accuracy test cases are placed under `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_topk_topp_pyramid.py`.
> - CPU dispatch and fallback boundary tests are placed under `tests/ut/worker/v2/test_apply_top_k_top_p.py`.
> - Uses production large-vocabulary shapes (`V = 248,320`, `V = 151,936`, `V = 32,000`, `V = 4,096`, `B = 1..64`, `k = 20 / 50 / 200 / 256 / 1024`, `p = 0.05 / 0.5 / 0.95`, flat uniform / wide-gap / strong-tie / mixed rows, equal-logit top-p fallback tie quotas, top-k-only inclusive ties, `mask_value != -inf`, and all-`-inf` rows) with bit-exact / kept-multiset comparison against `apply_top_k_top_p_pytorch`, workspace reuse / capture isolation, and NPUGraph + zero serving recompilation checks across all 6 kernels.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_topk_topp_pyramid.py
pytest -sv tests/ut/worker/v2/test_apply_top_k_top_p.py
```
