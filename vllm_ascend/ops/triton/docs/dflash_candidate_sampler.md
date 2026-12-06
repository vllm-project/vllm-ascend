# dflash_candidate_sampler

## Description

- **Function**: Performs the sequential DFlash2 conditional candidate path walk (`_selector_walk_kernel_ascend`) and optional sparse realized-logits cache update (`_cache_draft_logits_kernel_ascend`) on Ascend NPU through the validated Python wrapper `sample_dflash_candidates`. Supports both full-width drafting (`num_steps == max_steps`) and narrowed dynamic speculative decoding (`1 <= num_steps <= max_steps`) while preserving full-width `draft_tokens` row strides and full-width `cached_candidate_ids` / `draft_logits` layouts.
- **Implementation**: `vllm_ascend/ops/triton/spec_decode/dflash_candidate_sampler.py` defines `_selector_walk_kernel_ascend`, `_cache_draft_logits_kernel_ascend`, and the single public wrapper `sample_dflash_candidates`.
    - Production callers in `vllm_ascend/worker/v2/spec_decode/dflash2/speculator.py` invoke `sample_dflash_candidates` for all dynamic-SD widths (including startup warmup/capture at `max_steps` so both kernels compile once at startup), while static-SD DFlash2 delegates unchanged to upstream `DFlash2Speculator._generate_draft`.
    - `vllm_ascend/patch/worker/patch_dflash_speculator.py` binds upstream `CandidateSampler`'s `_selector_walk_kernel` to `_selector_walk_kernel_ascend` for full-width DFlash2/LiLiCorr passes without modifying upstream `CandidateSampler`.
- **Formula**:
    - For request `r` (`0 <= r < num_reqs`) with `req_state = idx_mapping[r * num_steps]` and `valid = (req_state >= 0)`, initialize `previous = 0` and iterate `step = 0, ..., num_steps - 1` (`flat = r * num_steps + step`):
        - Conditional scores vector: `s[k] = float32(scores[r, step, previous, k])` for `0 <= k < top_k`, `-inf` for `k >= top_k`.
        - Greedy choice (`not SAMPLE_PROBABILISTIC` or `temperature[req_state] == 0.0`): select the smallest index of a NaN entry if any `s[k]` is NaN (matching `torch.argmax`), otherwise `argmax_k s[k]`.
        - Probabilistic choice (`SAMPLE_PROBABILISTIC` and `temperature[req_state] != 0.0`): draw 32-bit Philox uniform `u = tl_rand32(tl.randint(spec_step_seed(seed, step), int32(sample_pos[flat] - 1 + _DRAFT_NOISE_SALT)), int32(candidate_ids[r, step, k]), includes_zero=False)`, compute Gumbel noise `g = -log(-_log1p_neg_stable(u))`, form `c[k] = s[k] / temperature[req_state] + g` (replacing NaNs with `-inf`), and select `index = argmax_k c[k]`.
        - Write `realized_scores[flat, :top_k] = cast(s[:top_k])`, `draft_tokens[r, step] = cast(candidate_ids[r, step, index])` (at flat offset `r * row_stride + step`, where `row_stride = tokens_stride if tokens_stride > 0 else num_steps`), and advance `previous = index`.
    - Sparse draft-logits cache scatter (`_cache_draft_logits_kernel_ascend`, when `draft_logits` is provided):
        - For flattened sample `flat = r * num_steps + step` (`0 <= flat < num_reqs * num_steps`), resolve `row = draft_logits_row(idx_mapping[flat], draft_logits_row_mapping)`.
        - When `row >= 0`, for all `0 <= k < top_k`: clear `draft_logits[row, step, cached_candidate_ids[row, step, k]] = -inf` using full-width row stride `cache_steps`, scatter `draft_logits[row, step, candidate_ids[r, step, k]] = realized_scores[flat, k]`, and record `cached_candidate_ids[row, step, k] = cast(candidate_ids[r, step, k])`.
- **Algorithm flow**:
    1. Atomically validate all walk and (when `draft_logits` is provided) cache parameters (`num_reqs >= 0`, `num_steps >= 1`, `top_k >= 1`, `cache_steps >= num_steps`, non-`bool` integers, matching devices, dtypes, shapes, and in-place output contiguity/strides) in Python before launching any kernel; return early when `num_reqs == 0`.
    2. Compute `BLOCK_K = next_power_of_2(top_k)` and launch `_selector_walk_kernel_ascend` with 1-D grid `(num_reqs,)` and `num_warps=1` (one program per request walking `0..num_steps-1` sequentially because step `t` depends on `previous` from step `t - 1`).
    3. When `draft_logits` is provided, launch `_cache_draft_logits_kernel_ascend` with 1-D grid `(num_reqs * num_steps,)` and `num_warps=1` (one program per `(req, step)` clearing old cached tokens and scattering the `top_k` realized scores in parallel).
- **Supported modes**: Atlas A2, Atlas A3, and Atlas A5 (shared Ascend Triton-NPU path; no chip-specific specialization). Works in both eager mode and `FULL` ACLGraph capture/replay.

## Parameters

> [!NOTE]
> All parameters are required unless a default value is explicitly noted.

### `sample_dflash_candidates`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_ids` | Input | Top-`k` candidate token IDs per request and step | int32 / int64 | Dense `[>= num_reqs, num_steps, top_k]` |
| `scores` | Input | Conditional transition scores indexed by `(req, step, prev_idx, cand_idx)` | fp16 / bf16 / fp32 | Dense `[>= num_reqs, num_steps, top_k, top_k]` |
| `sample_pos` | Input | Absolute target position for each flattened `(req, step)` sample | int32 / int64 | 1-D `[>= num_reqs * num_steps]` |
| `idx_mapping` | Input | Request-state index for each flattened `(req, step)` sample; negative marks padded rows | int32 / int64 | 1-D `[>= num_reqs * num_steps]` |
| `temperature` | Input | Per-request-state sampling temperatures (`0.0` selects greedy) | fp16 / bf16 / fp32 | 1-D `[max_num_reqs]` |
| `seeds` | Input | Per-request-state 64-bit RNG seeds | int64 | 1-D `[max_num_reqs]` |
| `draft_tokens` | Input/Output (in-place) | Output draft token buffer; writes `[0:num_reqs, 0:num_steps]` for valid rows and leaves trailing columns `[num_steps:stride(0))` and padded rows untouched | int32 / int64 | 2-D `[>= num_reqs, >= num_steps]` with `stride(1) == 1`, or contiguous 1-D `[>= num_reqs * num_steps]` |
| `realized_scores` | Input/Output (in-place) | Flattened realized conditional scores buffer; writes leading `num_reqs * num_steps * top_k` entries for valid rows | fp16 / bf16 / fp32 | Contiguous buffer with `numel() >= num_reqs * num_steps * top_k` |
| `num_reqs` | Attribute | Active request count (`0` is a validated no-op) | int (non-bool) | Scalar (`>= 0`) |
| `num_steps` | Attribute | Active speculative step count (`K`) for this draft pass | int (non-bool) | Scalar (`>= 1`) |
| `top_k` | Attribute | Number of candidate tokens per step | int (non-bool) | Scalar (`>= 1`) |
| `cached_candidate_ids` | Input/Output (in-place, optional) | Full-width sparse cache tracker required when `draft_logits` is not `None`; updated for steps `0..num_steps-1` of local rows | int32 / int64 | Contiguous `[>= draft_logits.shape[0], cache_steps, top_k]` |
| `cache_steps` | Attribute (optional) | Full-width step capacity (`max_K`) of `cached_candidate_ids` / `draft_logits`; required when `draft_logits` is not `None` | int (non-bool) | Scalar (`>= num_steps`) |
| `draft_logits` | Input/Output (in-place, optional) | Full-width sparse draft-logits cache values; `None` selects greedy-only walk without cache scatter | fp16 / bf16 / fp32 | 3-D `[num_cache_rows, >= cache_steps, vocab_size]` with `stride(2) == 1` |
| `draft_logits_row_mapping` | Input (optional) | Sharded cache row map (`[max_num_reqs]`, `-1` for remote TP shards); `None` selects replicated row addressing | int32 / int64 | 1-D `[max_num_reqs]` or `None` |
| `use_fp64` | Attribute (default `False`) | Must be `False`; `True` is rejected because NPU Triton has no fp64 Philox path | bool | Scalar |

## Constraints

- Inference-only operator requiring Ascend NPU Triton execution (no CPU fallback inside production wrappers).
- `use_fp64=True` is unsupported on NPU and raises `ValueError` in the wrapper as well as `tl.static_assert` in the kernel.
- All tensor arguments must reside on the same device. Read-only inputs are normalized via `.contiguous()` locally without mutating caller tensors; in-place output buffers (`draft_tokens`, `realized_scores`, `cached_candidate_ids`, `draft_logits`) are never silently copied and raise `ValueError` if their layout or contiguity violates the contract.
- When `draft_logits` is provided, `realized_scores.dtype` must match `draft_logits.dtype` (upstream DFlash2 uses `fp32` for both). All kernel stores explicitly cast values to the destination pointer's element dtype (`fp16`/`bf16`/`fp32` and `int32`/`int64`).
- `seeds` must be `int64` because `spec_step_seed` mixes the step index into the upper 32 bits of the 64-bit seed.
- Every token ID in `candidate_ids` and `cached_candidate_ids` for valid rows must lie in `[0, draft_logits.shape[2])`.
- Every valid `req_state >= 0` in `idx_mapping` must lie in `[0, temperature.shape[0])`, and its resolved cache row (if `>= 0`) must lie in `[0, draft_logits.shape[0])`.
- Padded requests (`req_state < 0`), non-local TP shards (`draft_logits_row < 0`), trailing columns `[num_steps, stride(0))` of `draft_tokens`, and trailing steps `[num_steps, cache_steps)` of `draft_logits` / `cached_candidate_ids` are never overwritten, ensuring ACLGraph safety and clean wide/narrow dynamic-SD round-trips.
- Pointer offset arithmetic widens program IDs and row indices to `int64` to avoid 32-bit overflow on large `[num_rows, max_steps, vocab_size]` caches.

## JIT Specialization and Recompilation

### White-Box Specialization Analysis

- **`_selector_walk_kernel_ascend`**:
    - `tl.constexpr` (compile-time only): `BLOCK_K` (`next_power_of_2(top_k)`, required by `tl.arange(0, BLOCK_K)`), `SAMPLE_PROBABILISTIC` (eliminates Philox/Gumbel branch on greedy-only engines), and `USE_FP64` (compile-time `tl.static_assert`, always `False` on NPU). All three are fixed for the lifetime of a serving engine.
    - `do_not_specialize`: `num_steps`, `top_k`, `tokens_stride` (all runtime `int32` scalars). Switching dynamic `K` (`1 <= num_steps <= max_K`), switching between upstream `tokens_stride=0` and narrowed `tokens_stride=max_K`, or passing `1` / multiples of `16` creates **0** additional specializations.
    - `do_not_specialize_on_alignment`: all 8 pointer arguments (`scores_ptr`, `candidate_ptr`, `sample_pos_ptr`, `req_state_ptr`, `temperature_ptr`, `seeds_ptr`, `tokens_ptr`, `realized_scores_ptr`), eliminating alignment-class recompilations across sliced/padded buffers.
- **`_cache_draft_logits_kernel_ascend`**:
    - `tl.constexpr` (compile-time only): `BLOCK_K` (`next_power_of_2(top_k)`).
    - `do_not_specialize`: `draft_logits_stride_0`, `draft_logits_stride_1`, `num_steps`, `cache_steps`, `top_k`.
    - `do_not_specialize_on_alignment`: all 6 pointer arguments (`draft_logits_ptr`, `cached_candidate_ptr`, `candidate_ptr`, `scores_ptr`, `req_state_ptr`, `draft_logits_row_mapping_ptr`).
- **Remaining compile conditions**: tensor dtype tuple changes, `BLOCK_K` changes (model-constant `top_k`), `SAMPLE_PROBABILISTIC` changes, or `draft_logits_row_mapping` toggling between `None` (replicated) and `Tensor` (sharded) — all of which are fixed at engine startup.
- **Warmup configuration**: N/A. Under dynamic-SD DFlash2 serving, `AscendDFlash2Speculator._generate_draft` routes all widths (including startup `dummy_run` / ACLGraph capture at `max_steps`) through `sample_dflash_candidates`, compiling both kernels once at startup with **0** serving recompilations in both eager and ACLGraph modes.

## Accuracy Standard and Golden Reference

- **Golden reference**:
    - Greedy walk (`draft_logits=None` or `temperature == 0`): exact sequential PyTorch reference selecting the first NaN or lowest-index `argmax` at each step over `scores[r, step, previous, :top_k]`.
    - Sparse cache scatter (`draft_logits` provided): exact PyTorch scatter clearing prior `cached_candidate_ids[row, step, :top_k]` to `-inf` and writing `realized_scores[flat, :top_k]` at `candidate_ids[r, step, :top_k]`.
    - Probabilistic walk (`draft_logits` provided and `temperature > 0`): exact parity with upstream `CandidateSampler.sample` on the leading `num_steps` steps and statistical proposal-distribution parity under `rejection_sample`.
- **Precision criteria**:
    - Selected token IDs (`draft_tokens`), realized conditional scores copied along the walked path (`realized_scores`), cached token IDs (`cached_candidate_ids`), and scattered sparse `draft_logits` are pure indexing/data-movement outputs and must be **bit-exact** (`torch.equal` / `rtol=0, atol=0`) against the golden reference across `fp32`, `fp16`, `bf16`, `int32`, and `int64`.
    - Probabilistic Monte Carlo frequency checks follow the statistical binomial tolerance in `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash_candidate_sampler.py`.

## Origin and Differences

- **Origin**: Adapted from upstream vLLM `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py` (`_selector_walk_kernel` and `_cache_draft_logits_kernel`).
- **Differences**:
    - NPU adaptation: uses Ascend's 32-bit Philox path (`tl_rand32` + `_log1p_neg_stable`) and rejects `USE_FP64=True` because Ascend Triton has no fp64 Philox RNG.
    - Dynamic speculative decoding support: adds runtime `tokens_stride` to `_selector_walk_kernel_ascend` (default `0` for full-width upstream compatibility) and separates runtime `num_steps` from full-width `cache_steps` in `_cache_draft_logits_kernel_ascend` so narrowed passes write cleanly into full-width `draft_tokens`, `cached_candidate_ids`, and `draft_logits` caches.
    - Recompilation elimination & clean wrapper boundary: converts `num_steps`, `top_k`, `tokens_stride`, and `cache_steps` from `tl.constexpr` to runtime `do_not_specialize` scalars, disables pointer alignment specialization on all pointers, adds `int64` pointer offset promotion and explicit destination-dtype casts on all stores, and exposes `sample_dflash_candidates` as the validated Python entry point.

## Test Cases

Singlecard NPU accuracy, dynamic-K round-trip, mixed-dtype (`fp16`/`bf16` + `int32`), boundary/OOB guard, and zero serving recompilation tests live in `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash_candidate_sampler.py`. CPU wrapper validation and specialization contract tests live in `tests/ut/spec_decode/test_dynamic_sd.py` and `tests/ut/spec_decode/test_dflash2_v2.py`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash_candidate_sampler.py
pytest -sv tests/ut/spec_decode/test_dynamic_sd.py tests/ut/spec_decode/test_dflash2_v2.py
```

## Example

```python
import torch
from vllm_ascend.ops.triton.spec_decode.dflash_candidate_sampler import sample_dflash_candidates

max_reqs, num_reqs, max_steps, num_steps, top_k, vocab_size = 8, 4, 7, 3, 4, 1024
device = torch.device("npu")

candidate_ids = torch.randint(0, vocab_size, (num_reqs, num_steps, top_k), dtype=torch.int64, device=device)
scores = torch.randn(num_reqs, num_steps, top_k, top_k, dtype=torch.float32, device=device)
sample_pos = torch.arange(max_reqs * max_steps, dtype=torch.int64, device=device) + 10
idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(num_steps)
temperature = torch.full((max_reqs,), 0.8, dtype=torch.float32, device=device)
seeds = torch.arange(max_reqs, dtype=torch.int64, device=device)
draft_tokens = torch.full((max_reqs, max_steps), -1, dtype=torch.int64, device=device)
realized_scores = torch.empty((max_reqs, max_steps, top_k), dtype=torch.float32, device=device)
cached_candidate_ids = torch.zeros((max_reqs, max_steps, top_k), dtype=torch.int64, device=device)
draft_logits = torch.full((max_reqs, max_steps, vocab_size), -float("inf"), dtype=torch.float32, device=device)

sample_dflash_candidates(
    candidate_ids=candidate_ids,
    scores=scores,
    sample_pos=sample_pos,
    idx_mapping=idx_mapping,
    temperature=temperature,
    seeds=seeds,
    draft_tokens=draft_tokens,
    realized_scores=realized_scores,
    num_reqs=num_reqs,
    num_steps=num_steps,
    top_k=top_k,
    cached_candidate_ids=cached_candidate_ids,
    cache_steps=max_steps,
    draft_logits=draft_logits,
    draft_logits_row_mapping=None,
    use_fp64=False,
)
```
