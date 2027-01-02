# resample

## Description

- **Function**: Resamples the first rejected token, or the bonus token when all draft tokens are accepted, during Model Runner V2 speculative decoding on Ascend NPU. The surrounding verification kernel in `vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py` still owns draft-token verification and greedy rejected-token argmax; `resample` updates `sampled` and `num_sampled` in place.
- **Formula**: For request `r`, let `start = cu_num_logits[r]`, `step = num_sampled[r]` (rejected/bonus step on entry), `row = start + step`, `end = cu_num_logits[r + 1]`, `T = temperature[expanded_idx_mapping[row]]`, and `T_d = draft_temperature[expanded_idx_mapping[row]]` (defaults to `T` when `draft_temperature is None`). `row == end - 1` is the bonus row.
  1. **Random full-draft residual** (`T != 0`, non-bonus, valid `draft_sampled[row + 1] >= 0`, `has_draft_logits=True`):
     $$
     m_i = \max(p_i - q_i, 0), \quad
     p_i = \exp(\ell^t_i - \operatorname{LSE}_t + \log p_\tau), \quad
     q_i = \begin{cases} \exp(\ell^d_i / T_d - \operatorname{LSE}_d), & i < V_{\text{draft}}, \\ 0, & i \ge V_{\text{draft}}, \end{cases}
     $$
     where $\log p_\tau = \text{cumulative\_log\_p}[\text{row} - 1]$ when `use_block_verification=True`, `has_draft_logits=True`, and `step > 0` (otherwise `0`).
  2. **Random one-hot residual** (`T != 0`, non-bonus, valid `draft_sampled[row + 1] >= 0`, `has_draft_logits=False`):
     $$
     m_i = \begin{cases} p_i, & i \ne i_{\text{draft}}, \\ 0, & i = i_{\text{draft}}. \end{cases}
     $$
  3. **Random bonus** (`T != 0`, `row == end - 1` or invalid `draft_sampled[row + 1] < 0`): $P(i) = \operatorname{softmax}(\ell^t)_i$.
  4. **Greedy bonus** (`T == 0`, `row == end - 1`): selects the global target argmax (lowest index on ties).
  5. **Greedy non-bonus rejection** (`T == 0`, `row < end - 1`): preserves the target argmax already written by the verification kernel and advances `num_sampled[r] = step + 1`.
- **Algorithm flow** (two-stage categorical resampling with `_RESAMPLE_BLOCK_SIZE = 1024`):
  1. `_resample_kernel` flattens `(req_idx, block_idx)` into `num_reqs * ceil(vocab_size / 1024)` work items across `min(vector_core_num, total_tasks)` persistent vector-core workers:
     - Greedy non-bonus rows skip all vocabulary reads/writes immediately.
     - Greedy bonus rows compute and store only per-block `(block_max, block_argmax)` and skip `tl.exp`, `tl.sum`, and `local_mass` writes.
     - Random residual rows accumulate per-block probability mass into `local_mass`; random bonus rows store `local_max`, `local_argmax`, and local `sum(exp(logit - block_max))`.
  2. `_categorical_finalize_kernel` launches one program per request:
     - Greedy rows early-return without reading `local_mass`, `draft_sampled`, or invoking RNG: greedy bonus reduces `local_max` (sanitizing `NaN` to `-inf` and clamping `greedy_selected_block` via `tl.minimum(greedy_selected_block, num_blocks - 1)` to keep `local_argmax` loads in bounds), loads `local_argmax`, writes `sampled[r, step]`, and advances `num_sampled[r]`.
     - Random rows draw one uniform scalar `u ~ Uniform[0, 1)`, select the first block crossing `u * total_mass` (falling back to the last positive-mass block under FP32 rounding), rebuild token masses for only that 1024-token block, fall back to a cold global target-`argmax` scan over `target_logits` if total or selected-block mass underflows to zero, write the selected token into `sampled[r, step]`, and advance `num_sampled[r]`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT (A5) Products in eager execution and ACLGraph/NPUGraph capture and replay (zero host-device synchronizations). Ascend 310P uses its separate non-Triton rejection sampler path (`vllm_ascend/_310p/worker/v2/rejection_sampler.py`). **Hardware validation status**: validated locally on Ascend 910B4-1 (Atlas A2); Atlas A3 and A5 validation runs in PR CI (`tests/e2e/pull_request/two_card/ops/triton/test_resample.py`), while `tests/e2e/pull_request/ops/singlecard_ops/triton/test_resample.py` runs manually on target hardware.

## Parameters

The Python entry point is `resample(...)` in `vllm_ascend/ops/triton/spec_decode/resample.py`.

```python
def resample(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    target_logits: torch.Tensor,
    target_rejected_logsumexp: torch.Tensor,
    draft_logits: torch.Tensor | None,
    draft_rejected_logsumexp: torch.Tensor,
    cu_num_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    draft_sampled: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    has_draft_logits: bool | None = None,
    cumulative_log_p: torch.Tensor | None = None,
    use_block_verification: bool = False,
    draft_temperature: torch.Tensor | None = None,
) -> None:
```

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `sampled` | Input/Output | Output token buffer `[num_reqs, num_speculative_steps + 1]`; updated in place for random rows and greedy bonus rows | int64 | ND |
| `num_sampled` | Input/Output | Rejected/bonus step on entry `[num_reqs]`; incremented in place by `1` on exit | int32 | 1D ND |
| `target_logits` | Input | Target model logits `[num_logits, vocab_size]` | fp16 / bf16 / fp32 | 2D ND (`stride(-1) == 1`) |
| `target_rejected_logsumexp` | Input | Per-request target log-sum-exp `[num_reqs]` for rejected rows | fp32 | 1D ND |
| `draft_logits` | Input | Raw unscaled draft logits `[max_num_reqs, num_speculative_steps, draft_vocab_size]` or `None` (scaled by `1 / draft_temperature` on random full-draft residual) | fp16 / bf16 / fp32 or `None` | 3D ND (`stride(-1) == 1` when used) |
| `draft_rejected_logsumexp` | Input | Per-request temperature-scaled draft log-sum-exp `[num_reqs]` | fp32 | 1D ND |
| `cu_num_logits` | Input | Cumulative logit row offsets `[num_reqs + 1]` supporting ragged request lengths | int32 | 1D ND |
| `expanded_idx_mapping` | Input | Mapping `[num_logits]` from flattened logit row to request-state slot | int32 | 1D ND |
| `draft_sampled` | Input | Shifted draft-token stream `[num_logits]`; non-bonus reads `draft_sampled[row + 1]` (negative sentinel `-1` falls back to target softmax on random rows) | int32 / int64 | 1D ND |
| `temperature` | Input | Per-request target temperature `[max_num_reqs]`; `0.0` selects the greedy fast-path and also serves as the default when `draft_temperature is None` | fp32 | 1D ND |
| `seed` | Input | Per-request Philox RNG seed `[max_num_reqs]` | int64 | 1D ND |
| `pos` | Input | Logical token position `[num_logits]` (cast to int32 for Ascend Philox) | int32 / int64 | 1D ND |
| `has_draft_logits` | Attribute | Whether `draft_logits` holds real draft logits (`None` infers `draft_logits is not None`; pass `False` if a dummy tensor replaced `None`) | Python bool or `None` | scalar |
| `cumulative_log_p` | Input | Optional cumulative accepted log-probability ratio `[num_logits]` required when `use_block_verification=True` | fp32 or `None` | 1D ND |
| `use_block_verification` | Attribute | Enables block-verification prefix scaling (`cumulative_log_p`) for full-draft residuals | Python bool | scalar |
| `draft_temperature` | Input | Optional per-request draft sampling temperatures `[max_num_reqs]` for full-draft residuals (defaults to `temperature` when `None`) | fp32 or `None` | 1D ND |

### Internal workspace

`resample` allocates temporary per-call workspaces (`local_argmax` `[num_reqs, num_blocks]` int64, `local_max` `[num_reqs, num_blocks]` fp32, `local_mass` `[num_reqs, num_blocks]` fp32). Inactive branches may leave unused workspace cells unwritten (for example, `local_mass` is unwritten for greedy rows and greedy non-bonus rows do not consume any workspace cells).

## Constraints

- Inference-only operator with no backward path; modifies only `sampled` and `num_sampled` in place.
- `target_logits` and `draft_logits` must be contiguous along the vocabulary dimension (`stride(-1) == 1`); earlier dimensions may use arbitrary strides.
- When `has_draft_logits=True`, `draft_logits` cannot be `None`: `draft_logits.size(-1) <= target_logits.shape[1]` is asserted and target-only vocabulary columns beyond `draft_logits.size(-1)` are treated as having zero draft probability mass.
- When `use_block_verification=True`, `cumulative_log_p` must not be `None`.
- `num_reqs == 0` returns immediately as a no-op; `vocab_size == 0` raises `ValueError`.
- Callers guarantee `0 <= num_sampled[r] < cu_num_logits[r + 1] - cu_num_logits[r]` and `0 <= expanded_idx_mapping[row] < max_num_reqs`. For non-bonus rows, `draft_sampled[row + 1]` is either a valid token ID in `[0, vocab_size)` or a negative placeholder (`-1`, which falls back to target softmax on random rows and is ignored on greedy rows).
- Individual `-inf` logits are supported as zero-mass tokens and padded tail lanes are masked out. On greedy bonus rows, `NaN` block maxima are defensively replaced with `-inf` and out-of-range block selection is clamped via `tl.minimum(greedy_selected_block, num_blocks - 1)` to prevent OOB `local_argmax` reads; for target logits, stochastic exceptional (`NaN`/`+inf`/all-`-inf`) inputs retain the same undefined contract as the legacy Gumbel path.
- When the entire random residual is empty, vLLM main draws from the target distribution with a Gumbel-max scan in the cold fallback path, whereas v0.36.0 falls back to the target argmax.
- On vLLM main, when full draft logits are present and the rejected draft row has a NaN logsumexp (including all-NaN or all-`-inf` draft logits, a NaN padded tail block, or NaNs starting from step 1), both resample kernels fall back to the normalized target distribution and the verification kernel rejects the affected residual prefix (`h = 0`), so recovered tokens come from the target support. Release 0.36.0 retains the prior behavior without this fallback.
- Probability-mass arithmetic is performed in fp32 (no fp64 residual mode), and `pos` must fit in int32 for Ascend Philox.
- **Graph-mode & specialization**: Contains zero host-device synchronizations and supports ACLGraph/NPUGraph capture and replay across dynamic `temperature` (greedy/random/mixed) changes. `temperature`, `is_greedy`, and `is_bonus` are runtime device values; changing greedy vs random requests does not trigger JIT recompilation. Compile-time specialization depends only on tensor dtypes, `BLOCK_SIZE` (fixed `1024`), `PADDED_NUM_BLOCKS` (fixed per model `vocab_size`), `HAS_DRAFT_LOGITS`, `SAMPLE_EMPTY_RESIDUAL`, `USE_BLOCK_VERIFICATION`, `NAN_SAFE`, and non-suppressed strides/pointers.

## Origin and Differences

- **Origin**: Replaces the previous NPU MRV2 `_resample_kernel` / `_npu_gumbel_block_argmax` / upstream `_insert_resampled_kernel` path called from `vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py::rejection_sample`.
- **Differences**:
    - **NPU adaptation for performance**: Uses two-stage hierarchical categorical sampling over a Vector-Core-aligned 1D persistent worker grid instead of materializing full-vocabulary `-log(-log(u))` Gumbel noise, and adds a greedy fast-path (`temperature == 0.0`) that skips probability-mass exponentiation, `local_mass` stores, RNG, and categorical reduction in both kernels.
    - **vLLM-Ascend contract**: Encapsulates all temporary workspace allocations inside `resample()`, supports block verification (`cumulative_log_p`) and target/draft vocab clamping, and leaves greedy non-bonus verification token ownership in `_probabilistic_rejection_kernel`.

## Test Cases

- **Reference implementations**:
    - Deterministic and greedy paths: exact PyTorch `argmax` / constructed deterministic support (`rtol=0, atol=0`, exact integer token equality).
    - Stochastic paths: independent analytic residual/softmax probability distributions verified via `STAT_TRIALS = 4096` empirical frequencies (`rtol=0.0, atol=0.03`).
- **Covered scenarios**: Finite logits, partial `-inf`, vocabulary tail (`1023/1024/1025`), full-draft and one-hot residuals, random and greedy bonus (including dense business shape `vocab_size=151936` in `fp16`/`bf16`/`fp32`), greedy non-bonus preservation, ragged requests, shuffled `expanded_idx_mapping`, multi-block persistent-worker mixed greedy+random batches (with non-unit temperatures and untouched-slot checks), mixed greedy+stochastic batches with distinct `draft_temperature != temperature` and near-`1.0` Philox `u` finalization, negative `-1` `draft_sampled` placeholders (`has_draft_logits={False, True}`), multi-block greedy all-`-inf`/all-`NaN`/`NaN`/cross-block-tie safety (`fp16`/`bf16`/`fp32`), block verification, entropy-verify recovery, layout/wrapper error guards, and end-to-end `rejection_sample`.
- **Test commands**:
  ```bash
  pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_resample.py
  pytest -sv tests/e2e/pull_request/two_card/ops/triton/test_resample.py
  ```

## Example

```python
from vllm_ascend.ops.triton.spec_decode.resample import resample

has_draft_logits = draft_logits is not None
if draft_logits is None:
    draft_logits = target_logits.new_empty(1, 1, 1)

resample(
    sampled=sampled,
    num_sampled=num_sampled,
    target_logits=target_logits,
    target_rejected_logsumexp=target_rejected_logsumexp,
    draft_logits=draft_logits,
    draft_rejected_logsumexp=draft_rejected_logsumexp,
    cu_num_logits=cu_num_logits,
    expanded_idx_mapping=expanded_idx_mapping,
    draft_sampled=draft_sampled,
    temperature=temperature,
    seed=seed,
    pos=pos,
    has_draft_logits=has_draft_logits,
    cumulative_log_p=cumulative_log_p,
    use_block_verification=use_block_verification,
    draft_temperature=draft_temperature,
)
```
