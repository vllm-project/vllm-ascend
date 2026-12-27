# dflash2_fused_score_walk

## Description

- **Function**: Fuses DFlash2 pairwise candidate edge scoring with the sequential candidate-selector path walk so each speculative step scores only the single realized predecessor token instead of materializing the full `[num_reqs, num_steps, top_k, top_k]` transition tensor in HBM.
- **Formula**:
  For request $b \in [0, B)$ with valid `req_state_idx[b * L] >= 0` and initial predecessor $p_{b, 0} = \text{anchor\_token\_ids}[b]$, each speculative step $t \in [0, L)$ computes:
  $$s_{b, t, k} = u_{b, t, k} + \sum_{r=0}^{R-1} \left(P[p_{b, t}, r] \cdot h_{b, t, r}\right) S[c_{b, t, k}, r], \quad k \in [0, K)$$
  where $P, S \in \mathbb{R}^{V \times R}$ are the predecessor and successor codebooks, $h_{b, t} \in \mathbb{R}^R$ is the projected draft hidden state, $c_{b, t, k}$ are the candidate token IDs, and $u_{b, t, k}$ are the unary candidate logits. Greedy steps pick $i^* = \arg\max_k s_{b, t, k}$ (preserving `torch.argmax` first-NaN and lowest-index tie semantics); probabilistic steps add Philox Gumbel noise to $s_{b, t, k} / T_b$ before selecting $i^*$, write the realized row $s_{b, t, :}$ to `realized_scores`, write $c_{b, t, i^*}$ to `draft_tokens[b, t]`, and set $p_{b, t+1} = c_{b, t, i^*}$.
- **Algorithm flow** (processed row by row, independently):
  1. Launch one Triton program per request (`grid = (num_reqs,)`).
  2. Load `req_state = req_state_idx[row * NUM_STEPS]`; return immediately without reading per-request state or writing outputs if `req_state < 0` (graph-padded slot).
  3. Load `temperature[req_state]`, `seeds[req_state]`, and strided `anchor_token_ids[row]`.
  4. For each step `0 .. NUM_STEPS - 1`, clamp codebook indices into `[0, vocab_size - 1]`, initialize `scores` from `unary_logits[row, step]`, and accumulate `sum_r (P[prev_token, r] * h[row, step, r]) * S[cand_ids, r]` in FP32 across tiles of `BLOCK_R <= 128`.
  5. Apply greedy or Gumbel-max selection matching `_selector_walk_kernel_ascend` (clamping the selected candidate offset to `TOP_K - 1` so all-`-inf` rows never read beyond the step's candidates), store `scores` into `realized_scores[row, step]` and the selected token into `draft_tokens[row, step]`, and advance `prev_token`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products. Validated on Atlas A3 (`Ascend910_9362`).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `predecessor_codebook` | Input | Predecessor token codebook `[vocab_size, rank]` | bf16 / fp16 / fp32 | 2D dense tensor |
| `successor_codebook` | Input | Successor token codebook `[vocab_size, rank]` | bf16 / fp16 / fp32 | 2D dense tensor |
| `candidate_ids` | Input | Per-step Top-K candidate token IDs `[num_reqs, num_steps, top_k]` | int64 / int32 | 3D tensor |
| `unary_logits` | Input | Per-step Top-K unary candidate logits `[num_reqs, num_steps, top_k]` | fp32 / bf16 / fp16 | 3D tensor |
| `projected_hidden` | Input | Projected draft hidden states `[num_reqs, num_steps, rank]` | bf16 / fp16 / fp32 | 3D tensor |
| `anchor_token_ids` | Input | Per-request initial anchor token ID `[num_reqs]` (strided views supported) | int64 / int32 | 1D tensor |
| `sample_pos` | Input | Flattened target positions `[>= num_reqs * num_steps]` for Gumbel seeding | int64 / int32 | 1D tensor |
| `req_state_idx` | Input | Flattened request-state index mapping `[>= num_reqs * num_steps]`; negative marks padded requests | int32 / int64 | 1D tensor |
| `temperature` | Input | Per-request sampling temperature `[max_num_reqs]` | fp32 | 1D tensor |
| `seeds` | Input | Per-request RNG seeds `[max_num_reqs]` | int64 | 1D tensor |
| `draft_tokens` | Output | Selected draft token IDs `[>= num_reqs, num_steps]`, updated in place | int64 / int32 | 2D tensor |
| `realized_scores` | Output | Realized step edge+unary scores `[>= num_reqs, num_steps, top_k]`, updated in place | fp32 | 3D tensor |
| `sample_probabilistic` | Attribute | Whether to apply temperature + Gumbel noise (`draft_logits is not None`) | bool | N/A |
| `use_fp64` | Attribute | Compile-time guard; FP64 Gumbel is rejected via `tl.static_assert` on NPU | bool | N/A |

## Constraints

- `vocab_size > 0`, `rank > 0`, `num_steps > 0`, and `top_k > 0`; `num_reqs == 0` is a no-op.
- `realized_scores` must have unit inner stride (`stride(-1) == 1`); `candidate_ids` and 1D vectors (`sample_pos`, `req_state_idx`, `temperature`, `seeds`) are made contiguous if needed (matching `CandidateSampler._cache_draft_logits`), `predecessor_codebook`, `successor_codebook`, `unary_logits`, and `projected_hidden` are made contiguous only if `stride(-1) != 1`, and `anchor_token_ids` and `draft_tokens` preserve arbitrary strides without copying.
- Token IDs used to index the codebooks are clamped to `[0, vocab_size - 1]` so dummy warmup / graph-capture buffers cannot read out of bounds.
- Compatible with eager execution and `CUDAGraphMode.FULL` ACLGraph capture/replay (`do_not_specialize` suppresses batch/stride/rank recompilation).

## Origin and Differences

- **Origin**: Developed for `vllm-ascend` by fusing `vllm_ascend.models.qwen3_dflash2._score_edges` and `vllm_ascend.worker.v2.spec_decode.dflash2.speculator._selector_walk_kernel_ascend` (adapted from upstream `vllm.v1.worker.gpu.spec_decode.dflash2.speculator._selector_walk_kernel`).
- **Differences**:
    - Eliminates the `[num_reqs, num_steps, top_k]` predecessor ID `cat`/`expand`, the $K\times$ redundant predecessor codebook gathers, the `[num_reqs, num_steps, top_k, top_k]` `einsum` + broadcast-add HBM round-trip, and 5 intermediate kernel launches per draft step.
    - Accumulates $(P[p_t] \odot h_t) \cdot S[c_{t, k}]$ directly in FP32 across arbitrary `rank` tiles (`BLOCK_R <= 128`) while preserving exact Philox Gumbel noise parity and greedy NaN/tie-breaking semantics with `_selector_walk_kernel_ascend`.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash2_selector_walk.py
```
