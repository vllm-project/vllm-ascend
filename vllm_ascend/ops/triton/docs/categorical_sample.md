# categorical_sample

## Description

- **Function**: Samples one token per input row from the categorical distribution represented by `logits`. It is used as the Ascend NPU replacement for vLLM `gumbel_sample`: `temperature == 0` performs greedy argmax; non-zero temperature performs random categorical sampling. The implementation keeps the existing sampling interface, including optional raw-logit caching for speculative decoding.
- **Formula**:
    - Both stages add the optional DSpark Markov bias in FP32. They round the sum to the input dtype for matching dtypes and keep the FP32 sum for mixed FP16, BF16 or FP32 inputs.
    - A DSpark step can then multiply the sum by the model's output multiplier and apply `cap * tanh(x / cap)` in FP32. An explicit identity vocabulary map also rounds the result to the scatter buffer dtype. The draft cache stores the resulting pre-temperature value `z_i`. Without bias or transforms, `z_i = logits_i`.
    - The effective logit is `x_i = z_i / temperature` when `apply_temperature=True` and `temperature != 0`. Otherwise, `x_i = z_i`.
    - Greedy mode (`temperature == 0`): `sample = argmax_i x_i`.
    - Random mode (`temperature != 0`): `P(sample=i) = exp(x_i) / sum_j exp(x_j)`.
    - For numerical stability, each coarse block `b` uses `m_b = max_{i in b} x_i` and `S_b = sum_{i in b} exp(x_i - m_b)`. With `M = max_b m_b`, the global block mass is `W_b = S_b * exp(m_b - M)`.
    - A stateless uniform draw keyed by the request seed and position defines `threshold = u * sum_b W_b`. Draft sampling also uses the cache column as the speculative step when provided, so a position revisited at a different step receives a fresh draw. The same threshold is propagated through coarse-block, fine-block, and token-level cumulative masses.
- **Algorithm flow** (processed row by row, independently):
  1. Split each vocabulary row into 8192-element coarse blocks. Flatten `(token, coarse_block)` tasks and distribute them across at most the available Vector Cores.
  2. `_categorical_prepare_mass_kernel` loads each coarse block, optionally stores raw pre-temperature logits into `logits_cache`, applies temperature when requested, computes the block max/argmax, and computes probability masses. Each 8192-element block is further reduced into eight 1024-element fine-block masses.
  3. `_categorical_sample_kernel` processes token rows across at most the available Vector Cores. For random rows, it uses the prepared block masses to select one 8192-element coarse block, then uses the eight prepared fine-block masses to select one 1024-element fine block.
  4. Reload only the selected 1024 logits and their optional bias, apply the same rounding and temperature rules, compute the token masses, and locate the threshold crossing hierarchically (eight 128-element sub-block masses, then a scan inside the selected sub-block) — a flat 1024-lane cumulative sum lowers to a slow serial chain on the Vector Core.
  5. For greedy rows, use the prepared block maxima/argmax metadata to return the global argmax.
  6. During a fused DSpark step, write the sampled ID to the current draft column. Except on the last step, also copy the corresponding row of `markov_w1` into the next embedding slot.
- Calls with a Markov bias use the two-kernel path on all devices. A DSpark step requires this bias and also uses the two-kernel path for strided output writes.
- **Fused single-kernel path** (Atlas A2 and Atlas A3 with `vocab_size <= 524288`): `_fused_sample_kernel` performs the prepare scan and the coarse/fine/token selection inside one kernel, using up to the available Vector Core count with grid-stride token processing. Batch size does not restrict fused dispatch. The per-token hierarchical stats (block max/argmax, fine-block masses) stay in registers instead of global workspaces, so a call costs one launch and one output allocation instead of two launches and six workspace allocations. `NUM_BLOCKS` is compile-time specialized per padded coarse-block count and bounded at 64 (64 × 8192 = 524288 vocabulary elements). A2/A3 inputs above this vocabulary bound take the two-kernel path. Ascend 950 (A5) always takes the two-kernel path because A5 hardware is unavailable for fused performance validation. The random stream keeps the exact `tl.rand(tl.randint(seed, pos), 1)`-once-per-token call order of the two-kernel path, so under the same seed both paths produce token-for-token identical output. Draft seed stepping mirrors the two-kernel path: the cache column is applied as the speculative step only when a logits cache is supplied.
- **Supported modes**:
    - Atlas A2 and Atlas A3: fused single-kernel path for `vocab_size <= 524288`; two-kernel path for larger vocabularies.
    - Ascend 950 (A5): two-kernel path for all supported shapes. The fused path remains disabled pending A5 performance validation.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input | Logits with shape `[num_tokens, vocab_size]` and contiguous vocabulary dimension | fp32 / fp16 / bf16 | ND |
| `bias` | Input | Optional DSpark Markov bias with the same shape as `logits` and contiguous vocabulary dimension. Its row stride can differ from that of `logits`. | fp32 / fp16 / bf16 | ND |
| `dspark_step` | Input/Output | Optional Ascend-only step with a writable token column, replicated embedding table, optional next embedding view and output transform parameters | DSparkStep | mixed |
| `expanded_idx_mapping` | Input | Maps each token row to a request-state index, shape `[num_tokens]` | int32 | ND |
| `temperature` | Input | Per-request temperature, shape `[max_num_reqs]`; `0` selects greedy mode | fp32 | ND |
| `seed` | Input | Per-request stateless RNG seed, shape `[max_num_reqs]` | int64 | ND |
| `pos` | Input | Per-token RNG position, shape `[num_tokens]`; converted to int32 inside the Triton sampling kernel | int32 / int64 | ND |
| `apply_temperature` | Attribute | If `True`, non-zero-temperature rows use `logits / temperature`; if `False`, logits are sampled as provided | bool | scalar |
| `is_drafting` | Attribute | If `True`, adds a fixed RNG-position salt to keep the optional drafting stream separate | bool | scalar |
| `logits_cache` | Input/Output | Optional cache buffer `[max_num_reqs, num_cols, cache_vocab_size]` storing logits after any bias addition and before temperature scaling | fp32 / fp16 / bf16 | ND |
| `logits_cache_col` | Input | Optional cache-column selector; either a scalar or shape `[num_tokens]` | int32 | scalar / ND |
| `use_fp64` | Attribute | Compatibility argument; must be `False` on this NPU implementation | bool | scalar |
| `sampled_token_ids` | Output | Sampled token ID for each input row, shape `[num_tokens]` | int64 | ND |

## Constraints

- `logits` must be rank 2 with shape `[num_tokens, vocab_size]`, `vocab_size > 0`, and `logits.stride(-1) == 1`.
- `expanded_idx_mapping.shape == [num_tokens]`; valid rows index `temperature` and `seed` by request state. A negative mapping is treated as an invalid/padded request by the kernel and must not be used to write `logits_cache`.
- `temperature.shape[0]` and `seed.shape[0]` must cover every non-negative request index referenced by `expanded_idx_mapping`. Temperature values are expected to be non-negative.
- `temperature == 0` is greedy mode. For non-zero temperature, random sampling is categorical. `apply_temperature=False` means the caller has already applied any required temperature scaling.
- `pos.shape == [num_tokens]`. The NPU RNG path converts positions to int32; inference positions must therefore remain within the supported int32 range.
- The vocabulary size does not need to be divisible by 8192 or 1024. Tail elements are masked. The long-vocabulary inference shape `vocab_size=151936` therefore exercises both coarse and fine tail handling.
- `logits_cache`, when provided, must satisfy `logits_cache.size(-1) >= vocab_size`. Cache values are written before temperature scaling.
- `logits_cache_col`, when provided, must be either a 0-D scalar tensor or a tensor with one column index per token. If multiple tokens map to the same `(request, cache_col)` location, their cache writes alias; callers requiring deterministic cache contents must avoid that mapping.
- `use_fp64=True` is not supported and raises `NotImplementedError`.
- Finite logits and `-inf` masking are supported. NaN and `+inf` inputs do not have an additional operator-specific normalization contract.
- The Python wrapper obtains `num_tokens` and `vocab_size` from tensor shape metadata; it does not perform a device-to-host `.item()` synchronization. Runtime task counts are passed to Triton as scalar kernel arguments.
- The implementation introduces no explicit device-to-host synchronization. The single-operator accuracy tests run eagerly; graph-capture behavior is validated by higher-level vLLM/vLLM-Ascend integration tests rather than by this single-operator test.

## Origin and Differences

The fused DSpark loop uses the standard non-recurrent Markov head for full-vocabulary probabilistic drafting. It retains the model's bias GEMM. A step receives the predicted position `P` and keys its draw by `P - 1`. Ordinary callers still supply the RNG position directly. Both paths accept strided position and request-index columns.

The first embedding comes from the anchor. With adaptive verification and a trained confidence head, the persistent buffer has shape `[requests, steps, rank]`. Its flattened view feeds the confidence head in request order. Otherwise all steps reuse one slot per request. Reduced vocabularies, non-identity maps, watermarking, recurrent heads, online acceptance estimation and custom transforms without declared parameters retain upstream sampling.

- **Origin**: Replaces the `gumbel_sample` path from `vllm/v1/worker/gpu/sample/gumbel.py` for Ascend NPU. Gumbel-Max and direct categorical sampling represent the same categorical distribution for non-zero temperature.
- **Differences**:
    - NPU adaptation for performance: replaces per-vocabulary Gumbel RNG and two logarithms with one stateless uniform draw per sampled row plus hierarchical probability-mass selection. The prepare stage uses 8192-element coarse blocks and stores eight 1024-element fine-block masses so the final sampling stage reloads only one 1024-element block.
    - NPU adaptation for performance: flattens `(token, coarse_block)` work and limits launches to the available Vector Core count; the sampling stage similarly distributes token rows over the available Vector Cores.
    - Modified for vllm-ascend logic: preserves the existing sampling call contract, including per-request temperature/seed, request-index mapping, optional pre-temperature `logits_cache`, scalar or per-token cache columns, and greedy rows mixed with random rows.
    - Random sampling is distribution-equivalent to Gumbel-Max but does not consume random numbers in the same way. Therefore the same `seed`/`pos` is deterministic within `categorical_sample`, but is not required to return the exact same token sequence as the previous Gumbel implementation.
    - FP64/fixed-point sampling is not added by this operator; `use_fp64=True` remains unsupported on NPU.

## Test Cases

The DSpark case compares sampled IDs and cached logits exactly against sampling from `logits + bias` with the same seed and positions. It covers a strided draft step, a partial final block, and a near tie that rounds to a tie in FP16 and BF16.

The multi-step case checks draft columns, mapped cache rows and confidence inputs against explicit embedding lookups. It covers both single-slot reuse and an identity map with output scaling and soft capping.

The single-operator tests use the long-vocabulary inference shape `vocab_size=151936`, which is not divisible by either the 8192 coarse block or the 1024 fine block and therefore covers hierarchy-tail masking. Batch/token counts include `1`, `16`, and `64`, matching the operator's long-vocabulary performance validation range. Greedy and cache results are checked bit-exact. Random sampling cannot be validated by exact token equality against Gumbel-Max because the RNG consumption pattern is intentionally different; the tests instead cover deterministic replay, mixed greedy/random rows, exact single-support sampling across hierarchy boundaries, temperature-scaling equivalence, cache semantics, and an equal-mass finite-support distribution sanity check.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_categorical_sample.py
```
