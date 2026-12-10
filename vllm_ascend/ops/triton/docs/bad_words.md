# bad_words

Source: [sample/bad_words.py](../sample/bad_words.py) (host wrapper: `apply_bad_words`).

## Description

- **Function**: Applies bad-word filtering to sampler logits **in place**. For each token row, the kernel checks every bad word configured for the mapped request. If the completed bad word matches the prompt/output history plus any speculative-draft tokens, the bad word's final token is set to `-inf`. It replaces `vllm.v1.worker.gpu.sample.bad_words.apply_bad_words` through `vllm_ascend/triton_kernel_overrides.py`.
- **Formula**: For token row `t`, request `r = expanded_idx_mapping[t]`, bad word `b`, and its token span `[start_b, end_b)`:

    ```text
    prefix = bad_word_token_ids[r, start_b:end_b-1]
    history = all_token_ids[r, prompt_len[r]:prompt_len[r]+effective_len[t]]
              + speculative draft tokens
    if prefix_len <= effective_len[t] and history[-prefix_len:] == prefix:
        logits[t, bad_word_token_ids[r, end_b-1]] = -inf
    ```

    `effective_len` is the number of committed output tokens plus `expanded_local_pos`, so the same kernel handles ordinary decode and speculative decoding.
- **Algorithm flow** (processed row by row, independently):
  1. The host wrapper reads `num_tokens`, selects one program per available Vector Core, and launches `_bad_words_kernel`.
  2. Each program partitions the token rows into a contiguous range and loops over its assigned rows.
  3. For a row with configured bad words, the kernel loads request lengths and establishes bases for the offset table, token table, and committed output history.
  4. For every configured bad word, it compares the bad-word prefix with the request history. History positions before the current output window are read from `all_token_ids`; speculative positions are read from `input_ids`.
  5. On a complete prefix match, the final bad-word token in the row's logits is overwritten with `-inf`. Rows with no configured bad words are not modified.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products. Used by the V2 worker sampler in ordinary and speculative-decoding paths.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input/Output | Sampler logits `[num_tokens, vocab_size]`; matching final tokens are set to `-inf` in place | fp32 | ND |
| `expanded_idx_mapping` | Input | Token-row to request-state mapping `[num_tokens]` | int32 | ND |
| `bad_word_token_ids` | Input | Concatenated bad-word token IDs `[max_num_reqs, MAX_BAD_WORDS_TOTAL_TOKENS]` | int32 | ND |
| `bad_word_offsets` | Input | Per-request start/end offsets `[max_num_reqs, MAX_NUM_BAD_WORDS + 1]` | int32 | ND |
| `num_bad_words` | Input | Number of configured bad words per request `[max_num_reqs]` | int32 | ND |
| `all_token_ids` | Input | Committed prompt and output history `[max_num_reqs, max_seq_len]` | int32 | ND |
| `prompt_len` | Input | Prompt length per request `[max_num_reqs]` | int32 | ND |
| `total_len` | Input | Committed prompt-plus-output length per request `[max_num_reqs]` | int32 | ND |
| `input_ids` | Input | Current expanded batch token IDs `[num_tokens]`; speculative positions are read from this tensor | int32 | ND |
| `expanded_local_pos` | Input | Position of each expanded token within its request's current output window `[num_tokens]` | int32 | ND |
| `max_num_bad_words` | Attribute | Maximum number of bad words to inspect for each token row | int | scalar |

## Constraints

- `logits` must be 2-D with shape `[num_tokens, vocab_size]`. Only the last dimension must be contiguous; row addressing uses `logits.stride(0)`.
- The operation mutates `logits` in place and returns `None`.
- Mapping and metadata tensors must use the documented integer types and contain non-negative request indices within their corresponding request-state buffers.
- Each request's bad-word ranges must be monotonic and terminate at or before `MAX_BAD_WORDS_TOTAL_TOKENS`; token IDs must be valid queries into the logits vocabulary.
- `prompt_len` must not exceed `total_len`. The expanded mapping and local position must describe the same committed/draft split that produced `input_ids`.
- The launch grid is capped by the available Vector Core count while each program loops over its token slice, so changing `num_tokens` does not require a different launch shape. Graph mode is supported by the host-derived grid and runtime row count.

## Origin and Differences

- **Origin**: Adapted from `vllm/v1/worker/gpu/sample/bad_words.py` in vLLM and installed over the upstream wrapper by the vllm-ascend override table.
- **Differences**:
    - NPU adaptation for performance: uses a persistent Vector-Core grid with contiguous token ranges instead of one program per token, and precomputes tensor base addresses per row.
    - Modified for vllm-ascend logic: reads speculative tokens from `input_ids` at positions after the committed output history, allowing the same operator to serve both decode and draft-token filtering.

## Test Cases

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_bad_words.py` covers token counts `512`, `1024`, and `2048`, vocabulary `50257`, multiple requests, the maximum configured bad-word count, zero bad words, and the total bad-word token limit.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_bad_words.py
```

## Example

```python
from vllm_ascend.ops.triton.sample.bad_words import apply_bad_words

apply_bad_words(
    logits,
    expanded_idx_mapping,
    bad_word_token_ids,
    bad_word_offsets,
    num_bad_words,
    all_token_ids,
    prompt_len,
    total_len,
    input_ids,
    expanded_local_pos,
    max_num_bad_words,
)
```
