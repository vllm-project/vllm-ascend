# penalties

Source: [sample/penalties.py](../sample/penalties.py) (host wrapper: `apply_penalties`).

## Description

- **Function**: Applies repetition, frequency, and presence penalties to sampler logits **in place**. Prompt token presence comes from the packed prompt bitmap, while output counts include committed output history and speculative-draft tokens before the current row. It replaces `vllm.v1.worker.gpu.sample.penalties.apply_penalties` through `vllm_ascend/triton_kernel_overrides.py`.
- **Formula**: For token row `t`, request `r = expanded_idx_mapping[t]`, vocabulary item `v`, and `present = prompt_mask[r, v] or output_count[r, v] > 0`:

    ```text
    repetition_scale = repetition_penalty[r] if present else 1.0
    logits[t,v] = logits[t,v] / repetition_scale  if logits[t,v] > 0
    logits[t,v] = logits[t,v] * repetition_scale  otherwise
    logits[t,v] -= frequency_penalty[r] * output_count[r,v]
    logits[t,v] -= presence_penalty[r]  if present
    ```

    Output counts include `output_bin_counts[r,v]` plus occurrences in the request's speculative prefix, when one exists.
- **Algorithm flow** (processed in flattened `(token, vocabulary block)` tiles):
  1. The host wrapper returns immediately for an empty batch, derives the number of fixed-size vocabulary blocks, and launches one program per available Vector Core.
  2. Each program owns a contiguous range of `(token, block)` tiles. For each row touched by its range, it loads the three penalty values and skips rows where all penalties are disabled.
  3. For each vocabulary block, the kernel loads the base output counts and adds occurrences from the preceding draft positions.
  4. It unpacks the request's prompt-presence bitmap and computes the repetition scale, then applies frequency and presence adjustments before storing the block back to the in-place output.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products. Used by the V2 worker sampler in ordinary and speculative-decoding paths.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input/Output | Sampler logits `[num_tokens, vocab_size]`; penalties are applied in place | fp32 | ND |
| `expanded_idx_mapping` | Input | Token-row to request-state mapping `[num_tokens]` | int32 | ND |
| `token_ids` | Input | Expanded batch token IDs `[num_tokens]`; used for speculative-prefix occurrence counts | int32 | ND |
| `expanded_local_pos` | Input | Position of each expanded token within its request's current output window `[num_tokens]` | int32 | ND |
| `repetition_penalty` | Input | Repetition penalty per request `[max_num_reqs]`; `1.0` disables it | fp32 | ND |
| `frequency_penalty` | Input | Frequency penalty per request `[max_num_reqs]`; `0.0` disables it | fp32 | ND |
| `presence_penalty` | Input | Presence penalty per request `[max_num_reqs]`; `0.0` disables it | fp32 | ND |
| `prompt_bin_mask` | Input | Bit-packed prompt presence bitmap `[max_num_reqs, ceil(vocab_size / 32)]` | int32 | ND |
| `output_bin_counts` | Input | Persisted committed output-token counts `[max_num_reqs, vocab_size]` | int32 | ND |

## Constraints

- `logits` must be 2-D `[num_tokens, vocab_size]` with fp32 values. Only the last dimension must be contiguous; row addressing uses `logits.stride(0)`.
- The operation mutates `logits` in place and returns `None`. `output_bin_counts` is read but not updated.
- `expanded_idx_mapping`, the three penalty vectors, `token_ids`, and `expanded_local_pos` must be contiguous because the kernel receives no stride for them.
- Request indices in `expanded_idx_mapping` must be valid rows of every per-request input. `expanded_local_pos` must not exceed the available prefix of token rows for its request.
- `prompt_bin_mask` uses little-endian bit packing with one int32 word per 32 vocabulary entries. Unused trailing bits should be zero.
- Vocabulary tiles are fixed at `VOCAB_BLOCK_SIZE = 4096`; the final tile is masked by `vocab_size`. `NUM_VOCAB_BLOCKS` is a compile-time key, while request and work counts remain runtime values.
- The number of programs is bounded by the available Vector Core count. Graph mode is supported by the host-derived grid and runtime work count.

## Origin and Differences

- **Origin**: Adapted from `vllm/v1/worker/gpu/sample/penalties.py` in vLLM and installed over the upstream wrapper by the vllm-ascend override table.
- **Differences**:
    - NPU adaptation for performance: flattens token/vocabulary work into balanced tile ranges across a fixed Vector-Core grid, uses a fixed 4096-element vocabulary tile, and accumulates speculative counts in-block without rewriting shared output counts.
    - Modified for vllm-ascend logic: loads packed prompt presence directly from the persistent bitmap and combines it with committed and speculative output counts in one pass.

## Test Cases

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_penality.py` covers all penalty enable/disable combinations, mixed-penalty batches, exact and partial vocabulary blocks, speculative positions `0`, `1`, and `3`, worker-count invariance, and large vocabulary sizes including `12800`, `16384`, and `151936`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_penality.py
```

## Example

```python
from vllm_ascend.ops.triton.sample.penalties import apply_penalties

apply_penalties(
    logits,
    expanded_idx_mapping,
    token_ids,
    expanded_local_pos,
    repetition_penalty,
    frequency_penalty,
    presence_penalty,
    prompt_bin_mask,
    output_bin_counts,
)
```
