# temperature

Source: [sample/temperature.py](../sample/temperature.py) (host wrapper: `apply_temperature`).

## Description

- **Function**: Divides each sampler-logits row by its request temperature **in place**. Temperature `0.0` means greedy sampling and temperature `1.0` is a no-op, so both values leave the row unchanged. It replaces `vllm.v1.worker.gpu.sample.gumbel.apply_temperature` through `vllm_ascend/triton_kernel_overrides.py`.
- **Formula**: For token row `t` and `r = expanded_idx_mapping[t]`:

    ```text
    if temperature[r] in {0.0, 1.0}:
        out[t, :] = in[t, :]
    else:
        out[t, :] = in[t, :] / temperature[r]
    ```

    The division is evaluated in fp32 and stored through the original logits dtype.
- **Algorithm flow** (processed row by row, independently):
  1. The host wrapper derives the number of vocabulary blocks using the fixed `BLOCK_SIZE = 44032`.
  2. It launches a 2-D grid `[num_tokens, num_blocks]` with `multibuffer=False`.
  3. Each program loads its request temperature. Temperatures `0.0` and `1.0` return before loading logits.
  4. For an active temperature, the program loads one vocabulary tile, casts it to fp32, divides by the temperature, and stores the result back to the same row. The final tile is masked by `vocab_size`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products. Used by the V2 worker sampler when temperature scaling is required before sampling.

## Parameters

> [!NOTE]
> All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `logits` | Input/Output | Sampler logits `[num_tokens, vocab_size]`; scaled in place | fp32 | ND |
| `expanded_idx_mapping` | Input | Token-row to request-state mapping `[num_tokens]` | int32 | ND |
| `temperature` | Input | Temperature per request `[max_num_reqs]`; `0.0` and `1.0` are no-ops | fp32 | ND |

## Constraints

- `logits` must be 2-D `[num_tokens, vocab_size]` with fp32 values. Only the last dimension must be contiguous; row addressing uses `logits.stride(0)`.
- The operation mutates `logits` in place and returns `None`.
- `expanded_idx_mapping` and `temperature` must be contiguous one-dimensional tensors. Mapping values must index valid temperature entries.
- Negative temperatures are invalid for sampling semantics. Non-zero, non-one values are used as the fp32 divisor.
- `BLOCK_SIZE` is fixed at `44032` elements so one fp32 working vector fits the Ascend A2/A3 UB budget. `logits_stride` and `vocab_size` are runtime arguments marked `do_not_specialize`; the grid depends only on host-side shapes.
- The launch sets `multibuffer=False`. Graph mode is supported because all launch dimensions are host-derived from tensor shapes.

## Origin and Differences

- **Origin**: Adapted from `vllm/v1/worker/gpu/sample/gumbel.py` in vLLM and installed over the upstream wrapper by the vllm-ascend override table.
- **Differences**:
    - NPU adaptation for performance: tiles the vocabulary at `44032` fp32 elements to fit the Ascend UB budget and splits the row across the second grid dimension.
    - Modified for vllm-ascend logic: returns before loading logits for the temperature `0.0` and `1.0` fast paths, and suppresses specialization on the row stride and vocabulary size.

## Test Cases

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_temperature.py` covers model vocabulary sizes `32000`, `50257`, `65024`, `128256`, and `151936`, including the `0.0` and `1.0` no-op paths. `tests/e2e/pull_request/one_card/test_gumbel_sampling.py` adds token shapes up to `64 x 151936` and explicit skip-path coverage.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_temperature.py
```

## Example

```python
from vllm_ascend.ops.triton.sample.temperature import apply_temperature

apply_temperature(logits, expanded_idx_mapping, temperature)
```
