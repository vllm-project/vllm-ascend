# Pure-spec PLE decode metadata refresh (`prepare_ple_spec_decode_metadata_npu`)

## Description

- **Function**: Refresh the persistent PLE short-conv metadata buffers for a
  uniform pure speculative-decode (MTP) batch in align mode with one Triton
  launch. For each request row it selects the current conv-state block index
  from `block_table` using `seq_lens`, copies the accepted-token count, and
  fills the persistent speculative-sequence mask.
- **Formula**: For request row `r in [0, num_reqs)`:
  `start = max((seq_lens[r] - 1) // block_size, 0)`;
  `state_indices_out[r] = int32(block_table[r, start])`;
  `accepted_out[r] = int32(accepted_tokens[r])`;
  `masks_out[r] = True`.
  Rows `r >= num_reqs` are not written.
- **Algorithm flow** (processed row by row, independently):
  1. Validate the wrapper contract. Any unsupported layout or missing Triton
     returns `False` without launching so the caller keeps the upstream PLE
     metadata builder path.
  2. Launch `cdiv(num_reqs, BLOCK)` programs, each covering `BLOCK = 64` rows
     with `row = program_id(0) * BLOCK + arange(0, BLOCK)` and
     `valid = row < num_reqs`.
  3. Load `seq_lens` with its runtime stride, compute the page/state block
     index `start = max((seq_len - 1) // BLOCK_SIZE, 0)`, and gather
     `block_table[row, start]` using the runtime block-table row and column
     strides. Store the result as int32 to `state_indices_out`.
  4. Load `accepted_tokens` with its runtime stride and store it as int32 to
     `accepted_out`. Store `True` to `masks_out` for every valid row; in a
     pure-spec uniform batch every live request row is a speculative decode row.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT (A5) NPUs with Triton
  available, in the steady-state pure-spec align-mode full-graph MTP decode
  path of `PleShortConvAttentionMetadataBuilder.build`.

## Parameters

All parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `block_table` | Input | Per-request block table whose column `start` holds the request's current conv-state block | Integer tensor (model path uses int32) | 2-D `[capacity_rows, columns]` with `capacity_rows >= num_reqs`, `columns > 0`, positive row and column strides |
| `seq_lens` | Input | Current sequence length per request; determines the state block index `(seq_len - 1) // block_size` clamped to `>= 0` | Integer tensor (model path uses int32) | 1-D `[>= num_reqs]`, non-negative stride |
| `accepted_tokens` | Input | Accepted-token count per request, copied to `accepted_out` | Integer tensor (model path uses int32) | 1-D `[>= num_reqs]`, non-negative stride |
| `state_indices_out` | Output | Selected conv-state block index per request, written in place | NPU int32 | Contiguous 1-D `[>= num_reqs]`, stride 1 |
| `accepted_out` | Output | Accepted-token count per request, written in place | NPU int32 | Contiguous 1-D `[>= num_reqs]`, stride 1 |
| `masks_out` | Output | Speculative-sequence mask per request, written in place | NPU bool | Contiguous 1-D `[>= num_reqs]`, stride 1 |
| `num_reqs` | Attribute | Number of live request rows to refresh | Python int | Positive, not bool |
| `block_size` | Attribute | PLE short-conv state block size used for the page index | Python int | Positive, not bool |
| `BLOCK_SIZE`, `BLOCK` | Attribute | Compile-time kernel constants: `block_size` and `64` rows per program | Python int | N/A |

## Constraints

- All six tensors must be NPU tensors on the same device and Triton must be
  available; otherwise the wrapper returns `False` without launching. CPU
  tensors keep the upstream builder path.
- `num_reqs` and `block_size` must be positive Python integers; booleans and
  floats are rejected.
- Tensor ranks and minimum lengths are enforced: `block_table` must be 2-D
  with at least `num_reqs` rows and at least one column, and the other five
  tensors must be 1-D with at least `num_reqs` elements.
- `block_table` must have strictly positive row and column strides (expanded
  zero-stride tables are rejected). `seq_lens` and `accepted_tokens` require
  non-negative strides. Output buffers must have stride exactly 1 and exact
  dtypes `int32`, `int32`, and `bool`.
- `seq_lens` values are clamped through `start = max((seq_len - 1) // block_size, 0)`;
  callers must keep the resulting column index within the block table width
  and the table must cover the speculative block columns in align mode.
- Only rows `r < num_reqs` are written; tail capacity rows in the persistent
  output buffers are left untouched. Inputs are not modified. The output
  buffers must not alias inputs or each other.
- This is the pure-spec align-mode contract: the caller
  (`_try_ple_spec_metadata_fast` in `vllm_ascend/models/qwen4_exp/ple.py`)
  only invokes it when full graph mode and speculative decode are active, the
  cache mode is `align` (`enable_prefix_caching` enabled), PCP is disabled,
  all requests have uniform query length `spec_query_len = num_spec + 1`, all
  draft counts are non-negative, and the persistent buffers cover the batch.
  Any other layout returns to the original `PleShortConvAttentionMetadataBuilder.build`.
- Fixed-address output buffers are required for NPU graph capture and replay.
  A captured graph reads the current `seq_lens`, `accepted_tokens`, and
  `block_table` contents on every replay and writes the same persistent output
  buffers in place; changing a sequence length from `block_size` to
  `block_size + 1` moves the selected state from block column `0` to column
  `1` inside the replayed graph.
- `num_reqs` is marked `do_not_specialize`, so batch-size changes alter only
  the launch grid. The runtime stride arguments and `BLOCK_SIZE` constexpr can
  create Triton variants when they change.
- The fast path can be disabled with `VLLM_ASCEND_DISABLE_PLE_SPEC_METADATA_FAST=1`;
  disabled or rejected calls use the upstream builder unchanged.

## Origin and Differences

- **Origin**: Derived from the pure speculative-decode branch of upstream
  `PleShortConvAttentionMetadataBuilder.build`
  (`vllm/v1/attention/backends/short_conv_attn.py`) together with
  `mamba_get_block_table_tensor(..., "align")`: select column 0 of each
  request's aligned block-table window, copy `num_accepted_tokens` into the
  persistent buffer, and copy the spec-decode request mask.
- **Differences**: On Ascend, the pure-spec align path refreshes the state
  indices, accepted counts, and sequence masks in one Triton launch instead of
  a chain of small PyTorch gather/copy ops on every decode step. The launch is
  installed by patching the upstream builder in
  `vllm_ascend/models/qwen4_exp/ple.py`; upstream vLLM is not modified, and
  ineligible layouts fall back to the original builder. No new compatibility
  mode is added beyond the fast-path disable switch.

## Test Cases

CPU contract tests cover the launcher grid, strides, dtype guards, fast-path
eligibility checks, and fallback to the original builder:

```bash
pytest -q tests/ut/models/qwen4_exp/test_ple_spec_metadata.py
```

NPU regression tests exercise the compiled kernel inside an NPU graph with
fixed output buffers. Between graph replays they change a request sequence
length from `block_size` to `block_size + 1` and change accepted counts, then
compare the selected state indices, accepted counts, and sequence mask against
the original `PleShortConvAttentionMetadataBuilder.build`:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_ple_spec_metadata.py
```

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.ple_metadata import (
    prepare_ple_spec_decode_metadata_npu,
)

used = prepare_ple_spec_decode_metadata_npu(
    block_table,
    seq_lens,
    num_accepted_tokens,
    state_indices_buf,
    accepted_buf,
    masks_buf,
    num_reqs,
    block_size,
)
if not used:
    # Caller keeps the original PleShortConvAttentionMetadataBuilder path.
    ...
```
