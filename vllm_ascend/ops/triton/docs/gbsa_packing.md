# pack_selected_kv

## Description

[Batch-invariant GBSA](../../batch_invariant/gbsa.py) calls
[pack_selected_kv](../../batch_invariant/triton/gbsa_packing.py) for unquantized attention
when `VLLM_BATCH_INVARIANT=1`. The wrapper copies selected K and V into
consecutive pages in selection order. A request then sees the same local
page layout when the scheduler assigns different source pages.

For each query row and KV head, slot `i` selects four tokens at logical
positions `4 * indices[h, r, i] + j`, where `0 <= j < 4`. The kernel looks up
the page in `source_table[r, position // 128]` and reads the token at offset
`position % 128`. After the complete groups it copies the last
`visible_lens[r] % 4` tokens. CANN reads this residual from the packed length.
The wrapper returns new tensors and leaves all input storage unchanged.

## Parameters

Here `R` is the row count, `H` the KV head count, `D` the head dimension,
`G` the number of group slots, and `P = ceil((4 * G + 3) / 128)`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| key, value | Input | Source KV pages with matching shapes | FP16 or BF16 | [pages, 128, H, D], strided |
| source_table | Input | Source page IDs per query | int32 | [R, logical pages] |
| indices | Input | Logical group IDs in selection order | int32 | [H, R, G] |
| counts | Input | Number of complete groups per row and head | int32 | [H, R] |
| visible_lens | Input | Visible token count per row | int32 | [R], contiguous |
| packed_key, packed_value | Output | Dense selected KV pages | Same as key | [R * P, 128, H, D] |
| packed_indices | Output | Consecutive group IDs followed by -1 | Same as indices | [H, R, G] |
| packed_lens | Output | Four times the complete group count plus the residual | Same as visible_lens | [R] |
| table | Output | Row-local page ranges starting at r * P | Same as source_table | [R, P] |

## Constraints

The caller passes 1 to 32 rows per launch. Counts must be in [0, G]. KV heads
share the selection and visibility for each row. Every valid logical token
must have a mapped source page. The BI backend rejects quantized KV layouts.
The adapter checks the CANN GBSA v8 metadata header for each non-split
schedule. A program packs up to eight groups. With a 256-wide head it packs
four groups (16 tokens) to keep K and V gathers within the unified buffer.
Tiling changes the number of programs and preserves the logical token order.

The two packed KV tensors occupy `2 * R * P * 128 * H * D * element_size`
bytes together, excluding metadata and allocator overhead. The kernel
specializes on `ROWS` for the packed index head stride. A full chunk uses 32
rows. The Qwen4-35B-A3B BF16 adapter pads a partial chunk to 32 before
packing and discards the padded outputs. The variable-width path used by
Qwen3.8-Flash can introduce a specialization for any size from 1 to 31.
Startup and serving compilation counts require device profiling.

## Origin and Differences

This QSA-specific Triton kernel stages KV for the existing CANN GBSA operator.
It preserves the order chosen by the indexer. The adapter separately rebuilds
the CANN schedule for each chunk and disables split-KV reduction.

## Test Cases

The CPU tests exercise packing, page relocation, metadata checks and chunk
boundaries. The A5 tests compare attention with a dense reference and check
bitwise equality across batch sizes and physical page assignments.

```bash
pytest -q tests/ut/models/qwen4_exp/test_gbsa_batch_invariant.py
pytest -q tests/e2e/pull_request/one_card/test_qwen4_gbsa_batch_invariant.py
```
