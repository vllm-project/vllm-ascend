# qsa_c8_post_qli

## Description

- **Function**: Fuses `QuantLightningIndexerV2` group-index masking + causal open-group tail packing (`compact_indices_out`, preserving the MTP `skip_topk` selection buffer contract) with sorted `GenericBlockSparseAttention` sparse index, count, visibility, `used_q`, and optional INT8 C8 query preparation into one row-wise AIV launch (`pack_and_prepare_qsa_gbsa_inputs`).
- **Supported modes**: Atlas A2 and Atlas A3 Products (INT8 C8 QSA decode).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `raw_block_indices` | Input | Unpacked top-k compressed group IDs from `QuantLightningIndexerV2` `[N, G]` | `INT32` | Strided 2D |
| `compact_indices_out` | Output | Saved selection buffer `[N, G + 3]` (`topk_indices_buffer[:N, :G+3]`) | `INT32` | Strided 2D |
| `logical_positions`, `seq_lens`, `token_to_req` | Input | Per-token positions `[N]`, request lengths `[R]`, and request IDs `[N]` | `INT32` / `INT64` | 1D |
| `block_table` | Input | Paged main KV block table `[R, C]` | `INT32` | Strided 2D |
| `sparse_idx`, `sparse_count`, `visible`, `cu_query`, `row_table` | Return Outputs | Sorted per-KV-head GBSA indices `[H_kv, N, G]`, counts `[H_kv, N]`, KV lengths, query offsets, and page table | `INT32`, `INT64` | Contiguous ND |
| `used_q_out` | Optional Output | Clamped causal query span per request `[R]` | `INT32` | Contiguous 1D |

## Constraints

- Requires `compact_indices_out.shape == (N, G + 3)` and `compress_ratio == 4`.
- Keeps masked `group` and causal `tail_tokens` in UB registers across the `compact_indices_out` write and `tl.extra.cann.extension.sort` GBSA preparation, avoiding an HBM write-then-read round-trip between `QLIv2` and `GBSA`.

## Origin and Differences

- **Origin**: Fuses `pack_qsa_group_indices_npu` (`vllm_ascend/ops/triton/qwen4_exp/qsa.py`) and `prepare_qsa_gbsa_inputs` (`vllm_ascend/ops/triton/qwen4_exp/gbsa_input_preparation.py`).
- **Differences**: Eliminates the intermediate HBM round-trip on `topk_indices_buffer` in INT8 C8 decode while still writing `compact_indices_out` for downstream MTP `skip_topk` steps.

## Test Cases

```bash
pytest -q tests/ut/models/qwen4_exp/test_qsa_dualstream.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```
