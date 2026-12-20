# Replicated SFA DCP slot planning

## Description

- **Function**: Fill the persistent slot mapping used to write a replicated indexer cache under DCP and PCP+DCP.
- **Formula**: For token index `t`, select the first request `r` with `query_start_loc[r+1] > t`. Write `block_table[r, positions[t] // page_size] * page_size + positions[t] % page_size`. Write `-1` if `t` is outside the active query prefix or has no request owner.
- **Algorithm flow**: Each program processes a contiguous tile of 32 output elements, finds request owners using a right-sided binary search, reads the replicated page IDs and writes final slots directly. The same launch clears the unused output tail.
- **Supported modes**: Atlas A2, eager and ACLGraph. Other platforms use the existing PyTorch implementation.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query_start_loc` | Input | Cumulative query boundaries, including empty requests | int32/int64 | Contiguous 1D |
| `positions` | Input | Absolute positions of input tokens | int32/int64 | Contiguous 1D |
| `block_table` | Input | Replicated indexer page IDs | int32 | 2D, unit column stride |
| `output` | Output | Caller-owned slot buffer; fully overwritten on success | int32 | Contiguous 1D |
| `num_reqs` | Attribute | Number of requests | int | Scalar |
| `num_input_tokens` | Attribute | Padded input capacity | int | Scalar |
| `num_actual_tokens` | Attribute | Maximum active token count | int | Scalar |
| `page_size` | Attribute | Replicated view block size | int | Scalar |
| `device` | Attribute | NPU owning all input and output tensors | torch.device | Scalar |

## Constraints

- 1–1024 requests, 1–32768 output elements, and a power-of-two page size up to 512. The output capacity covers the input capacity, which covers the actual token count.
- Valid positions and cumulative boundaries obey the existing SFA metadata contract. Valid positions are non-negative and identify an allocated table column; cumulative boundaries are non-decreasing. Padded positions are ignored.
- The wrapper returns `True` after writing the output, or `False` without changing it when inputs are unsupported. The caller then uses the original tensor implementation.
- The program specializes on page size, integer pointer dtypes and binary search depth (at most 11 levels); request count, actual token count, output capacity and table row stride are runtime parameters. Cold variants compile lazily; benchmark timings exclude compilation. The existing buffers keep the same storage address across graph replay.

## Origin and Differences

- **Origin**: vLLM-Ascend's `build_sfa_dcp_replicated_slot_mapping` tensor implementation. The fused device-side address-planning approach is motivated by DeepInfer's `deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_prefill_metadata.py`.
- **Differences**: Replaces the sequence of tensor search, clamping, gather, arithmetic and fill operations with one Triton launch while preserving the replicated-view addressing and invalid-slot sentinel. It is shared by SFA CP and SFA indexer metadata builders.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sfa_dcp_slots.py
python benchmarks/benchmark_sfa_dcp_slots.py --pairs 45 --loops 12 --rounds 3
```

Slots are integer addresses, so tests require exact equality, including zero-length requests, padded output, noncontiguous table rows, dtype variants, fallback and changed ACLGraph input values. The benchmark compares the same output buffer and synchronized work in alternating order.
