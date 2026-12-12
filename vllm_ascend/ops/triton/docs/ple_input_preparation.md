# Qwen4Exp PLE input preparation (`prepare_ple_inputs`)

## Description

- **Function** — Prepare the query offsets and token history used by Qwen4Exp Per-Layer Embedding (PLE) in one Triton launch. `AscendQwen4ExpModelState.prepare_inputs` calls the operator when PLE is enabled and Triton is available on the NPU.
- **Formula** — For each live row `r`, let `request = idx_mapping[r]` and `H = ngram_context.shape[1]`. The history ends at `num_computed_tokens[request]` for ordinary batches and at `seq_lens[r] - (query_start_loc[r + 1] - query_start_loc[r])` for a local PCP segment. Column `c` reads token `end - H + c` from the request's token history. Positions outside the history range produce the EOS token. The output offset at `r` is `query_start_loc[r]` through the final padded request boundary and `num_tokens` across the rest of the buffer.
- **Algorithm flow** — Each Triton program processes a tile of request rows. It writes the offset prefix and tail, computes each live row's history end, and gathers the history directly into the context buffer. Padding rows receive EOS. Masked lanes use in-bounds addresses, and tiles with zero live rows skip request-state and history loads.
- **Supported modes** — Ordinary and PCP batches use the same operator with separate compile-time branches. The model-level performance comparison was measured on two Atlas 910B devices. A3 and Ascend 950 use the same dispatch and still need hardware validation.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `input_batch` | Input | Supplies request counts, live token count, batch mode, query boundaries, request mapping, and PCP-local sequence lengths. | `InputBatch` | See tensor constraints below |
| `req_states` | Input | Supplies the per-request computed token count and token history. | `RequestState` | See tensor constraints below |
| `ngram_context` | Output | Persistent history buffer updated in-place. | `torch.int32` | Contiguous `[request_capacity, H]` |
| `ple_query_start_loc` | Output | Persistent query boundary buffer updated in-place. | `torch.int32` | Contiguous `[request_capacity + 1]` |
| `eos_token_id` | Attribute | Token ID used for unavailable history and context padding. | `int` | Scalar |
| Return value | Output | Query offset and n-gram context views, in that order. | `tuple[Tensor, Tensor]` | Offsets cover `padded_requests + 1` entries. Context covers `padded_requests` rows for PCP and the full buffer for ordinary batches. |

## Constraints

- `query_start_loc`, `idx_mapping`, `seq_lens`, and `num_computed_tokens.gpu` are contiguous one-dimensional integer tensors. The query boundary array covers the padded request count plus one. The mapping and PCP sequence length arrays cover all live rows. Request indices address the same request state slots in the computed-token vector and history table.
- `all_token_ids.gpu` exposes a two-dimensional `int32` history table with contiguous entries within each row. The kernel uses the tensor's row stride. The serving runtime may expose this table through a mapped host allocation.
- `0 <= num_reqs <= num_reqs_after_padding <= request_capacity` and `H > 0`. PCP writes context through the padded request count. Several local PCP rows may refer to the same request and use different history ends.
- Both output buffers live on the input device. Their addresses are reused for FULL ACL Graph replay. The wrapper returns views of those buffers and refreshes their contents before the model consumes them.
- The kernel specializes on PCP mode, history geometry, context length, and tile sizes. The live and padded counts, token count, and output extents are runtime arguments. The wrapper launches once per call and creates no intermediate tensors for the context gather.

## Origin and Differences

- **Origin** — New Ascend Triton kernel following the input preparation in upstream `Qwen4ExpModelState.prepare_inputs` and `_prepare_ngram_context`, including the Ascend PCP history end calculation.
- **Differences** — The upstream path copies query boundaries, fills the unused offsets and context, builds history indices, gathers tokens, and copies the result. The fused kernel writes both persistent buffers directly. The model state retains its existing Torch fallback when the fused path is unavailable.

## Test Cases

The single-operator regression checks exact integer values and output addresses for ordinary and PCP batches. It covers zero live requests, short history that needs EOS, repeated PCP request IDs, nonzero-width padded query offsets, and tiles that extend past the output buffers.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_ple_input_preparation.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/qwen4_exp/test_input_adapter.py -k test_model_state
```
