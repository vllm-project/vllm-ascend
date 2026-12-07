# pack_qsa_group_indices_npu: full-visible mode

## Description

- **Function**: Generate all legal QSA group IDs and open-group token IDs for a fully visible short prefill. Overwrite the caller's full selection buffer in one launch, preserving its address and strides.
- **Formula**: For logical position `p`, let `V=p+1`, `G=min(V//r, seq_len//r, K//r)`. Group columns `j<G` contain `j`; other group columns contain `-1`. Tail columns start at `K//r` and contain `r*(V//r)+t` for the valid residual tokens. All remaining columns contain `-1`. Invalid request IDs use a zero sequence length, matching the existing packer.
- **Algorithm flow**: The existing packer kernel specializes on `FULL_VISIBLE`: one program per query row loads position, request and device sequence length, then writes group, tail and unused columns. The normal selected-group packing path retains its existing behavior. No score, sort, temporary group buffer or host device-value read is needed.
- **Supported modes**: Intended for Atlas A2, Atlas A3 and 950 products with Triton. NPU compilation, accuracy and performance are pending hardware validation. Production use is restricted to eager, ordinary non-speculative pure prefill, PCP/DCP 1 and BF16 main KV.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| block_indices | Input | `None` for full-visible mode; normal mode takes selected group IDs | INT32 or None | `[T,K/r]` or None |
| query_positions | Input | Logical positions for each live row | INT32/INT64 | contiguous `[T]` |
| sequence_lengths | Input | Current original-token lengths | INT32/INT64 | strided `[B]` |
| token_to_req | Input | Request index for each row | INT32/INT64 | contiguous `[T]` |
| compress_ratio | Attribute | Positive compression ratio `r` | int | scalar |
| token_topk | Attribute | Positive original-token budget `K`, divisible by `r` | int | scalar |
| out | Output, optional | Fully overwritten selection buffer; allocated when omitted | INT32 | `[T,K+r-1]`, dense columns, nonoverlapping rows |

## Constraints

All tensors share an NPU device. The caller must prove every request's total visible length is at most `K+r-1`; the wrapper does not synchronize device values to check this. The bound is derived from each actual indexer's model configuration as `K+r-1`; if layer budgets differ, the smallest bound is used for whole-step eligibility. Positive divisible budget/ratio geometry is required, as in the normal packer. There is no optimization-specific fixed budget. The compression ratio must match the existing GBSA consumer contract (`GBSA_COMPRESS_RATIO`, currently 4); this change does not extend consumer support. With `K=2048,r=4`, 2052 tokens retain native LightningIndexerV2. CPU upper bounds come from the current runner batch, including cached prefixes and prior chunks. Missing metadata, dummy/profile, capture, graph execution, mixed batches, decode, speculation and context parallelism retain the baseline.

Only the output tensor is mutated. Raw/compressed index K, main KV, projection, normalization, RoPE, output gate and connector transactions stay on the existing path. No cross-step selection cache is introduced. Shared TopK reuse still takes precedence.

Full-visible mode has a power-of-two column tile derived from `K+r-1` (4096 for `K=2048,r=4`). Normal mode keeps the original compact tile. Budget, ratio and mode are constexpr; lengths and request contents are runtime values. Row count affects the grid, while scalar strides and request count may induce normal Triton alignment specializations. There is no autotuning or new warmup registry. First eligible eager prefill may compile the kernel; compilation counts and steady-state impact need hardware measurement.

## Origin and Differences

- **Origin**: The masks and tail arithmetic follow `_pack_qsa_group_indices_kernel` in `qwen4_exp/qsa.py`.
- **Differences**: Passing `block_indices=None` selects full-visible specialization: generate ascending group IDs directly, and overwrite the entire upstream ABI width. No separate kernel or wrapper is added. Native TopK may return another group order; valid group sets must match, and downstream numerical tolerance must be measured. Negative malformed positions retain the packer's arithmetic; negative IDs remain invalid.

## Test Cases

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_full_visible.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/ut/models/qwen4_exp/test_full_visible.py tests/ut/models/qwen4_exp/test_input_adapter.py
```

The NPU tests compare all 1–2051 positions and invalid rows against the existing packer, check a strided stable output with guard columns, compare native LI selected sets, and compare both Union GBSA and GBSA outputs for BF16/256-wide main attention. Index outputs require exact set/tail equality; attention requires at least 99% within `atol=rtol=2^-6` and maximum absolute error at most 1. These tests are provided but were not run on NPU. They do not replace whole-model state, accuracy or service throughput validation.
