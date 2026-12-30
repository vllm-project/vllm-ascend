# HY4 Flash engram_hash

## Description

- **Function**: Prepare request-local n-gram hashes, lookback tokens and optional RoPE input buffers.
- **Location and callers**: [implementation](../hy_v4_flash/engram_hash.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/engram.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `rolling_n = XOR_j(token_map[token_(t-j)] * multiplier[layer,j]) using wrapped signed 64-bit arithmetic; hash_head = positive_mod(rolling_n, prime) + offset. Invalid current/padding/visual tokens produce -1.`
- **Algorithm flow**: Gather each request history, remap token IDs, accumulate rolling hashes and store int32 IDs. The fused decode entry may also prepare positions/RoPE and packed hash storage from the same request mapping.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
flash_prefill_hash(input_ids, lookback, starts, num_valid, token_map, multipliers, primes, offsets, output, pad_id, pad_token_id, visual_ids, *, query_starts=None)
fused_engram_hashes(input_ids, query_start_loc, idx_mapping, num_computed_tokens, all_token_ids, token_map, multipliers, primes, offsets, pad_id, pad_token_id, visual_ids, output, *, num_reqs=None, max_query_len=MAX_FUSED_QUERY_LEN, rope_state=None, prefill_lens=None, packed_output=None)
gather_engram_lookback(output, idx_mapping, num_computed_tokens, all_token_ids)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| input_ids, lookback, all_token_ids, token_map | Input | Flattened token IDs, per-request history [B,depth], token history slab and checkpoint token remapping | Integer | ND |
| starts, query_start_loc, idx_mapping, num_computed_tokens, num_valid, num_reqs | Input/Attribute | Request boundaries/mapping and corrected device token counts | Integer tensors / optional host int | ND / scalar |
| multipliers, primes, offsets | Input | Layer/ngram/head hash coefficients | INT64 in hash math | ND |
| output, packed_output | Output | Hash destination [layers,tokens,hash_heads] and optional packed alias destination | INT32 / optional packed storage | Stable graph buffers |
| pad_id, pad_token_id, visual_ids, max_query_len | Attribute | Remapping sentinel, invalid current IDs and fused-query capacity | int / tuple / int | N/A |
| rope_state, prefill_lens | Input | Optional fused RoPE state and prefill position metadata | Object / tensor / None | Caller-owned buffers |
| query_starts | Input | Optional device request-prefix offsets for the Prefill hash entry | Integer tensor / None | [B+1] |

## Constraints

Checkpoint token_map and request-local lookback are required. The fused path is bounded by max_query_len (default 6); do not silently truncate longer request segments. Hash multiplication wraps as INT64 and negative remainders are corrected before offsets are added. Graph outputs and input address tables must outlive replay. The lookback adapter reuses the public shared lookback kernel; it does not change other models.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_flash_hash_and_store` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit` |
| `_flash_prefill_hash_kernel` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit(do_not_specialize=['num_tokens', 'num_reqs', 'num_valid'])` |
| `_flash_prefill_hash_by_request` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit(do_not_specialize=['num_tokens', 'num_reqs'])` |
| `_fused_engram_hash_kernel` | `ALL_STRIDE`, `OUT_LAYER_STRIDE`, `OUT_TOKEN_STRIDE`, `OUT_HEAD_STRIDE`, `VOCAB`, `DEPTH`, `NHEAD`, `TOTAL_HEADS`, `MAX_QUERY`, `PAD_ID`, `PAD_TOKEN`, `VISUAL_IDS`, `BLOCK`, `PAD_BLOCK`, `WITH_ROPE`, `ROPE_BLOCK`, `ROPE_DIMS`, `ROPE_STRIDE`, `PREFILL_STRIDE`, `WITH_PACKED_OUTPUT` | `triton.jit` |

The last program on the second grid axis handles padding. The fused kernel
gets the request count from `tl.num_programs(1) - 1` and accepts the padded
token count at runtime. The padding tile `PAD_BLOCK` remains the next power
of two covering `num_tokens * TOTAL_HEADS`. Pointer dtypes, optional inputs,
compiler options and runtime scalar specialization classes can still affect JIT reuse.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The fused kernel launches one program per request and one for padding in each layer. Shared Engram implementations remain separate from the HY4-local extensions.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The linked numerical test exercises fused_engram_hashes with history, padding, optional RoPE and capture/replay. It does not independently qualify every flash_prefill_hash variant.

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_hash.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons. Floating arithmetic uses that test's independent reference and explicit tolerance.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_hash.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_hash.py::test_fused_hash_padding
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

See [the integration overview](hy4_flash_cache.md) for coverage limits. Operator checks alone cannot establish full-model accuracy or performance.
