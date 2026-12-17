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

Checkpoint token_map and request-local lookback are required. The fused kernel has capacity for eight query positions per request, including the anchor. Model dispatch accepts segments of zero through eight tokens. A batch containing a longer segment takes the fallback. Hash multiplication wraps as INT64 and negative remainders are corrected before offsets are added. Graph outputs and input address tables must outlive replay. The lookback adapter reuses the public shared lookback kernel; it does not change other models.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_flash_hash_and_store` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit` |
| `_flash_prefill_hash_kernel` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit(do_not_specialize=['num_tokens', 'num_reqs', 'num_valid'])` |
| `_flash_prefill_hash_by_request` | `MAX_NGRAM`, `HEADS`, `VISUAL_IDS`, `BLOCK_T` | `triton.jit(do_not_specialize=['num_tokens', 'num_reqs'])` |
| `_fused_engram_hash_kernel` | `ALL_STRIDE`, `OUT_LAYER_STRIDE`, `OUT_TOKEN_STRIDE`, `OUT_HEAD_STRIDE`, `NREQ`, `NTOK`, `VOCAB`, `DEPTH`, `NHEAD`, `TOTAL_HEADS`, `MAX_QUERY`, `PAD_ID`, `PAD_TOKEN`, `VISUAL_IDS`, `BLOCK`, `PAD_BLOCK`, `WITH_ROPE`, `ROPE_BLOCK`, `ROPE_DIMS`, `ROPE_STRIDE`, `PREFILL_STRIDE`, `WITH_PACKED_OUTPUT` | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed. Shared Engram implementations remain separate from the HY4-local extensions.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The linked numerical test exercises fused_engram_hashes with history, padding, optional RoPE and capture/replay. It does not independently qualify every flash_prefill_hash variant.

The existing [NPU test](../../../../tests/e2e/pull_request/ops/singlecard_ops/triton/test_hy4_engram_hash.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. This documentation patch does not add or claim a new hardware run.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_hy4_engram_hash.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
