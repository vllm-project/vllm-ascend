# HY4 Flash write_c8_rows

## Description

- **Function**: Write packed FP8 latent, BF16 rotary, scales and optional IndexPool sidecars into allocated KV rows.
- **Location and callers**: [implementation](../hy_v4_flash/write_c8_rows.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `For each nonnegative slot, write the latent/rotary/scale byte segments into that physical row; optionally write token-key and INT64 position sidecars. Negative slots perform no stores.`
- **Algorithm flow**: Normalize/convert the caller position view once, derive the existing byte-segment offsets, then issue the wrapper-selected row or segment writer. Packed payload mode reuses the same target cache layout.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
write_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None, *, prefill=False, index_norm=None)
write_packed_cache_rows(cache, slots, payload, keys, positions)
write_prefill_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None, *, index_norm=None)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| cache | Output/Input | Allocated packed KV rows including sidecar lanes | UINT8 | Dense, aligned [physical_rows,row_bytes] |
| slots | Input | Physical write slots; negative entries are ignored | Integer | [T] |
| latent, rope, scales, payload | Input | Separate FP8 latent/BF16 rotary/FP32 block scales, or already packed payload | FP8/BF16/FP32 / UINT8 | Row-aligned C8 fields |
| keys, positions | Input | Optional BF16 token keys and INT64 single/multiaxis position coordinates | BF16 / INT64 / None | Entry-specific row views |
| prefill, index_norm | Attribute/Input | Prefill segment mode and optional token-key normalization state | bool / tuple / None | N/A |
| return | Output | `write_c8_rows` and `write_prefill_c8_rows` return normalized keys when `index_norm` is supplied, otherwise None; `write_packed_cache_rows` returns None. Cache is mutated in place. | BF16 / None | [T,key_width] / N/A |

## Constraints

Cache rows must hold the complete 656-byte C8 payload plus any declared sidecars. Keys require matching positions; INT64 coordinates are packed by bit reinterpretation, not numeric cast. Slots and every source must describe the same token count, and nonnegative slots must remain within allocation. Negative slots leave reserved/history rows unchanged. Capture/replay preserves destination addresses and reads updated slot/position values. Inputs other than cache are read-only. With `index_norm`, returned normalized keys cover every input token, including tokens whose negative slots suppress cache stores. The independent NPU reference checks normalized keys and the full nonzero-initialized cache across two writes, including skipped slots and multi-axis INT64 positions.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_write_c8_rows` | `POSITION_TOKEN_STRIDE`, `HAS_INDEXER`, `ROW_WIDTH`, `ROWS`, `LATENT_WORDS`, `ROPE_END`, `C8_END`, `INDEX_END`, `POSITIONS_END`, `APPLY_NORM` | `triton.jit(do_not_specialize=['tokens', 'position_axis_stride'])` |
| `_write_c8_segments` | `POSITION_TOKEN_STRIDE`, `HAS_INDEXER`, `ROW_WIDTH`, `ROWS`, `LATENT_WORDS`, `ROPE_END`, `C8_END`, `INDEX_END`, `POSITIONS_END`, `APPLY_NORM` | `triton.jit(do_not_specialize=['tokens', 'position_axis_stride'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. Cold-compile and cache-restoration counts must be qualified separately from the numerical tests; static constexpr declarations are not observed variant counts.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. The retained numerical paths and output layouts are unchanged; review tests now cover their public contracts.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_write_c8_rows.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. Review qualification includes the public-wrapper tests; full-model results must be reported separately with their execution SHA.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_write_c8_rows.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Operator/CPU checks do not establish an end-to-end accuracy score or a model-performance improvement. Full-model qualification is tracked in [#26083](https://github.com/vllm-project/vllm-ascend/issues/26083), with exact execution revisions and pending gates. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
