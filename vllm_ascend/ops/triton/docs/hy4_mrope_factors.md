# HY4 Flash mrope_factors

## Description

- **Function**: Gather HY4 multiaxis RoPE cosine/sine factors and expose device helpers for Prefill position selection.
- **Location and callers**: [implementation](../hy_v4_flash/mrope_factors.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `For each rotary pair, choose temporal/height/width position from section-derived bit masks; cosine and sine are read from the two halves of the corresponding cache row. Negative positions wrap by the position-cache length.`
- **Algorithm flow**: Derive channel bit masks, load the selected position axis for each channel and gather the paired cached values. Device helpers choose table-backed or delta-adjusted Prefill coordinates.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
mrope_channel_bits(section)
gather_mrope_factors(cache, positions, channel_bits, *, prolog=False)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| cache | Input | Cosine/sine cache, 32 cosine plus 32 sine values per position | Floating | [P,64] |
| positions | Input | Temporal/height/width coordinates | Integer | [3,T], row/axis strides passed |
| channel_bits | Attribute | Height/width selection masks returned by mrope_channel_bits | Pair of host ints | N/A |
| section | Attribute | Three multiaxis section sizes | Tuple of ints | N/A |
| linear, req, is_prefill, row, absolute, delta, mask, use_table | Input/Attribute | Device-helper request/position sources and validity flags | Device expressions/pointers | Triton helper arguments |
| prolog | Attribute | Select repeated halves for SWA Decode instead of adjacent pairs | bool | N/A |
| return from gather_mrope_factors | Output | Cosine/sine pair with each tensor [T,64] for Prolog or [1,T,1,64] otherwise | Cache floating dtype | Contiguous ND |

## Constraints

Rotary width is fixed at 64; channel bit masks cover 32 rotary pairs. Position IDs must be within the position cache after the single negative-index wrap. has_prefill_rope_row and prefill_rope_position are device helpers, not host entry points. Graph execution must keep cache and position buffers alive; position values may change between replays.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `has_prefill_rope_row` | N/A; device helper | `triton.jit` |
| `prefill_rope_position` | N/A; device helper | `triton.jit` |
| `_gather_mrope_factors` | `POS_SIZE`, `POS_AXIS`, `POS_ROW`, `HEIGHT_BITS`, `WIDTH_BITS`, `BLOCK`, `PROLOG` | `triton.jit(do_not_specialize=['rows'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The SWA Decode caller in [QuantMLAProlog](../../../models/hy_v4_flash/quant_mla_prolog.py) uses split rotary halves internally and adjacent pairs at the attention boundary. Compare both layouts against CPU indexing on A5:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_native_model.py -k swa_prolog_mrope_layout
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

## Example

```python
cos, sin = gather_mrope_factors(cache, positions, mrope_channel_bits((12, 10, 10)), prolog=True)
```
