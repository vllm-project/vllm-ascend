# HY4 Flash indexpool_rope

## Description

- **Function**: Build IndexPool rotary factors, apply rotation and pack native rotary input/output views.
- **Location and callers**: [implementation](../hy_v4_flash/indexpool_rope.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `rotary_even = even*cos - odd*sin; rotary_odd = odd*cos + even*sin. Non-rotary channels pass through. Normalization is applied only when the caller supplies that mode.`
- **Algorithm flow**: Cache device/stream-specific inverse frequencies, construct phase/factors from positions and optional history maps, apply rotation with the existing rounding, and pack native CANN views where selected.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
rope_constants(device, stream, theta, rotary_dim, sections, interleaved)
make_indexpool_rope_factors(positions, theta, rotary_dim, sections, interleaved, stream)
apply_indexpool_rope_factors(vectors, factors, start=0, step=1, *, group_map=None, history_factors=None, normalization=None)
pack_rope_inputs(even, odd, cos, sin)
pack_indexpool_rope_output(nope, rotary)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| vectors, nope, even, odd, rotary | Input | IndexPool vectors or separated non-rotary/even/odd fields | BF16/FP32 | ND; packing passes source strides |
| positions, group_map, history_factors | Input | Current positions and optional group/history rotary mapping | Integer / factor tuple / None | ND |
| theta, rotary_dim, sections, interleaved | Attribute | RoPE base, even rotary width, multiaxis section layout and channel selection | float / int / tuple / bool | N/A |
| factors, cos, sin, normalization | Input | Prepared rotary factors and optional normalization state | Floating / tuple / None | ND |
| start, step, stream, device | Attribute | Row subset/stride and constant-cache device/stream identity | Host int / device | N/A |
| return | Output | Factor tuples, rotated vectors, or packed native inputs/concatenated output depending on entry | Floating / tuple | ND |

## Constraints

The HY4 IndexPool path uses 128 index channels and 64 rotary channels. Positions/sections must describe the same axes as the factor buffers. Cached constants are keyed by device/stream and RoPE parameters; do not reuse another device or stream key. Default RoPE is selected by the model. Input packing supports supplied strides but output shapes must match the native RoPE operator. Graph use must retain factor/state addresses.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_index_pool_rope_phase` | `ROW_STRIDE`, `AXIS_STRIDE`, `HEIGHT_LIMIT`, `WIDTH_LIMIT`, `ROW_TILE` | `triton.jit(do_not_specialize=['rows'])` |
| `_index_pool_rotate_rows` | `Heads`, `Step`, `Block`, `MAPPED`, `WITH_HISTORY`, `APPLY_NORM` | `triton.jit(do_not_specialize=['Rows', 'Start'])` |
| `_pack_rope_inputs` | `heads`, `half`, `even_row`, `even_head`, `even_col`, `odd_row`, `odd_head`, `odd_col`, `cos_row`, `cos_col`, `sin_row`, `sin_col`, `block` | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

Standalone NPU coverage: N/A; this module has no separately named single-operator nightly test in this PR. The model-level CPU tests below exercise host dispatch/composition, not the Triton arithmetic. Hardware qualification for every exported entry therefore remains a gap; do not treat this document or a passing CPU test as a new operator-accuracy result.

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
