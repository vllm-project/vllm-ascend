# HY4 Flash c8_layout

## Description

- **Function**: Define packed C8 values/masks and the E4M3FN device decoder used by the readers.
- **Location and callers**: [implementation](../hy_v4_flash/c8_layout.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `E4M3FN subnormals decode as fraction * 2^-9; normal sign/exponent/fraction fields reconstruct FP32 values. A C8 row is 512 latent bytes + 128 rotary bytes + 16 scale bytes = 656 bytes.`
- **Algorithm flow**: The device helper decodes E4M3FN payload bits; callers apply the four FP32 latent scales. PackedC8KV carries the materialized BF16 values and the invalid-candidate mask.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
PackedC8KV(values, mask)
# _decode_e4m3fn is called only from Triton device code.
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| bits | Input | Device expression containing E4M3FN code bytes | UINT8 / integer expression | Triton lanes |
| values | Input/Output | PackedC8KV materialized latent+rotary values | BF16 | [queries,candidates,576] |
| mask | Input/Output | Invalid-candidate mask used by attention | BOOL | [queries,1,1,candidates] |
| return from decoder | Output | Signed decoded values, including E4M3FN NaN codes | FP32 | Same lane layout |

## Constraints

_decode_e4m3fn is a device helper, not a host entry or independently launched kernel. PackedC8KV is a NamedTuple and does not allocate or mutate storage. cache_slots and dequantize_c8_rows are re-exported from mla_utils; their interface is documented there. No new CPU/NPU dispatch is defined in this file.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_decode_e4m3fn` | N/A; device helper | `triton.jit` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_c8_sparse_attention.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. This documentation patch does not add or claim a new hardware run.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_c8_sparse_attention.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
