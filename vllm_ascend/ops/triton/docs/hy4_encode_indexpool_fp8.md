# HY4 Flash encode_indexpool_fp8

## Description

- **Function**: Apply the IndexPool Walsh-Hadamard transform and round to its row-scaled E4M3 grid; also pack native C8 queries.
- **Location and callers**: [implementation](../hy_v4_flash/encode_indexpool_fp8.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `z = x * H / sqrt(128); s = 2^ceil(log2(max(max(abs(z)), min_amax) / 448)); encoded-reference = E4M3(z/s) * s. pack_c8_queries performs row quantization without another Hadamard transform.`
- **Algorithm flow**: Run either the tensor FWHT reference, separate transform/rounding kernels or the fused decode encoder. Prefill rounding consumes the unnormalized FP32 transform and applies normalization once. Query packing returns actual FP8 codes and FP32 scales.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
indexpool_fp8(vectors: torch.Tensor)
encode_indexpool_fp8(vectors: torch.Tensor)
encode_indexpool_fp8_fused(vectors)
round_prefill_fp8_rows(transformed: torch.Tensor, *, output_dtype: torch.dtype=torch.float32)
pack_c8_queries(query)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| vectors | Input | Rows of 128 IndexPool channels, with any leading dimensions flattened by the selected wrapper | Floating | ND; fused wrappers materialize/require dense rows |
| transformed | Input | Unnormalized FP32 Hadamard rows [T,128] | FP32 | Contiguous ND |
| query | Input | Native IndexPool query rows with last dimension 128 | Floating | ND |
| output_dtype | Attribute | Prefill reconstructed-value destination dtype; default FP32 | torch.dtype | N/A |
| return | Output | Reconstructed floating rows, or the FP8 query/FP32 scale pair from pack_c8_queries | FP32 / selected floating dtype / FP8+FP32 | ND |

## Constraints

INDEX_DIM is 128. Reconstructed floating values and serialized FP8 bytes are different interfaces. The Prefill rounding kernel preserves IEEE division, nearest-even rounding, signed zero and nonfinite handling; substituting a generic cast changes that boundary. Prefill and decode implementations retain their distinct reduction/rounding order. Graph execution follows the same wrappers and tensor-address lifetime as eager execution.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_indexpool_hadamard` | `WIDTH`, `LEVELS`, `NORMALIZE` | `triton.jit` |
| `_indexpool_round_e4m3` | `WIDTH`, `QUANT_MAX` | `triton.jit` |
| `_indexpool_encode_fused` | `width`, `levels`, `quant_max`, `min_amax` | `triton.jit` |
| `_round_prefill_fp8_rows` | `TILE_ROWS`, `WIDTH`, `NORMALIZE`, `FP8_MAX`, `MIN_AMAX` | `triton.jit(do_not_specialize=['rows'])` |
| `_store_c8_rows` | `width` | `triton.jit` |
| `_pack_c8_queries` | `WIDTH`, `TILE` | `triton.jit(do_not_specialize=['num_rows'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The linked selection test exercises native query packing through pack_c8_queries. It is not a standalone numerical qualification of every FWHT/Prefill-rounding entry in this module.

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. This documentation patch does not add or claim a new hardware run.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_select_indexpool.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
