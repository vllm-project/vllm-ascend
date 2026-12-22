# HY4 Flash pool_norm

## Description

- **Function**: Pool token keys within compression groups and compute RMS normalization or reusable inverse statistics.
- **Location and callers**: [implementation](../hy_v4_flash/pool_norm.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `values=linear(raw,value_weight); p=softmax(linear(raw,gate_weight)+APE) over group tokens; pooled=sum(p*values); normalized=pooled*rsqrt(mean(pooled^2)+epsilon)*gamma.`
- **Algorithm flow**: The general entry reuses upstream gated_pool. The projected fused entry performs the group softmax and normalized reduction in Triton. Separate fixed-width entries compute per-token inverse RMS or four-token weighted pooled values plus inverse RMS.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps)
pool_norm(raw, projection, ape, gamma, epsilon)
token_key_norm_inverse(keys, epsilon)
pool_with_inverse_norm(values, probabilities, epsilon)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| raw | Input | Grouped token keys [G,R,D] | Floating | ND |
| value_weight, gate_weight, projection | Input | Separate linear weights or concatenated value/gate projection [2D,D] | FP32 in model path | ND |
| ape | Input | Intra-group additive position encoding [R,D] | Floating | ND |
| norm_weight, gamma | Input | Normalization gain [D] | Floating | ND |
| keys, values, probabilities | Input | 128-channel token keys, or four-token values/probabilities per group | Floating | Dense row layout |
| eps, epsilon | Attribute | RMS epsilon | Host float | N/A |
| return | Output | Pooled normalized keys, inverse RMS, or (FP32 pooled keys, inverse RMS) | Input dtype / FP32 | [G,D] / [G] |

## Constraints

The statistics kernels fix D=128; the weighted-statistics entry fixes four 128-channel token lanes per row. It preserves the CANN pairing (p0+p2)+(p1+p3), which must not be replaced by a different reduction. The fused projected entry specializes ratio, width and epsilon; it requires complete compression groups. Inputs are read-only, outputs fresh. The tensor reference and Triton fast path retain their distinct reduction/rounding implementations.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_pool_norm_kernel` | `ratio`, `width`, `epsilon` | `triton.jit` |
| `_index_pool_mean_square` | `TILE` | `triton.jit(do_not_specialize=['rows', 'epsilon'])` |
| `_index_pool_weighted_stats` | `TILE` | `triton.jit(do_not_specialize=['rows', 'epsilon'])` |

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
