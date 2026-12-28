# HY4 Flash pool_norm

## Description

- **Function**: Pool token keys within compression groups and compute RMS normalization or reusable inverse statistics.
- **Location and callers**: [implementation](../hy_v4_flash/pool_norm.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `values=linear(raw,value_weight); p=softmax(linear(raw,gate_weight)+APE) over group tokens; pooled=sum(p*values); normalized=pooled*rsqrt(mean(pooled^2)+epsilon)*gamma.`
- **Algorithm flow**: The model adapter selects FlashInfer KeyPoolNorm for eligible groups. Outside native coverage, `pooled_keys` applies FP32 value/gate projections and the upstream `gated_pool`, then casts to `raw.dtype`. The native Prefill branch computes inverse RMS separately with `token_key_norm_inverse` before normalization and RoPE in the adapter.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
pooled_keys(raw, value_weight, gate_weight, ape, norm_weight, eps)
token_key_norm_inverse(keys, epsilon)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| raw | Input | Grouped token keys [G,R,D] | Floating | ND |
| value_weight, gate_weight | Input | Value and gate projection weights [D,D] | FP32 in model path | ND |
| ape | Input | Intra-group additive position encoding [R,D] | Floating | ND |
| norm_weight | Input | Normalization gain [D] | Floating | ND |
| keys | Input | 128-channel token keys | Floating | Dense row layout |
| eps, epsilon | Attribute | RMS epsilon | Host float | N/A |
| return | Output | Pooled normalized keys or inverse RMS | Input dtype / FP32 | [G,D] / [G] |

## Constraints

`pooled_keys` consumes complete groups [G,R,D] and returns normalized keys [G,D] in `raw.dtype`. `token_key_norm_inverse` requires contiguous keys [G,128] and returns FP32 [G] inverse RMS values; it does not apply the normalization gain or RoPE. The model adapter owns native eligibility and fallback selection.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_index_pool_mean_square` | `TILE` | `triton.jit(do_not_specialize=['rows', 'epsilon'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new cold-compilation measurement is reported here.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The retired projected-pooling and weighted-statistics Triton entries are no longer public interfaces. The model uses FlashInfer KP where supported and the existing upstream gated-pooling fallback otherwise; only the inverse-RMS Triton helper remains in this module.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

Standalone NPU coverage: N/A; this module has no separately named single-operator nightly test in this PR. The model-level CPU tests below exercise host dispatch/composition, not the Triton arithmetic. Hardware qualification for every exported entry therefore remains a gap; do not treat this document or a passing CPU test as a new operator-accuracy result.

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: no new measurements are reported here. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
