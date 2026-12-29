# HY4 Flash gate_dynamic_mx_quant

## Description

- **Function**: Fuse rounded BF16 sigmoid/multiply with OCP MXFP8 activation quantization.
- **Location and callers**: [implementation](../hy_v4_flash/gate_dynamic_mx_quant.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `g = BF16(sigmoid(logits)); product = BF16(value * g). Each group of 32 uses the maximum BF16 exponent to choose an E8M0 scale; emit clipped E4M3 codes and that scale.`
- **Algorithm flow**: Process 16 groups per program for at most 512 groups, otherwise 32; preserve BF16 gate/product rounding, derive per-group scale bytes and store quantized codes and paired scales.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
gate_dynamic_mx_quant(value: torch.Tensor, gate_logits: torch.Tensor)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| value, gate_logits | Input | Matching contiguous activation/logit matrices [T,W] | BF16 | ND |
| return[0] | Output | E4M3 payload, shape [T,W] | FLOAT8_E4M3FN | Contiguous ND |
| return[1] | Output | E8M0 scale bytes, shape [T,W/64,2] | UINT8 | Contiguous ND |

## Constraints

Width must be divisible by 64 because scale pairs are reshaped as [T,W/64,2]. Inputs must be contiguous on the same NPU. Nonfinite groups emit zero payload with scale byte 255; tiny groups preserve the signed-zero payload. The caller selects MAX_EXPONENT scale semantics; this entry is not interchangeable with other MX scale algorithms. Inputs are read-only; both outputs are fresh. Graph use requires the same logical matrix layout.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_gate_dynamic_mx_quant` | `GROUP_SIZE`, `GROUPS_PER_PROGRAM`, `E4M3_MAX`, `E4M3_MAX_EXPONENT` | `triton.jit(do_not_specialize=['num_groups'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. Cold-compile and cache-restoration counts must be qualified separately from the numerical tests; static constexpr declarations are not observed variant counts.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. Valid-input arithmetic, output layout and kernel selection are retained. Unsupported public inputs are rejected before launch.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The public wrapper rejects mismatched shapes/devices, noncontiguous inputs, non-BF16 inputs and widths not divisible by 64 before allocation or launch. The A5 test compares payload and scale bytes against CANN MAX_EXPONENT dynamic MX quantization for [1,64] and [6,4096], and rejects width 96.

[NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_gate_dynamic_mx_quant.py):

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_gate_dynamic_mx_quant.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Operator/CPU checks do not establish an end-to-end accuracy score or a model-performance improvement. Full-model qualification is tracked in [#26083](https://github.com/vllm-project/vllm-ascend/issues/26083), with exact execution revisions and pending gates. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
