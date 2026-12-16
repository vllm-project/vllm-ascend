# HY4 Flash engram_gate

## Description

- **Function**: Compute HY4 Engram gates and rounded channel-wise residual updates.
- **Location and callers**: [implementation](../hy_v4_flash/engram_gate.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/engram.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `gate(d) = sigmoid(sign(d*s) * sqrt(max(abs(d*s), 1e-6))), with the intermediate casts in _flash_prefill_gate. output = hidden + cast_hidden_dtype((gate + channel_scale) * signal); invalid hash rows suppress the residual.`
- **Algorithm flow**: Compute one or four gates, optionally normalize the signal using supplied gamma/inverse statistics, and write a new hidden tensor. The fused gate/residual entry retains the same intermediate rounding.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
engram_gate_epilogue(dot, gates, channel, scale)
engram_gates(dots, scale)
engram_residual(hidden, hashes, gates, scales, signal, *, gamma=None, inverse=None)
engram_gate_residual(hidden, hashes, dots, scales, value, gamma, inverse, scale)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| dot, dots | Input | One dot-product row vector, or the four channel dot vectors | Floating | ND |
| gates | Input/Output | Destination of engram_gate_epilogue, or residual gate values [T,C] | Floating | ND |
| hidden, signal, value | Input | Hidden [T,C,W] and signal/value rows used by the selected residual entry | BF16 in model path | ND |
| hashes | Input | Hash IDs; a row with no nonnegative head is inactive | Integer | Strides passed to kernel |
| scales, gamma, inverse | Input | Channel gains [C,W], optional norm weight [W] and row inverse RMS [T] | Floating / None for optional inputs | ND |
| channel, scale | Attribute | Output channel index and gate scale | int / float | N/A |
| return | Output | Fresh gates or residual tensor; epilogue instead writes the supplied gate column | Input floating dtype | ND |

## Constraints

The four-dot wrapper is specific to four HY4 channels. Hash head/row strides must match the supplied hash view. Gamma and inverse statistics must be supplied consistently when normalization is enabled. All inputs are read-only except the explicit gate destination in engram_gate_epilogue. Compiler FP fusion stays disabled to retain the staged BF16 boundaries.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_flash_prefill_gate` | `SCALE`, `dtype` | `triton.jit` |
| `_engram_gate_epilogue` | `SCALE`, `CHANNEL`, `CHANNELS`, `BLOCK` | `triton.jit(do_not_specialize=['rows'])` |
| `_engram_gates` | `SCALE`, `BLOCK` | `triton.jit(do_not_specialize=['rows'])` |
| `_engram_residual` | `WIDTH`, `CHANNELS`, `HEADS`, `HASH_ROW`, `HASH_COL`, `BLOCK`, `NORMALIZE` | `triton.jit(do_not_specialize=['tokens'])` |
| `_engram_gate_residual` | `WIDTH`, `HEADS`, `HASH_ROW`, `HASH_COL`, `GATE_SCALE`, `ROWS`, `COLS` | `triton.jit(do_not_specialize=['tokens'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The interfaces and constraints above describe the existing implementation, not a replacement kernel. This patch changes documentation only. No arithmetic, dispatch guard, allocation, JIT key, launch option, dtype, mutation or output layout is changed. Shared Engram implementations remain separate from the HY4-local extensions.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The linked numerical test covers residual updates and their composition with the upstream gated_update reference. Separate gate-epilogue and fused gate/residual coverage must not be inferred for every exported entry.

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_gate.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. This documentation patch does not add or claim a new hardware run.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_gate.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash_engram.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
