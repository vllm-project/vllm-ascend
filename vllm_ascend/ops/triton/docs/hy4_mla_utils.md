# HY4 Flash mla_utils

## Description

- **Function**: Provide shared target/draft C8 addressing/dequantization and head-batched matrix/CANN dispatch.
- **Location and callers**: [implementation](../hy_v4_flash/mla_utils.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `slot(p)=table[p//block_size]*block_size+p%block_size; latent=FP8_codes*four_block_scales; output[t,h,:]=tokens[t,h,:] @ weight[h,:,:]. Sparse attention uses the supplied sink and scale.`
- **Algorithm flow**: Translate table slots with PyTorch, reconstruct floating latent+rotary rows, select the existing native head BMM or tensor BMM, and pass the packed C8 layout to CANN sparse MLA.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
cache_slots(block_table: torch.Tensor, block_size: int, positions: torch.Tensor)
dequantize_c8_rows(packed: torch.Tensor)
head_bmm(tokens: torch.Tensor, weight: torch.Tensor)
c8_sparse_attention(query: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sink: torch.Tensor, scale: float, **layout)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| block_table, positions, block_size | Input/Attribute | Shared/per-request table, in-range logical positions and positive page size | Integer tensors / int | ND |
| packed | Input | Complete [*,656] packed C8 payload with four FP32 scales | UINT8 | Fields must support dtype views |
| tokens, weight | Input | [T,H,I] activations and [H,I,O] per-head weights | Floating; native fast path BF16 | ND |
| query, kv, indices, sink, scale, layout | Input/Attribute | CANN query, packed KV, sparse IDs, per-head sink, attention scale and keyword layout | BF16 / UINT8 / integer / float / kwargs | CANN-declared layout |
| return | Output | Slots, FP32 dequantized rows, head BMM result or CANN attention context | Integer / floating | ND |

## Constraints

This module defines no Triton kernels. Native transpose-BMM requires BF16 inputs and 0<T<65536; other cases use the existing torch.bmm path. cache_slots does not mask invalid logical IDs, so callers must do so before gathering. Sparse CANN execution requires cann_ops_transformer and its exact query/KV/index layout. C8 dequantization uses dtype views and does not modify packed bytes. These wrappers do not add an independent graph/warmup interface.

### JIT specialization and graph lifetime

N/A: this module launches PyTorch/CANN operators and defines no Triton JIT kernel.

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
