# HY4 Flash pack_attention_projections

## Description

- **Function**: Pack Q/KV projection fields and the separate Decode rotary views without changing projection or normalization arithmetic.
- **Location and callers**: [implementation](../hy_v4_flash/pack_attention_projections.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `Prefill: split query[..., :D_nope], query[..., D_nope:], KV[..., :D_latent], KV[..., D_latent:]. Decode: copy only the strided rotary Q/K fields into native contiguous views.`
- **Algorithm flow**: Prefill launches one combined grid for Q and KV field copies. Decode retains already-contiguous/no-copy aliases and only fuses the two rotary copies when its geometry gate accepts the views.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
pack_attention_projections(query, kv, rope_dim)
pack_decode_rotary_inputs(query, key)
pack_prolog_qk(q, kv)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query | Input | Prefill [T,H,D_nope+R], or Decode rotary [T,H,64] | Floating / BF16 for Decode fusion | ND; Decode source strides passed |
| kv, key | Input | Prefill [T,D_latent+R], or Decode rotary [T,64] | Floating / matching BF16 for Decode | ND |
| q, kv (Prolog) | Input | Absorbed query and scratch KV with split rotary halves | BF16 | [T,64,576], [T,576], unit last stride |
| pack_prolog_qk result | Output | Fresh query and key with interleaved rotary pairs | BF16 | [T,64,576], [T,64] |
| rope_dim | Attribute | Trailing rotary field width | Host int | N/A |
| return | Output | Four fresh Prefill fields; two packed Decode rotary fields, or None when Decode fusion is ineligible | Input dtypes / tuple / None | Native contiguous field layouts |

## Constraints

Prefill expects dense projection storage and positive compatible split widths. The separate pack_decode_rotary_inputs path requires matching NPU BF16 Q/K, nonempty rows, 64 rotary channels, head count within the wrapper constant, matching devices and both source views noncontiguous. Ineligible Decode inputs return None, preserving caller-managed aliases/copies. It deliberately does not repack latent/non-rotary views or change RMSNorm strides. Inputs are read-only.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_split_rope_projection` | `MAIN`, `ROPE`, `BLOCK` | `triton.jit` |
| `_pack_attention_projections` | `HEADS`, `NOPE`, `LATENT`, `ROPE`, `Q_TILE`, `KV_TILE` | `triton.jit(do_not_specialize=['rows', 'q_programs'])` |
| `_pack_prolog_qk` | `Q_ROW`, `Q_HEAD`, `K_ROW` | `triton.jit` |
| `_pack_decode_rotary_inputs` | `ROWS`, `HEADS`, `WIDTH`, `Q_ROW`, `Q_HEAD`, `Q_COL`, `K_ROW`, `K_COL`, `HEAD_BLOCK` | `triton.jit` |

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
query, key = pack_prolog_qk(q, kv)
```
