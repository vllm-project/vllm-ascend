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
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query | Input | Prefill [T,H,D_nope+R], or Decode rotary [T,H,64] | Floating / BF16 for Decode fusion | ND; Decode source strides passed |
| kv, key | Input | Prefill [T,D_latent+R], or Decode rotary [T,64] | Floating / matching BF16 for Decode | ND |
| rope_dim | Attribute | Trailing rotary field width | Host int | N/A |
| return | Output | Four fresh Prefill fields; two packed Decode rotary fields, or None when Decode fusion is ineligible | Input dtypes / tuple / None | Native contiguous field layouts |

## Constraints

Prefill expects dense projection storage and positive compatible split widths. Decode requires matching NPU BF16 Q/K, nonempty rows, 64 rotary channels, head count within the wrapper constant, matching devices and both source views noncontiguous. Ineligible Decode inputs return None, preserving caller-managed aliases/copies. It deliberately does not repack latent/non-rotary views or change RMSNorm strides. Inputs are read-only.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_split_rope_projection` | `MAIN`, `ROPE`, `BLOCK` | `triton.jit` |
| `_pack_attention_projections` | `HEADS`, `NOPE`, `LATENT`, `ROPE`, `Q_TILE`, `KV_TILE` | `triton.jit(do_not_specialize=['rows', 'q_programs'])` |
| `_pack_decode_rotary_inputs` | `HEADS`, `WIDTH`, `Q_ROW`, `Q_HEAD`, `Q_COL`, `K_ROW`, `K_COL`, `HEAD_BLOCK` | `triton.jit` |

Pointer dtypes, optional inputs, compiler options and runtime scalar specialization classes can still affect JIT reuse.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The Decode grid launches one group of programs per row. The kernel takes the row index from `tl.program_id(0)` and needs no row-count argument.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The A5 test checks packed rotary values and kernel reuse across different row counts with fixed source strides.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_pack_attention_projections.py::test_decode_rotary_noncontiguous_rows
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

See [the integration overview](hy4_flash_cache.md) for coverage limits. Operator checks alone cannot establish full-model accuracy or performance.
