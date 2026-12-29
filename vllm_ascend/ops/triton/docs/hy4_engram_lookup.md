# HY4 Flash engram_lookup

## Description

- **Function**: Read mapped Engram rows, dequantize INT8 G16/G32 storage, scatter layers and apply HY4-local grouped RMSNorm.
- **Location and callers**: [implementation](../hy_v4_flash/engram_lookup.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/engram.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `INT8: row[j] = float(code[j]) * scale[floor(j/group_size)]. RMSNorm: y = x * inverse_rms * weight, with optional bias, gate, row mask and precomputed inverse. BF16 mapped rows bypass integer dequantization.`
- **Algorithm flow**: Validate the chosen mapping/output layout, optionally plan repeated-row reuse, read BF16 or quantized host-mapped storage on NPU, and write rows or normalized rows to caller-owned buffers. Unsupported optimization eligibility returns its documented None/False result to the existing caller.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
try_gather_decode_engram_rows(hashes, weight_ptrs, vocab_ends, outputs, *, scale_ptrs=None)
try_gather_decode_engram_rows_packed128(hashes, weight_ptrs, vocab_ends, outputs, *, chunk_rows)
gather_engram_rows_packed128(hashes, ptrs, vocab_end, *, chunk_rows, out=None)
gather_flash_engram_rows(hashes, weight_ptrs, scale_ptrs, head_start, head_end, vocab_start, vocab_end, *, width, chunk_rows, contiguous_bf16, out=None, int8_group=0)
fused_lookup_norm(source, hashes, gamma, epsilon, output_dtype)
apply_lookup_norm(rows, gamma, dtype, eps, *, inverse=None)
scatter_engram_rows(source, outputs)
host_uva_engram_gather(codes_ptrs, scales_ptrs, ids, output, *, chunk_rows, vocab_start, vocab_end, head_start, local_heads, group_size=32, row_fp8=False, clamp_ids=False, mask_shard=True)
layer_norm_fwd_npu(x, weight, bias, eps, z=None, out=None, group_size=None, norm_before_gate=True, is_rms_norm=False, activation: str='swish', *, row_mask=None, inverse=None, rstd_mode: str='reciprocal', return_rstd: bool=True)
```

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| hashes, ids | Input | Global checkpoint row IDs [T,H] or [L,T,H]; invalid/shard-excluded IDs are masked according to entry | Integer | Explicit row/head strides |
| weight_ptrs, scale_ptrs, codes_ptrs, ptrs | Input | NPU address tables pointing to live registered read-only host chunks | INT64 pointer tables | Contiguous ND |
| head_start, head_end, local_heads, vocab_start, vocab_end, vocab_ends | Attribute/Input | Head and vocabulary shard boundaries | int / per-layer ends | N/A |
| width, chunk_rows, group_size, int8_group, contiguous_bf16, row_fp8, clamp_ids, mask_shard | Attribute | Embedding dimension, chunk/quantization geometry and explicit mapped-row modes | int / bool | N/A |
| source, outputs, out, output, rows, x | Input/Output | Stacked rows, scatter destinations, optional gather destination or RMSNorm activations | BF16/FP32 as selected | [L,T,H,D], [T,H,D] or flattened norm rows |
| gamma, weight, bias, eps, epsilon, z, inverse, row_mask | Input/Attribute | Norm gain/bias, epsilon, gate, optional inverse and active-row mask | Floating / BOOL / float / None | Per row/group |
| output_dtype, dtype, group_size, norm_before_gate, is_rms_norm, activation, rstd_mode, return_rstd | Attribute | Normalization type, grouping, gate ordering and output controls | dtype / int / bool / str | N/A |
| return | Output | Mapped rows, norm tuple, or eligibility bool/None as specified by each wrapper | Floating / tuple / bool / None | ND |
| scales_ptrs | Input | Scale pointer table argument of host_uva_engram_gather (plural spelling in that signature) | INT64 pointer table | Contiguous ND |

## Constraints

Read-only host mappings and their scale buffers must remain registered through all outstanding NPU reads and graph replays. A raw INT8 pointer is not a BF16 table: weight and scales are both required with the correct group size. The four-layer optimized gather/scatter paths require exactly four compatible layers. The HY4-local lookup and RMSNorm kernels are isolated from the unchanged public engram_lookup.py and layernorm_gated.py. Normalization controls and row masks must agree with the allocated output shape; inspect each public signature for optional defaults.

### Packed INT8 G16 rows

With `enable_packed_int8_engram`, each TP=1 mapped row holds 96 signed
INT8 codes, six FP32 scales in their original bit representation and eight
padding bytes. The loader exposes two strided parameter views backed by one
registered allocation. Pass its single pointer table per layer to the packed
wrappers only. They read 32 consecutive INT32 words per row, unpack signed
bytes and multiply by the scale for each group of 16 channels.

The four-layer wrapper accepts INT32 hashes of shape `[4,T,16]` with unit
head stride and token stride 16. It respects the layer stride of a sliced
graph buffer. It returns `False` without writes on incompatible inputs.
The single-layer wrapper takes INT32 or INT64 hashes of shape `[T,16]` and
returns `out` or a newly allocated tensor. Both write contiguous FP32
`[T,16,96]` outputs per layer and zero rows for IDs outside `[0,vocab_end)`.
An empty token dimension skips the launch. In colocated serving, eager
prefill uses the single-layer wrapper.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_read_batched_bf16_rows` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `WIDTH`, `COLS`, `CORES`, `ROWS` | `triton.jit` |
| `_read_batched_int8_rows` | `HASH_ROW_STRIDE`, `HASH_HEAD_STRIDE`, `HEAD_START`, `HEADS`, `WIDTH`, `GROUP_SIZE`, `COLS`, `CORES`, `ROWS` | `triton.jit` |
| `_read_packed128_rows` | `CHUNK`, `CORES`, `ROWS` | `triton.jit` |
| `_decode_four_packed128_rows` | `END0` through `END3`, `CHUNK`, `CORES`, `ROWS` | `triton.jit(do_not_specialize=['count', 'stride'])` |
| `_single_packed128_rows` | `END`, `CHUNK`, `CORES` | `triton.jit(do_not_specialize=['count'])` |
| `_decode_four_int8_rows` | `heads`, `width`, `cols`, `end0` through `end3`, `cores` | `triton.jit(do_not_specialize=['count', 'stride'])` |
| `_decode_engram_rows_kernel` | `LAYER_STRIDE`, `HEADS`, `WIDTH`, `COLS`, `END0`, `END1`, `END2`, `END3`, `CORES`, `ROWS` | `triton.jit(do_not_specialize=['count'])` |
| `_flash_engram_batched_bf16_kernel` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `WIDTH`, `COLS`, `CORES`, `ROWS` | `triton.jit` |
| `_plan_mapped_row_reuse` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `HEAD_TILE`, `PLAN_ROWS`, `SEARCH_STEPS` | `triton.jit` |
| `_should_reuse_mapped_rows` | `PLAN_BLOCK` | `triton.jit` |
| `_read_adaptive_mapped_rows` | `HASH_STRIDE`, `HEAD_START`, `HEADS`, `WIDTH`, `HEAD_TILE`, `REUSE_COLS`, `DIRECT_COLS`, `CORES`, `ROWS_PER_TILE`, `PLAN_BLOCK` | `triton.jit` |
| `_expand_mapped_reused_rows` | `ROW_WIDTH`, `BLOCK_WIDTH`, `CORES`, `PLAN_BLOCK` | `triton.jit` |
| `_scatter_engram_rows` | `strides`, `N`, `HEADS`, `DIM`, `SOURCE_LAYER`, `BLOCK` | `triton.jit` |
| `_engram_host_uva_gather_dequant_kernel` | `CHUNK`, `WIDTH`, `GROUP`, `HEAD_START`, `LOCAL_HEADS`, `PAD_HEADS`, `QUANTIZED`, `ROW_FP8`, `CLAMP_IDS`, `BLOCK_WIDTH`, `MASK_SHARD` | `triton.jit` |
| `_layer_norm_fwd_1pass_kernel_npu` | `BLOCK_M`, `BLOCK_N`, `HAS_BIAS`, `HAS_Z`, `NORM_BEFORE_GATE`, `IS_RMS_NORM`, `ACTIVATION`, `GROUPS`, `HAS_ROW_MASK`, `HAS_INVERSE`, `RSTD_MODE`, `RMS_WIDTH` | `triton.heuristics({'HAS_BIAS': lambda args: args['B'] is not None})`; `triton.heuristics({'HAS_Z': lambda args: args['Z'] is not None})`; `triton.heuristics({'HAS_ROW_MASK': lambda args: args['RowMask'] is not None})`; `triton.heuristics({'HAS_INVERSE': lambda args: args['Inverse'] is not None})`; `triton.jit(do_not_specialize=['stride_x_row', 'stride_y_row', 'stride_z_row', 'M', 'N', 'eps'])` |

The packed path launches 64 programs per layer with two rows per tile for
four-layer decode and one row per tile for single-layer lookups.

With four separate G16 INT8 tables, pass four FP32 scale pointer buffers via `scale_ptrs`.
The decode grid is fixed at 32 programs per layer, as for BF16. INT8 programs
visit four-row tiles in steps of 32. Both the row count and the hash layer stride
are runtime arguments so contiguous and padded token buckets can share code.

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. Cold-compile and cache-restoration counts must be qualified separately from the numerical tests; static constexpr declarations are not observed variant counts.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The four-layer G16 INT8 path reads codes and scales in one launch and returns the same FP32 layout as the per-layer lookup. Shared Engram implementations remain separate from the HY4-local extensions. The unused local native-MXFP8/E8M0 branch, row-offset argument and unchecked zero-width alternative have been removed. BF16, grouped INT8/FP32-scale and per-row FP8/BF16-scale modes remain; the unchanged shared native-MXFP8 implementation is tested only on A5.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The packed tests compare mapped rows with CPU dequantization and the separate
table path at zero tolerance. They include a gap between mapped chunks,
invalid indices, padded strides and output guards.

The existing [NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_lookup.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. Review qualification includes the public-wrapper tests; full-model results must be reported separately with their execution SHA.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_engram_lookup.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Operator/CPU checks do not establish an end-to-end accuracy score or a model-performance improvement. Full-model qualification is tracked in [#26083](https://github.com/vllm-project/vllm-ascend/issues/26083), with exact execution revisions and pending gates. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
