# HY4 Flash attention_ops

## Description

- **Function**: Compose HY4 MLA attention, sink correction, native CANN dispatch and window candidates.
- **Location and callers**: [implementation](../hy_v4_flash/attention_ops.py), used by the model-specific [HY4 adapter](../../../models/hy_v4_flash/attention_backend.py). Utility re-exports and other module users are visible in the [inventory](../README.md#hy4-flash-operators). This is not a framework-wide override.
- **Formula**: `P = softmax([scale * QK^T, sink]); context = P_without_sink * V. The sink adds probability mass and no value.`
- **Algorithm flow**: Construct causal candidates, gather/dequantize latent and rotary rows, run the selected CANN or tensor attention path, and apply the sink correction. PrefillAttentionOps supplies the existing production namespace.
- **Supported modes**: The deployed HY4 native path targets Ascend 950PR/950DT (A5). A2/A3 numerical qualification is N/A in the retained evidence; this document does not extend hardware support. Use only the model/caller dispatch and operator layout supported by the selected backend.

## Parameters

Public host interfaces, including optional defaults and keyword-only controls:

```text
is_prefill_batch(batch: FlashAttentionMetadata | None)
is_decode_batch(batch: FlashAttentionMetadata | None)
native_rms_norm(value, norm)
mla_context(query, selected, kv, sink, scale, *, scores=None, query_fp32=None)
native_indexpool_rope(nope, even, odd, cos, sin, dtype, *, fuse_layout=True)
prepare_indexpool_selection(visible, query_rows, pool_rows, *, paged=False)
native_indexpool_select(query, weights, pool, visible, selection_state=None, *, fuse_postprocess=False, block_table=None, max_groups=None)
reuse_prefill_metadata(device, key, create)
logical_positions(first, end, device)
window_candidates(positions, window)
mla_attention_probs(query, latent, candidates, sink, scale)
window_indices(first, queries, width, device)
sparse_lengths(num_pages, queries, length, device)
attend_window_chunks(query, keys, first, history_start, width, sink, scale, latent_dim, chunk, dtype)
attend_early(query, packed, selected, seq_len, sink, scale)
attend_c8_v2(query, cache, block_table, block_size, selected, seq_len, sink, scale, *, compact_prefix, packed_pages=None, allow_wide_queries=False)
supports_banded_window(query, sink, window)
attend_c8_window(query, cache, block_table, block_size, seq_len, sink, scale, *, window, allow_wide_queries=False)
build_mla_logits(scores, candidates, sink, scale)
attend_expanded_window(q_nope, q_rope, cache, meta, weight, sink, scale, *, block_size, projection_weights=None)
```

Expanded-window prefill uses the runtime KV page size to compute the starting page and KV span. It requires a positive page size and whole physical pages. The attention window stays at 512 tokens, including the current token.

The table groups parameters shared by the interfaces above; a parameter belongs only to the signatures that declare it. Private JIT arguments are implementation details, not additional host API parameters.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| query, kv, keys, latent | Input | Query [T,H,576]; gathered KV [T,K,576], or the packed layout required by the selected CANN entry | BF16/FP32 or packed UINT8 | ND; selected path determines strides |
| selected, candidates, positions, visible | Input | Logical token IDs, query positions and causal bounds; negative candidate IDs are padding | INT32/INT64 | ND |
| sink, scale | Input/Attribute | One sink logit per head and QK scale | Floating tensor / float | [H] / scalar |
| scores, query_fp32, projection_weights, selection_state | Input | Optional precomputed logits, queries, expanded-window projections and native selection buffers | Floating tensors / tuple / None | Per entry |
| window, width, first, end, history_start, chunk, compact_prefix, allow_wide_queries, dtype, device, key, create | Attribute | Window/candidate geometry, native mode and metadata reuse controls; defaults are in the signatures | Host scalars / callback / dtype / device | N/A |
| context / logits / indices | Output | Attention values, sink-augmented logits or candidate IDs depending on entry | Query dtype / FP32 / integer | ND |
| value, norm, batch, meta | Input | Activation and RMSNorm object, or HY4 metadata used to choose request/graph modes | Floating tensor / module / metadata object | Activation ND / host metadata |
| cache, block_table, packed_pages | Input | Paged KV backing, physical table and optional prepared page view | UINT8 or native KV dtype / integer / tensor or None | Entry-specific paged layout |
| pool, weights, weight | Input | Pooled IndexPool keys, head-score weights or per-head output projection | Floating | Pool [G,128], or contiguous BF16 [physical_pages,groups_per_page,1,128] with block_table; weights [T,H]; projection per entry |
| nope, q_nope, q_rope, even, odd, cos, sin | Input | Non-rotary query fields and rotary input/factor views | BF16/FP32 | Shapes/strides required by native rotary or expanded-window entry |
| block_size, latent_dim, length, num_pages, pool_rows, query_rows, seq_len, max_groups | Attribute/Input | Positive page/latent sizes and entry-specific token/page/query counts; max_groups is required for paged IndexPool | Host integer or device length tensor for native entry | Scalar / ND |
| fuse_layout, fuse_postprocess, paged | Attribute | Native layout packing, selection postprocess mode or B1 paged-key metadata layout | bool | N/A |

## Constraints

Native CANN entries require their documented packed C8 or BF16 layouts; these are distinct from tensor reference inputs. Mask negative candidates before softmax. Graph inputs and any supplied selection/output buffers must retain their capture addresses. Metadata reuse is scoped to the active forward and device stream. The pure tensor helpers are reference/composition utilities, not extra Triton kernels.

The optional `block_table` selects BF16 paged keys for one request with
query shape `[6,16,128]`. Tables are INT32/INT64 and one-dimensional or
`[1,logical_pages]`; `max_groups` is the positive logical group capacity.
The caller supplies current pages using the existing refresh/tail-write
lifecycle. This path uses B1 metadata with the original last-query length
and residual, including trailing padding, and retains the original sorting
and candidate expansion. It adds no quantization, batched scorer, mirror,
allocation budget or new Triton kernel. The default contiguous path is retained.

### JIT specialization and graph lifetime

| Kernel/helper | Explicit compile-time arguments | Decorator controls |
| --- | --- | --- |
| `_sink_correct_into` | `first_head`, `context_token_stride`, `context_value_stride`, `max_token_stride`, `sum_token_stride`, `sink_stride`, `output_heads`, `value_dim`, `tile_rows` | `triton.jit(do_not_specialize=['tokens', 'max_head_stride', 'sum_head_stride', 'context_head_stride'])` |
| `_build_mla_logits` | `CANDIDATE_COL_STRIDE`, `SINK_STRIDE`, `HEADS`, `SCALE`, `TILE`, `SHORT_ROW` | `triton.jit(do_not_specialize=['rows', 'width', 'candidate_row_stride'])` |

Tensor pointer dtypes, optional-Tensor presence and effective compiler options also contribute to compilation. Runtime scalar alignment/value classes retain Triton's normal behavior unless explicitly suppressed by the decorators above. A grid change alone is not a new specialization; dimensions/strides passed as constexpr are. Source/compiler changes invalidate old cached artifacts. N/A for observed cold-compile counts: no new measurement was made for this documentation patch.

There is no new standalone warmup registration in this file. Use the same public wrapper during dummy/capture and runtime execution, preserving the selected branch, layout and persistent buffers. An eager allocation is not by itself evidence that arbitrary changed shapes or addresses are safe during replay.

## Origin and Differences

- **Origin**: The existing HY4 adaptation split from #24524 and the retained target operator implementation described in [the integration overview](hy4_flash_cache.md). Upstream HY4 reference mathematics are reused where imported by the source; internal helpers and CANN composition remain Ascend-specific.
- **Differences**: The optional B1 BF16 paged-key path removes the full-history snapshot when the model already owns matching BF16 pages. CANN arithmetic, metadata length/residual policy, sorting and expansion remain shared with the contiguous B1 path. Other native attention composition is unchanged.
- **Temporary override/removal**: N/A; these model-owned wrappers are not entries replacing an upstream Triton symbol. Follow the model integration retirement plan if a matching upstream implementation becomes reusable.

## Test Cases

The linked C8 attention test covers the sparse/sink composition. It does not qualify every expanded-window or banded native CANN dispatch variant in this module.

The existing `test_hy4_select_indexpool.py` also compares the B1 contiguous
and paged wrappers on random, near-tie, duplicate-key and zero-weight inputs,
short/inactive/trailing-padded rows, changed-input graph replay and ordered
tail writes to a shared physical page. All 22 cases passed together on
Ascend 950DT/CANN 9.3.0.P253, torch/torch-npu 2.13 and Triton-Ascend 3.6.
Selected token IDs were compared exactly. Matched model checks are pending;
these operator results do not establish an end-to-end accuracy score.

The existing [C8 attention NPU test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_c8_sparse_attention.py) exercises the corresponding public wrapper/composition. Integer IDs, masks and raw copies require exact comparisons; floating arithmetic uses that test's independent reference and explicit tolerance. The IndexPool results above do not qualify the other attention entries.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_c8_sparse_attention.py
```

Host/model regression entry:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/models/test_hy_v4_flash.py
```

Model accuracy, throughput and ITL: N/A for this documentation change. Operator/CPU checks do not establish an end-to-end score or a performance improvement. Retained integration evidence and its scope are described in [the overview](hy4_flash_cache.md).
