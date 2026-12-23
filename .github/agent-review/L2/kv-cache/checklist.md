# KV Cache Domain Checklist

Rules for PRs touching KV cache specs, config builders, placement/allocation
contracts, KV transfer connectors (`vllm_ascend/core/kv_cache_*.py`,
`vllm_ascend/core/single_type_kv_cache_manager.py`,
`vllm_ascend/worker/v2/kv_connector.py`, `vllm_ascend/distributed/kv_transfer/`),
model-level cache planners, KV cache patches, and their unit tests. Trace
contracts end to end from pinned upstream `vllm/` (`KVCacheConfig`,
`KVCacheGroup`, `KVCacheSpec`, `KVCacheLayout`) through allocation and view
construction to attention kernels or transfer engines.

## Layout, allocation and transfer contracts

- `L2-kv-cache#contract-semantics` [Default: MUST-FIX]: The layer that owns
  physical KV cache semantics (`KVCacheSpec`, `KVCacheLayerConfig`,
  `AttentionBackend.get_runtime_shapes_and_dtypes`, or transfer layout
  descriptors) must return true physical shapes, strides and dtypes directly.
  Flag upper layers that guess or permute shapes from tensor rank, and flag
  lower layers that pre-transpose buffers or declare fake layouts solely to
  cancel out an upper-layer assumption. Trace the producer through allocation
  and view slicing to the attention kernel or transfer consumer and cite both
  sides of the compensating hack.
- `L2-kv-cache#geometric-invariants` [Default: SHOULD-FIX]: Gate cache
  allocation, block reuse, view sharing and transfer compatibility on the
  necessary and sufficient geometric or data invariant (for example,
  `block_stride == page_size_bytes`, stride divisibility and dtype alignment,
  `slot_payload_bytes <= slot_stride`, or whether a descriptor actually spans
  multiple groups) rather than growing per-model or per-flag exclusion lists
  (e.g., `and not has_mamba and not ...`). Flag a new exclusion branch when a
  direct structural invariant expresses the constraint or when the exclusion
  list silently rejects a valid layout or misses a sibling group/spec type
  sharing the same geometry.
- `L2-kv-cache#upstream-layout-ssot` [Default: MUST-FIX]: Treat pinned upstream
  `vllm/` as the single source of truth for KV cache layout resolution,
  grouping and upstream invariant checks (such as `resolve_kv_cache_layout` and
  `KVCacheConfig`/`KVCacheGroup` validation). Flag downstream code that
  re-derives a model-wide decision upstream already resolved, diverges from
  upstream's resolved layout during allocation or KV transfer, or duplicates
  error checks upstream already enforces. Allow downstream-only checks strictly
  at the boundary where an Ascend-specific constraint is introduced.
- `L2-kv-cache#single-boundary-validation` [Default: SHOULD-FIX]: Validate
  unsupported KV cache layouts, dtypes, block sizes or transfer combinations
  once with an explicit error at the owning initialization or admission
  boundary (`NPUPlatform`, `AscendKVCacheConfigBuilder`, `kv_cache_interface`,
  or connector setup) so downstream allocation and transfer paths can rely on
  the invariant without repeated defensive clutter. Flag duplicate checks
  enforcing the exact same invariant in both caller and callee, stale
  comment-justified fallback branches whose trigger is unreachable in the
  current call graph, and dead optional parameters (`| None = None`) left
  behind after callers stop passing them.

## Memory semantics in tests

- `L2-kv-cache#view-memory-semantics` [Default: SHOULD-FIX]: Unit tests
  covering KV cache views, slices, strides, packing or shared backing buffers
  must verify real memory semantics rather than stopping at `.shape` and
  `.dtype`. Flag new or updated view/layout tests that omit concrete
  backing-buffer byte-offset checks or write-isolation assertions across
  layers, groups or components (writing through one view and confirming sibling
  views remain unchanged). Allow shape/dtype-only assertions only for purely
  symbolic metadata helpers that do not slice or alias storage.
