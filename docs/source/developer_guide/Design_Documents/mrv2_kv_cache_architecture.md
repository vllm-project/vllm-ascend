# MRv2 KV Cache Architecture and Adaptation Guide

This document describes how `vllm-ascend` integrates with upstream vLLM Core for
MRv2 KV cache grouping, allocation, layout resolution, view binding, and block
copying, and outlines the minimal hooks required when adding KV cache management
for a new model or attention backend.

## Design Principles

1. **Reuse upstream Core ownership**: vLLM Core owns attention group discovery,
   KV cache allocation, raw 4D page geometry, and basic block copies.
   `vllm-ascend` only intervenes where Ascend hardware, quantization, or
   transfer paths require different placement or views.
2. **Typed optional callbacks instead of global policy lists**: Model, spec, and
   backend extensions are declared as optional callbacks typed in
   `vllm_ascend/core/kv_cache_protocols.py`. Implementations provide only the
   callbacks they need—no common base class or central registry is required.
3. **Unidirectional layering**: Keep static specs, layout resolution, tensor
   slicing, runtime binding, and runner hooks separate. `vllm_ascend/core/`
   must not depend on model packages or `distributed/layerwise/`.
4. **Single source of truth for views**: Kernel, transfer, and block-copy views
   are resolved from live layer bindings via `BoundKVCache` rather than cached
   in duplicate dictionaries keyed by Python tensor identity.

## Module Layout

| Module | Responsibility |
| :--- | :--- |
| `vllm_ascend/core/kv_cache_protocols.py` | Typed `Protocol` definitions for optional model, spec, and backend callbacks. |
| `vllm_ascend/core/kv_cache_accounting.py` | Ascend exceptions to Core device pool accounting (310P private pools or spec-owned hooks). |
| `vllm_ascend/core/kv_cache_config_builder.py` | Ascend config builder delegating standard grouping and placement to Core. |
| `vllm_ascend/core/kv_cache_region.py` | Device byte-range descriptor (`CacheRegion`) used to match aliased pages safely. |
| `vllm_ascend/attention/kv_cache_interface.py` | Ascend `KVCacheSpec` subclasses and component-splitting contracts. |
| `vllm_ascend/attention/kv_cache_layout.py` | Layout resolution (`resolve_page_layout`, `manager_cache_pages`, `PhysicalCacheLayout`, `plan_component_layouts`). |
| `vllm_ascend/attention/kv_cache_views.py` | Byte-accurate slicing helpers (`KVCacheComponentPlanes`, `create_cache_component_views`, `create_contiguous_cache_component_views`, `create_dense_kv_views`). |
| `vllm_ascend/attention/kv_cache_binding.py` | Runtime binding (`bind_ascend_kv_caches`, `BoundKVCache`, `resolve_connector_kv_caches`, `bound_component_planes`, `KVCacheViewMixin`, `SFACacheBackendMixin`). |
| `vllm_ascend/worker/kv_cache_placement.py` | KVPP physical cache placement planning. |
| `vllm_ascend/worker/v2/kv_cache_init.py` | MRv2 runner hooks: aligned-transfer allocation bridge (`ascend_kv_cache_init`) and byte-range copy-plane mapping (`resolve_copy_pages_by_allocation`, `sync_contiguous_plane_copy_views`). |
| `vllm_ascend/worker/v2/attn_metadata.py` | Attention state/metadata construction and `adapt_kv_cache_layer_configs`. |

## End-to-End Lifecycle

```mermaid
flowchart TD
    A["Core layer discovery & backend spec resolution (resolve_kv_cache_spec / customize_spec)"] --> B["Grouping (Core SupportsKVCacheGrouping / optional get_shared_backing_groups)"]
    B --> C["Device pool accounting (Core default or kv_cache_accounting.py)"]
    C --> D["Placement (Core default, Model get_ascend_kv_cache_config, or HiSparse place_ascend_hisparse_cache)"]
    D --> E["Core init_kv_cache (wrapped by ascend_kv_cache_init when aligned transfer buffer is needed)"]
    E --> F["Ascend view binding (bind_ascend_kv_caches -> Backend.bind_kv_cache / KVCacheViewMixin)"]
    F --> G["Runtime consumers: Kernels (layer.kv_cache), Connectors (resolve_connector_kv_caches), Block copies (sync_contiguous_plane_copy_views)"]
```

### Runtime View Contract (`BoundKVCache`)

- `BoundKVCache.set_transfer_views(layer, views)` stores an explicit transfer
  view when the physical transfer layout differs from the kernel compute layout
  (for example, MiniMax M3 multi-head HND vs. transposed BNHD). Backends that
  set explicit transfer views must clear them (`None`) on rebind.
- `BoundKVCache.resolve(layer, page, strict_planes=...)` validates views
  against the current allocation and exposes `kernel_views`, `transfer_views`,
  and `copy_views`.
- `resolve_connector_kv_caches(kv_caches, forward_context)` maps raw 4D manager
  pages to bound device component views without mutating Core's mapping.
- `sync_contiguous_plane_copy_views(runner)` matches pages by device byte range
  (`CacheRegion`) rather than Python `id(tensor)`, fails loudly on stale,
  missing, conflicting, strided, or mismatched plane mappings, and clears the
  pending map after syncing.

### Aligned Allocation Bridge (`ascend_kv_cache_init`)

`vllm_ascend/worker/v2/kv_cache_init.py` temporarily wraps
`vllm_model_runner.init_kv_cache` with `_ScopedCacheInit` (guarded by a lock
and a `ContextVar`) to inject `allocate=` for transfer-aligned buffers while
passing through `*args, **kwargs` unchanged.

- When upstream Core natively accepts an allocator argument on
  `initialize_kv_cache`, `_ScopedCacheInit` can be removed.

## Optional Callbacks (`kv_cache_protocols.py`)

Implement only the callbacks your model, spec, or backend actually needs:

| Protocol | Owner & Method | When to Implement |
| :--- | :--- | :--- |
| `BackendLayout` | `Backend.resolve_kv_cache_spec(layer, config, spec) -> KVCacheSpec` | Replace or promote a spec before grouping (for example, contiguous component layout). |
| `ComponentPreference` | `Backend.uses_contiguous_cache_components(spec) -> bool` (or a bool attribute) | Prefer contiguous component planes when physical constraints allow them. |
| `BackendBinding` | `Backend.bind_kv_cache(layer, page, spec, config) -> None` | Split Core's 4D page into Ascend kernel/transfer views. Absent hooks keep Core's default binding. |
| `SharedBackingGroups` | `Spec.get_shared_backing_groups(config, layers)` | Supply shared backing groups and draft-to-owner aliases before grouping (for example, DSpark). |
| `PoolAccounting` | `Spec.get_ascend_pool_bytes_per_block(config, groups) -> int \| None` | Account for device allocations outside Core's standard shared pool. Return `None` to delegate to Core. |
| `ModelPlacement` | `Model.get_ascend_kv_cache_config(config, groups, num_blocks)` | Provide custom placement for ordinary projected groups. |
| `HiSparsePlacement` | `Model.place_ascend_hisparse_cache(config, groups, num_blocks, default_placement)` | Custom HiSparse placement; returning `None` keeps HiSparse active with default placement. |
| `CacheReuseProvider` | `Model.get_ascend_cache_reuse_policy() -> CacheReusePolicy \| None` | Declare layerwise cache reuse policy independently of `SupportsKVCacheGrouping`. |

## Mainstream Model Reference Matrix

Use this table to find the closest existing reference implementation when
adapting a new model:

| Model / Package | Grouping | Placement | Reuse / Accounting | View / Backend Hooks | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `models/deepseek_v4/` | `get_kv_cache_groups` (`cache_config.py`) | `get_ascend_kv_cache_config` (`cache_config.py`) | `get_ascend_cache_reuse_policy` (`cache_config.py`) | Uses MLA/SFA backend mixins | Shared DeepSeek V4 cache grouping & layerwise reuse. |
| `models/deepseek_v41/` | `get_kv_cache_groups` (`cache_config.py`) | `get_ascend_kv_cache_config` (`cache_config.py`) | — | Uses MLA/SFA backend mixins | Owns V4.1 bounded replay selection inside `models/deepseek_v41/`. |
| `models/deepseek_mtp.py` | Core default | Core default | `get_ascend_cache_reuse_policy` | Standard backend binding | MTP draft reuse policy only. |
| `models/glm5next/` | `get_kv_cache_groups` (`cache_config.py`) | `get_ascend_kv_cache_config` (`cache_config.py`) | `get_ascend_cache_reuse_policy` (`cache_config.py`) | Uses MLA/SFA backend mixins | Pooled cache layout with layerwise reuse. |
| `models/kimi_k3/` | `get_kv_cache_groups` (`cache_config.py`) | `get_ascend_kv_cache_config` (`cache_config.py`) | `get_ascend_cache_reuse_policy` (`cache_config.py`, `kimi_k3.py`) | Paired SFA cache helpers | Paired SFA grouping and custom placement. |
| `models/qwen4_exp/` (QSA) | `get_kv_cache_groups` (`cache_config.py`) | `get_ascend_kv_cache_config`, `place_ascend_hisparse_cache` (`cache_config.py`) | `get_ascend_cache_reuse_policy` (`cache_config.py`) | `uses_contiguous_cache_components` (`qsa.py`) | Full example covering QSA, HiSparse placement, and layerwise reuse. |
| `models/step5/` | `get_kv_cache_groups` (`cache_config.py`) | `get_ascend_kv_cache_config` (`cache_config.py`) | — | Standard backend binding | Custom grouping and placement without layerwise reuse hook. |
| `models/minimax_m3/` | `get_shared_backing_groups` (`cache_config.py`) | Core default | — | `uses_contiguous_cache_components = True` & custom `_bind_component_views` (`msa_m3.py`) | Exposes transposed BNHD compute views while keeping physical HND transfer views via `BoundKVCache`. |
| `models/hy_v4_flash/` | `get_kv_cache_groups` (`model.py`) | Core default | `get_ascend_pool_bytes_per_block` (`config.py`) | `uses_contiguous_cache_components = True` (`attention_backend.py`) | Spec-owned device pool accounting hook. |

Shared backend hooks:

- `AscendAttentionBackend` (`attention/attention_v1.py`), `fa3_v1.py`, and
  `flash_attention_v3.py` implement `resolve_kv_cache_spec`.
- `AscendMLABackend` (`attention/mla_v1.py`) and `SFACacheBackendMixin`
  (`attention/kv_cache_binding.py`) implement `uses_contiguous_cache_components`.
- `models/common/draft_cache.py` provides a reusable `get_shared_backing_groups`
  helper for draft/owner aliasing.

## Special Execution Paths

Standard MRv2 runners follow the Core `init_kv_cache` flow shown above. The
following specialized paths take over when enabled:

- **310P private pools**: When `HardwareCapability.STANDARD_WORKER_PATCHES` is
  absent and there are multiple groups, `kv_cache_accounting.py` checks
  `vllm_ascend._310p.kv_cache_sharing.get_310p_private_pool_bytes_per_block`.
- **KVPP physical placement**: Handled in
  `vllm_ascend/worker/kv_cache_placement.py` (see [kvpp.md](kvpp.md)).
- **HiSparse**: Models such as Qwen4 QSA can override placement through
  `Model.place_ascend_hisparse_cache`; returning `None` keeps HiSparse active
  with the default placement.
- **Layerwise offload & reuse**: Reuses model-provided
  `get_ascend_cache_reuse_policy()` independently of `SupportsKVCacheGrouping`,
  with reuse accounting owned by
  `distributed/kv_transfer/kv_pool/ascend_store/layerwise/cache_planner.py`.

## Connector, Offload, and Transfer Constraints

- **Buffer alignment**: When `kv_transfer_config` is enabled (excluding
  HiSparse AscendStore), `ascend_kv_cache_init` injects
  `allocate_transfer_buffer(size, KV_CACHE_BUFFER_ALIGNMENT, device)`.
- **KV-sharing readers**: `resolve_connector_kv_caches` skips layers with
  `kv_sharing_target_layer_name` so connectors only map owner allocations.
- **HiSparse indexer transfer views**: `hisparse_indexer_transfer_views` only
  applies `cache[::stride]` when `cache.stride(0) == math.prod(cache.shape[1:])`
  to avoid double-striding Core pages that already skip other slab slots.
- **Copy-plane ownership validation**: `sync_contiguous_plane_copy_views`
  validates device byte ranges (`CacheRegion`), owning memory pool, and stride
  geometry; stale, missing, conflicting, or mismatched mappings raise
  `RuntimeError` and clear pending views.

## Checklist: Adapting KV Cache Management for a New Model

### Case A: Standard Attention / MLA Model (No Custom Pool)

1. Reuse an existing Ascend attention backend and spec; no model-level KV cache
   callback is needed.
2. Verify Core `init_kv_cache` and `bind_ascend_kv_caches` work with your
   model's head/block dimensions and KV layout (`LBNHC` / `LBHNC`).

### Case B: Model with Custom Packed / Multi-Component / Indexer Layout

1. **Define or extend a `KVCacheSpec`** in
   `vllm_ascend/attention/kv_cache_interface.py` (or the owning model package):
   - Implement `split(...)` using helpers from `kv_cache_views.py` so both
     dense manager pages and contiguous component planes stay byte-accurate.
   - Only implement `get_ascend_pool_bytes_per_block` if the spec allocates
     bytes outside Core's shared pool.
   - Only implement `get_shared_backing_groups` if draft/shared layers must be
     grouped with an owner before standard grouping.
2. **Adapt the attention backend**:
   - Inherit `KVCacheViewMixin` (or `SFACacheBackendMixin` for SFA-style specs).
   - Implement `resolve_kv_cache_spec` if the backend must adjust the spec
     before grouping.
   - Override `_bind_component_views(layer, views, spec)` if the kernel layout
     differs from the physical transfer layout. Call
     `BoundKVCache.set_transfer_views(layer, None)` first on rebind to avoid
     stale views.
3. **Add focused unit tests**:
   - Cover binding and rebind (no stale `_ascend_transfer_kv_cache`).
   - Cover `resolve_connector_kv_caches` against raw 4D manager pages.
   - Cover `sync_contiguous_plane_copy_views` and block copy if the spec uses
     multi-component planes.

### Case C: Model with Custom Grouping, Placement, or Layerwise Reuse

Keep all model-specific logic inside `vllm_ascend/models/<model>/`:

- Custom projected group placement: implement `Model.get_ascend_kv_cache_config`.
- Custom HiSparse placement: implement `Model.place_ascend_hisparse_cache`.
- Layerwise cache reuse policy: implement `Model.get_ascend_cache_reuse_policy`.
- Feature selection (such as bounded replay): keep it in the owning model
  package rather than adding model-type checks to `attention/` or `core/`.

## Verification and Test Entry Points

When adapting a model or backend, follow the closest existing unit tests:

- `tests/ut/worker/test_model_runner_v2_kv_cache.py`: Core binding, rebind
  cleanup, `BoundKVCache`, pool-scoped slot overlap, and
  `sync_contiguous_plane_copy_views` validation (`stale`, `missing`, `conflict`,
  `stride`, `geometry`).
- `tests/ut/core/test_kv_cache_config_builder.py`: Grouping, placement, and
  pool-accounting delegation.
- `tests/ut/distributed/kv_transfer/kv_p2p/mooncake/test_base_worker.py`:
  Connector resolution against raw 4D manager pages and stale transfer views.
- `tests/ut/distributed/ascend_store/test_hisparse_memcache_registration.py`:
  HiSparse indexer transfer registration and single-stride idempotency.
- Model-specific tests under `tests/ut/models/` (for example, `minimax_m3/`,
  `qwen4_exp/`, `test_deepseek_v41_cache.py`, `test_hy_v4_flash.py`).

## Anti-Patterns to Avoid

- Do **not** add `if model_type == ...` or architecture allowlists into
  `kv_cache_binding.py`, `kv_cache_layout.py`, or `kv_cache_accounting.py`.
- Do **not** introduce reverse imports from `vllm_ascend/core/` into
  `vllm_ascend/models/` or `vllm_ascend/distributed/layerwise/`.
- Do **not** cache bound KV views keyed by Python `id(tensor)`; resolve from
  live layer bindings or match allocations by device byte range (`CacheRegion`).
- Do **not** read or write `layer._ascend_transfer_kv_cache` directly outside
  `BoundKVCache`.
- Do **not** call `.view(torch.int8)` on potentially strided pages without
  ensuring contiguity or slicing from `untyped_storage()` with an explicit
  `storage_offset`.
