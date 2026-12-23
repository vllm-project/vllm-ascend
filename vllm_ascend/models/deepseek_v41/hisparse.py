# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepSeek V4.1 shared compressed sources on the common HiSparse data plane."""

from __future__ import annotations

import inspect
from dataclasses import replace

import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX, get_hisparse_kv_cache_groups
from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig, create_hisparse_cache_handle
from vllm.v1.kv_cache_interface import (
    HiSparsePageSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    SparseCacheRole,
)

from vllm_ascend.attention.sfa_hisparse import build_hisparse_prefill_staging_plan
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, legacy_manager_config
from vllm_ascend.core.kv_cache_interface import (
    AscendCircularBufferSpec,
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.hisparse.layout import HISPARSE_RESIDENT_SUFFIX as HISPARSE_DEVICE_SUFFIX
else:
    from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX

_DSV41_KV_OWNERS = frozenset({2, 8, 14, 20})
_DEFAULT_OFFLOADED_SOURCES = (20,)
_A5_MXFP4_ROW_BYTES = 320


def offloaded_sources(vllm_config) -> set[int]:
    """Follow upstream vllm-project/vllm#65970 selective-owner option (source 20 by default)."""
    transfer = vllm_config.kv_transfer_config
    extra = transfer.kv_connector_extra_config if transfer is not None else {}
    sources = set(extra.get("dsv41_sources", _DEFAULT_OFFLOADED_SOURCES))
    if not sources or not sources <= _DSV41_KV_OWNERS:
        raise ValueError("dsv41_sources must select KV owners 2, 8, 14, or 20")
    return sources


def owner_number(name: str) -> int:
    if ".layers." not in name:
        return -1
    return int(name.rsplit(".layers.", 1)[1].split(".", 1)[0])


def _index_topk(vllm_config) -> int:
    text_config = getattr(vllm_config.model_config, "hf_text_config", None) or vllm_config.model_config.hf_config
    return text_config.index_topk


def _select_source_specs(vllm_config, specs):
    owners = offloaded_sources(vllm_config)
    topk = _index_topk(vllm_config)
    main = {
        name: replace(
            spec,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
            topk_buffer_width=topk,
        )
        for name, spec in specs.items()
        if name.endswith(".long_kv_cache") and owner_number(name) in owners
    }
    missing = owners - {owner_number(name) for name in main}
    if missing:
        raise ValueError(f"Selected DSV4.1 HiSparse owners are absent from this model: {sorted(missing)}")
    return main, main | {
        name: spec
        for name, spec in specs.items()
        if isinstance(spec, AscendMLAAttentionSpec) and spec.cache_role is SparseCacheRole.INDEXER
    }


def _to_layer_configs(layers):
    if not layers:
        return {}
    first = next(iter(layers.values()))
    if isinstance(first, KVCacheLayerConfig):
        return layers
    return {
        name: KVCacheLayerConfig(
            legacy_manager_config(spec),
            spec,
            is_draft=getattr(spec, "is_draft", False),
        )
        for name, spec in layers.items()
    }


def cache_groups(vllm_config, layers):
    """Separate long-lived GPU KV from reclaimable source copies and SWA."""
    layer_configs = _to_layer_configs(layers)
    specs = {name: config.spec for name, config in layer_configs.items()}

    main, selected = _select_source_specs(vllm_config, specs)
    selected_configs = {name: replace(layer_configs[name], spec=spec) for name, spec in selected.items()}
    for name in main:
        for suffix in (HISPARSE_DEVICE_SUFFIX, HISPARSE_HOT_SUFFIX):
            derived_name = name + suffix
            if derived_name in layer_configs:
                selected_configs[derived_name] = layer_configs[derived_name]

    groups = get_hisparse_kv_cache_groups(vllm_config, selected_configs)
    if groups is None:
        raise RuntimeError("Expected HiSparse KV cache groups for DeepSeek-V4.1")
    # On Core without vllm-project/vllm#65905, HiSparseHotManager.Params.blocks_per_request
    # is sized by logical block_size instead of compressed storage rows (spec.num_states).
    for i, group in enumerate(groups):
        if not issubclass(group.manager_cls, HiSparseHotManager):
            continue
        source_specs = [
            main[base]
            for name in group.layer_names
            if name.endswith(HISPARSE_HOT_SUFFIX) and (base := name[: -len(HISPARSE_HOT_SUFFIX)]) in main
        ]
        if not source_specs:
            continue
        storage_rows = min(s.num_states for s in source_specs)
        logical_rows = source_specs[0].block_size
        if storage_rows >= logical_rows:
            continue
        resolved = ResolvedHiSparseConfig.from_vllm_config(
            vllm_config, max(s.topk_buffer_width or _index_topk(vllm_config) for s in source_specs), logical_rows
        )
        params = getattr(group.manager_config, "params", None)
        if (
            resolved is not None
            and params is not None
            and hasattr(params, "blocks_per_request")
            and params.blocks_per_request < (min_blocks := cdiv(resolved.device_buffer_size, storage_rows))
        ):
            groups[i] = replace(
                group,
                manager_config=replace(group.manager_config, params=replace(params, blocks_per_request=min_blocks)),
            )

    # Keep non-offloaded main KV and all indexer K in the same full-length
    # scheduler group. The GPU block IDs are independent of host IDs.
    indexer_specs = groups[1].kv_cache_specs
    resident = {
        name: replace(
            layer_configs[name],
            spec=indexer_specs[name]
            if name in indexer_specs
            else (replace(spec, cache_role=None) if spec.cache_role is SparseCacheRole.SPARSE else spec),
            manager_config=groups[1].manager_config,
        )
        for name, spec in specs.items()
        if isinstance(spec, AscendMLAAttentionSpec) and name not in main
    }
    groups[1] = KVCacheGroup.from_layers(
        resident,
        host_resident=groups[1].host_resident,
        enable_kv_transfer=groups[1].enable_kv_transfer,
        role=groups[1].role,
    )

    # Place each circular compressor ring in its own group (1 fixed block/req)
    # so multiple ring layers do not multiply HMA's global block size, then pack
    # SWA layers per group within that aligned block size without inflating pool_bytes_per_block.
    for name, spec in specs.items():
        if isinstance(spec, AscendCircularBufferSpec):
            groups.append(KVCacheGroup.from_layers({name: layer_configs[name]}, enable_kv_transfer=False))
    align = max(
        (
            g.page_size_bytes
            for g in groups
            if any(isinstance(spec, HiSparsePageSpec) for spec in g.kv_cache_specs.values())
        ),
        default=1,
    )
    raw_target = max(
        (g.page_size_bytes for g in groups if not g.host_resident),
        default=0,
    )
    target_block_bytes = cdiv(raw_target, align) * align
    swa_matching = {name: spec for name, spec in specs.items() if isinstance(spec, AscendSlidingWindowMLASpec)}
    for draft in (False, True):
        partition = {name: spec for name, spec in swa_matching.items() if layer_configs[name].is_draft == draft}
        if not partition:
            continue
        width = max(1, target_block_bytes // max(spec.page_size_bytes for spec in partition.values()))
        names = list(partition)
        for start in range(0, len(names), width):
            subset = {name: layer_configs[name] for name in names[start : start + width]}
            groups.append(KVCacheGroup.from_layers(subset, enable_kv_transfer=False))

    return groups


def resolve_native_specs(vllm_config, specs, configs):
    """Build Core-owned managers for derived native Resident and Hot entries."""
    from vllm.v1.hisparse.layout import get_hisparse_page_layer_configs

    sources, selected = _select_source_specs(vllm_config, specs)
    layouts = {
        name: replace(spec, cache_role=None)
        if isinstance(spec, AscendMLAAttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE
        else spec
        for name, spec in specs.items()
    }
    layouts.update(selected)
    layouts.update(sources)
    configs = {name: replace(configs[name], spec=spec) for name, spec in layouts.items()}
    derived = get_hisparse_page_layer_configs(vllm_config, {name: configs[name] for name in selected})
    configs.update(derived)
    return {name: config.spec for name, config in configs.items()}, configs


def _bind_compressed_storage(handle, storage_block_size: int) -> None:
    """Adapt Core's logical block_size binding to compressed rows on this handle."""
    runtime = handle.runtime
    runtime._ascend_storage_block_size = storage_block_size

    def _wrap_bind(fn):
        def _bound(*args, block_size: int, **kwargs):
            runtime._ascend_logical_block_size = block_size
            return fn(*args, block_size=storage_block_size, **kwargs)

        return _bound

    handle.bind_cache = _wrap_bind(handle.bind_cache)
    runtime.bind_hot_cache = _wrap_bind(runtime.bind_hot_cache)


def create_source_handle(vllm_config, layer_number, spec):
    if vllm_config.attention_config.hisparse_config is None or layer_number not in offloaded_sources(vllm_config):
        return None
    parallel = vllm_config.parallel_config
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        raise ValueError("DSV4.1 HiSparse currently requires PCP1 and DCP1")
    if spec.dtype != torch.uint8 or spec.head_size != _A5_MXFP4_ROW_BYTES:
        raise ValueError(f"DSV4.1 HiSparse currently requires A5 MXFP4 rows ({_A5_MXFP4_ROW_BYTES} bytes)")
    kwargs = {"is_index_group_leader": True, "row_width": spec.head_size, "kv_dtype": spec.dtype}
    supports_storage_block_size = "storage_block_size" in inspect.signature(create_hisparse_cache_handle).parameters
    if supports_storage_block_size:
        kwargs["storage_block_size"] = spec.num_states
    handle = create_hisparse_cache_handle(vllm_config, _index_topk(vllm_config), **kwargs)
    if not supports_storage_block_size and spec.num_states != spec.block_size:
        _bind_compressed_storage(handle, spec.num_states)
    handle.runtime._ascend_v41_legacy_runtime = not supports_storage_block_size
    handle.runtime._ascend_post_create_cache_ops = lambda h=handle: prepare_source_attention(h)
    handle.runtime._ascend_prepare_cache_views = prepare_cache_views
    return handle


def prepare_cache_views(kv_cache_config, kv_caches):
    """Expose A5 PA_BBND views, including separate packed indexer scales."""
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in get_group_layer_layouts(group).items():
            if getattr(spec, "model_version", None) != "deepseek_v41" and not (
                isinstance(spec, AscendCircularBufferSpec) and name.endswith(".compressor.state_cache")
            ):
                continue
            cache = kv_caches[name]
            if not isinstance(spec, AscendMLAAttentionSpec) or not spec.scale_dim:
                # Generic allocation uses [B,H,N,C]; the A5 ABI uses [B,N,H,C] with contiguous page dims.
                if cache.shape[1] == 1:
                    kv_caches[name] = torch.as_strided(
                        cache,
                        (cache.shape[0], cache.shape[2], 1, cache.shape[3]),
                        (cache.stride(0), cache.stride(2), cache.stride(2), cache.stride(3)),
                        storage_offset=cache.storage_offset(),
                    )
                else:
                    kv_caches[name] = cache.transpose(1, 2)
                continue
            rows, stride, offset = spec.num_states, cache.stride(0), cache.storage_offset()
            raw = torch.as_strided(cache, (0,), (1,), storage_offset=0)
            key = torch.as_strided(
                raw,
                (cache.shape[0], rows, 1, spec.head_size),
                (stride, spec.head_size, spec.head_size, 1),
                storage_offset=offset,
            )
            item = get_dtype_size(spec.scale_dtype)
            scale = torch.as_strided(
                raw.view(spec.scale_dtype),
                (cache.shape[0], rows, 1, spec.scale_dim),
                (stride // item, spec.scale_dim, spec.scale_dim, 1),
                storage_offset=(offset + rows * spec.head_size) // item,
            )
            kv_caches[name] = (key, scale)


def resident_write_slots(slots, metadata):
    """Only complete C2 rows are written; speculative/padded slots stay masked."""
    slots = slots[: metadata.num_input_tokens]
    num_tokens = slots.shape[0]
    ratio = metadata.compress_ratio
    valid = slots >= 0
    if metadata.flat_slot_mapping is not None:
        # Retain replay/draft skip-update decisions made by the model builder.
        valid &= metadata.flat_slot_mapping[:num_tokens] >= 0
    token_rows = getattr(metadata, "hisparse_token_rows", None)
    if token_rows is not None and token_rows.shape[0] >= num_tokens and token_rows.device == slots.device:
        rows = token_rows[:num_tokens]
    else:
        rows = torch.arange(num_tokens, dtype=torch.int32, device=slots.device)
    valid &= rows < metadata.query_start_loc[metadata.num_actual_reqs]
    valid &= rows < metadata.num_actual_tokens
    if ratio == 1:
        return torch.where(valid, slots, -1)
    valid &= metadata.positions[:num_tokens].remainder(ratio) == ratio - 1
    return torch.where(valid, slots // ratio, -1)


def _invalidate_written_slots(runtime, written_slots, req_id_per_token) -> None:
    if hasattr(runtime, "invalidate_written_slots"):
        runtime.invalidate_written_slots(written_slots, req_id_per_token)
        return
    num_tokens = min(written_slots.numel(), req_id_per_token.numel())
    if num_tokens == 0:
        return
    table = runtime.index_group.device_global_indices
    group_table = getattr(runtime, "_v41_group_table", None)
    if group_table is None:
        group_table = torch.tensor([table.data_ptr()], dtype=torch.int64, device=table.device)
        runtime._v41_group_table = group_table
    num_state_rows, region_stride = table.shape
    runtime.cache_ops.hisparse_invalidate_written_slots(
        group_table,
        runtime.request_state_indices,
        req_id_per_token[:num_tokens],
        written_slots[:num_tokens],
        num_state_rows,
        region_stride,
    )


def finish_source_write(handle, metadata):
    if getattr(metadata, "hisparse_for_capture", False):
        return
    if not has_kv_transfer_group() or not get_kv_transfer_group().has_connector_metadata():
        return
    # Overwriting the tentative end of a C2 group must invalidate any hot copy.
    # The host coordinates, rather than resident block IDs, identify hot rows.
    if (
        metadata.flat_slot_mapping is not None
        and metadata.req_id_per_token is not None
        and handle.runtime.request_state_indices is not None
    ):
        _invalidate_written_slots(handle.runtime, metadata.flat_slot_mapping, metadata.req_id_per_token)
    handle.finish_kv_update()


def _host_block_table(handle):
    return handle.source_block_table if vllm_version_is("0.35.0") else handle.host_block_table


def _all_context_pages_on_device(handle) -> bool:
    return handle.all_context_pages_resident if vllm_version_is("0.35.0") else handle.all_context_pages_on_device


def resolve_attention(handle, metadata, logical_indices, *, new_index_group, logical_lengths=None):
    """Resolve each independent index group once, then reuse it in followers."""
    runtime = handle.runtime
    if not new_index_group:
        return handle._v41_attention_binding
    prefill_binding = getattr(handle, "_v41_prefill_binding", None)
    if metadata.num_decode_tokens != metadata.num_actual_tokens and prefill_binding is not None:
        cache, attention_metadata = prefill_binding
        indices, lengths = logical_indices, logical_lengths
    elif metadata.num_decode_tokens == metadata.num_actual_tokens:
        if logical_lengths is not None:
            cols = handle._v41_topk_cols[: logical_indices.shape[1]]
            logical_indices = torch.where(cols < logical_lengths, logical_indices, -1)
        # Shared KV sources (e.g. DSV4.1 layer 20) serve multiple independent
        # index groups (layers 20, 24, 28, 32, 36) within one forward pass.
        # Reset the per-step row cursor so each group reuses shared_topk without
        # overflowing max_swap_rows at high concurrency or during graph capture.
        begin_forward = getattr(runtime, "begin_forward", None)
        if begin_forward is not None:
            begin_forward()
        indices, lengths = handle.swap_in(
            metadata.req_id_per_token,
            _host_block_table(handle),
            logical_indices,
            block_size=metadata.storage_block_size,
            num_valid_rows=metadata.query_start_loc[-1:],
            return_valid_counts=True,
        )
        if lengths is not None and lengths.ndim == 1:
            lengths = lengths.unsqueeze(-1)
        cache = getattr(handle, "_v41_hot_attention_cache", None)
        if cache is None:
            cache = runtime.hot.attention_cache.unsqueeze(2)
        # Resolver outputs dense physical row addresses over the whole slab;
        # an identity table makes those addresses meaningful to PA attention.
        table, seq_lens = handle._v41_physical_table, handle._v41_physical_lengths
        attention_metadata = replace(
            metadata,
            block_table=table[: metadata.num_reqs],
            cache_seq_lens=seq_lens[: metadata.num_reqs],
            cmp_residual=None,
        )
    elif _all_context_pages_on_device(handle):
        cache = handle.view.cache.unsqueeze(2)
        rows = runtime.request_state_indices[: metadata.num_reqs].long().clamp_min(0)
        attention_metadata = replace(metadata, block_table=handle.block_table.index_select(0, rows))
        indices, lengths = logical_indices, logical_lengths
    else:
        # Prefill/mixed batches gather missing historical pages once per source
        # and index group, while current and shadow-resident rows stay on device.
        if metadata.seq_lens_cpu is None:
            raise RuntimeError("HiSparse prefill staging requires metadata.seq_lens_cpu")
        capacity = sum(
            cdiv(length, metadata.logical_block_size)
            for length in metadata.seq_lens_cpu[: metadata.num_actual_reqs].tolist()
        )
        plan = build_hisparse_prefill_staging_plan(
            _host_block_table(handle)[: metadata.num_reqs],
            metadata.cache_seq_lens[: metadata.num_reqs],
            metadata.storage_block_size,
            capacity,
        )
        plan.ensure_gpu_sources(
            handle.block_table,
            runtime.request_state_indices[: metadata.num_reqs],
            metadata.storage_block_size,
        )
        source = runtime.host_cache.view(-1, metadata.storage_block_size, runtime.row_width)
        cache = runtime.gather_prefill_cache(source, plan, handle.view.cache).unsqueeze(2)
        attention_metadata = replace(metadata, block_table=plan.block_table)
        indices, lengths = logical_indices, logical_lengths
    if metadata.num_decode_tokens != metadata.num_actual_tokens:
        handle._v41_prefill_binding = cache, attention_metadata
    handle._v41_attention_binding = cache, attention_metadata, indices, lengths
    return handle._v41_attention_binding


def prepare_source_attention(handle):
    """Allocate immutable physical-address metadata before graph capture."""
    runtime = handle.runtime
    cache = runtime.hot.attention_cache
    handle._v41_hot_attention_cache = cache.unsqueeze(2)
    handle._v41_physical_table = (
        torch.arange(cache.shape[0], dtype=torch.int32, device=cache.device)
        .expand(runtime.max_num_reqs, -1)
        .contiguous()
    )
    handle._v41_physical_lengths = torch.full(
        (runtime.max_num_reqs,), cache.shape[0] * cache.shape[1], dtype=torch.int32, device=cache.device
    )
    handle._v41_topk_cols = torch.arange(
        runtime.index_group.shared_topk.device_topk_rows.shape[1], dtype=torch.int32, device=cache.device
    )


def prepare_source_write_kv(handle, metadata):
    """Prepare full-batch source state before decoder-replay KV pre-write."""
    handle._v41_prefill_binding = None
    handle._v41_attention_binding = None
    handle._v41_replay_kv_written = False
    handle._v41_skip_source_write = False
    handle.prepare_group_for_batch(metadata)


def prepare_source_batch(handle, metadata):
    """A shared source is written once and staged at most once per forward."""
    handle._v41_prefill_binding = None
    handle._v41_attention_binding = None
    if getattr(handle, "_v41_replay_kv_written", False):
        handle._v41_replay_kv_written = False
        handle._v41_skip_source_write = True
        handle.runtime.begin_forward()
        return
    handle._v41_skip_source_write = False
    handle.prepare_group_for_batch(metadata)


def build_request_ids(token_rows, query_start_loc, output, *, uniform_decode: bool = False):
    """Refresh graph-stable request IDs without replacing their storage."""
    if uniform_decode:
        output.copy_(token_rows)
        return output
    output.copy_(torch.bucketize(token_rows, query_start_loc[1:], right=True))
    return output
