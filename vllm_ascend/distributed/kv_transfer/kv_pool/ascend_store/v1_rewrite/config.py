# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from itertools import accumulate
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.utils import get_pp_indices
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec, MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, UniformTypeKVCacheSpecs, get_group_layout

from .backend.memcache import validate_host_tcp
from .backend.mooncake import validate_layerwise_config

_MAX_DEFAULT_PREFETCH_LAYERS = 8


def resolve_config(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig):
    transfer = vllm_config.kv_transfer_config
    extra = transfer.kv_connector_extra_config
    for old, new in (("consumer_is_to_put", "save_decode_cache"), ("consumer_is_to_load", "enable_lookup")):
        if old in extra:
            raise ValueError(f"{old} has been replaced by {new}")

    backend = extra.get("backend", "mooncake")
    backend = backend.lower() if isinstance(backend, str) else backend
    if backend not in ("mooncake", "memcache"):
        raise ValueError(f"Unsupported AscendStore backend: {backend!r}")
    role = transfer.kv_role
    layerwise = bool(extra.get("use_layerwise", False))
    load_async = bool(extra.get("load_async", False))
    save_decode = bool(extra.get("save_decode_cache", False))
    discard_partial = extra.get("discard_partial_chunks", True)

    layouts, hisparse = _pool_layouts(kv_cache_config)
    if hisparse:
        _validate_hisparse(vllm_config, backend, layerwise, load_async, discard_partial)
    peer_tp = _resolve_peer_tp(vllm_config, layouts, layerwise)
    if layerwise and backend == "mooncake":
        validate_layerwise_config(vllm_config, kv_cache_config, layouts)

    return {
        "backend": backend,
        "kv_role": role,
        "peer_tp": peer_tp,
        "prefill_pp_ends": _prefill_pp_ends(vllm_config, layerwise),
        "use_layerwise": layerwise,
        "load_async": load_async and not layerwise,
        "save_decode_cache": save_decode,
        "can_store": role in ("kv_producer", "kv_both") or save_decode,
        "enable_lookup": bool(extra.get("enable_lookup", role != "kv_consumer")),
        "discard_partial_chunks": bool(discard_partial),
        "layerwise_store_backlog": 8 if layerwise and backend == "mooncake" and len(layouts) > 1 else None,
        "prefetch_layers": _prefetch_layers(vllm_config, kv_cache_config, extra, backend) if layerwise else 0,
        "layerwise_max_transfer_blocks": max(0, int(extra.get("layerwise_max_transfer_blocks", 0))) if layerwise else 0,
        "layerwise_max_transfer_bytes": max(0, int(extra.get("layerwise_max_transfer_bytes", 0))) if layerwise else 0,
    }


def _pool_layouts(kv_cache_config: KVCacheConfig):
    layouts = []
    hisparse = kv_cache_config.hisparse_host_num_blocks is not None
    for group in kv_cache_config.kv_cache_groups:
        layout = get_group_layout(group)
        specs = layout.kv_cache_specs.values() if isinstance(layout, UniformTypeKVCacheSpecs) else (layout,)
        if any(isinstance(spec, MambaSpec) and spec.mamba_cache_mode != "align" for spec in specs):
            raise ValueError("Mamba pooling requires aligned prefix caching")
        layouts.append(layout)
        hisparse = hisparse or group.host_resident or group.role == "hisparse_source"
    return tuple(layouts), hisparse


def _validate_hisparse(vllm_config: VllmConfig, backend: str, layerwise: bool, load_async: bool, discard_partial: bool):
    if backend != "memcache" or layerwise or vllm_config.kv_transfer_config.kv_role != "kv_both":
        raise ValueError("HiSparse requires Memcache with whole-block transfers and kv_role=kv_both")
    if not load_async or discard_partial is not True:
        raise ValueError("HiSparse requires load_async=true and discard_partial_chunks=true")
    hisparse = vllm_config.attention_config.hisparse_config
    if hisparse is None or not hisparse.eager_host_mirror:
        raise ValueError("HiSparse pooling requires eager_host_mirror=true")
    validate_host_tcp()


def _prefill_pp_ends(vllm_config: VllmConfig, layerwise: bool) -> tuple[int, ...]:
    transfer = vllm_config.kv_transfer_config
    role = transfer.kv_role
    if role == "kv_both":
        return ()
    extra = transfer.kv_connector_extra_config
    peer = "prefill" if role == "kv_consumer" else "decode"
    local_pp = vllm_config.parallel_config.pipeline_parallel_size
    peer_pp = _peer_size(extra.get(f"{peer}_pp_size"), local_pp)
    partition = extra.get(f"{peer}_pp_layer_partition")
    if peer_pp == local_pp and not partition:
        return ()
    layers = vllm_config.model_config.get_total_num_hidden_layers()
    if partition:
        counts = list(map(int, partition.split(",")))
        if len(counts) != peer_pp or sum(counts) != layers or min(counts) < 0:
            raise ValueError(f"Invalid {peer} PP layer partition {partition!r} for {layers} layers on {peer_pp} stages")
        ends = tuple(accumulate(counts))
    else:
        size, remainder = divmod(layers, peer_pp)
        counts = [size] * peer_pp
        for rank in range(peer_pp - remainder - 1, peer_pp - 1):
            counts[rank] += 1
        ends = tuple(accumulate(counts))
    if peer_pp == local_pp and all(get_pp_indices(layers, i, local_pp)[1] == end for i, end in enumerate(ends)):
        return ()
    if not layerwise and not (vllm_config.additional_config or {}).get("enable_kvpp"):
        if role == "kv_consumer" and local_pp == 1 and extra.get("save_decode_cache", False):
            return ends
        if role == "kv_producer" and peer_pp == 1:
            return ()
    raise NotImplementedError("Transferring between these PP layouts needs repartitioning")


def _resolve_peer_tp(vllm_config: VllmConfig, layouts: tuple[KVCacheSpec, ...], use_layerwise: bool) -> int:
    transfer = vllm_config.kv_transfer_config
    parallel = vllm_config.parallel_config
    peer = "prefill" if transfer.kv_role == "kv_consumer" else "decode"
    extra = transfer.kv_connector_extra_config
    if transfer.kv_role != "kv_both":
        sizes = (
            ("dcp", parallel.decode_context_parallel_size),
            ("pcp", parallel.prefill_context_parallel_size),
        )
        for axis, size in sizes:
            if _peer_size(extra.get(f"{peer}_{axis}_size"), size) != size:
                raise NotImplementedError(f"Transferring between different {axis.upper()} layouts needs repartitioning")

    local_tp = parallel.tensor_parallel_size
    peer_tp = _peer_size(extra.get(f"{peer}_tp_size"), local_tp)
    model = vllm_config.model_config
    if local_tp == peer_tp:
        return peer_tp
    if any(
        isinstance(spec, MambaSpec)
        for group in layouts
        for spec in (group.kv_cache_specs.values() if isinstance(group, UniformTypeKVCacheSpecs) else (group,))
    ):
        raise NotImplementedError("Repartitioning recurrent state across TP sizes requires a state layout")
    if (vllm_config.additional_config or {}).get("enable_kvpp"):
        from vllm_ascend.ascend_config import KVPPConfig

        if KVPPConfig.from_vllm_config(vllm_config).size > 1:
            raise NotImplementedError("Repartitioning KVPP layers across different TP sizes is unsupported")
    heads = 1 if model.use_mla else model.get_total_num_kv_heads()
    largest_tp = max(local_tp, peer_tp)
    if min(heads, local_tp) == min(heads, peer_tp):
        return peer_tp
    if heads < largest_tp or heads % largest_tp or largest_tp % min(local_tp, peer_tp):
        raise NotImplementedError("TP peers must split KV heads at compatible boundaries")
    if use_layerwise or hasattr(model.hf_text_config, "index_topk"):
        raise ValueError("Splitting KV heads across different TP sizes requires whole-block transfers with dense KV")
    if len(layouts) > 1 and not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        if any(not isinstance(layout, FullAttentionSpec) for layout in layouts):
            raise ValueError("Splitting KV heads across different TP sizes does not support hybrid KV cache groups")
    return peer_tp


def _peer_size(value: object, local: int) -> int:
    if isinstance(value, str):
        value = value.strip().removeprefix("+")
        if not value.isdecimal():
            return local
        value = int(value)
    if isinstance(value, (int, float)) and value >= 1:
        return int(value)
    return local


def _prefetch_layers(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, extra: dict[str, Any], backend: str):
    transfer = getattr(kv_cache_config, "kv_transfer_config", None)
    resolved = transfer.kv_connector_extra_config if transfer is not None else extra
    plan = resolved.get("_layerwise_reuse_layout")
    if resolved.get("_layerwise_reuse_backing_bytes") is not None or (plan is not None and plan.has_layer_reuse):
        raise NotImplementedError("Layerwise buffer reuse needs request-private snapshots across model steps")
    if plan is not None:
        return plan.num_prefetch_layers
    if "layerwise_prefetch_layers" in extra:
        prefetch = extra["layerwise_prefetch_layers"]
        if prefetch is not None or backend == "mooncake":
            return _layer_count(prefetch, "layerwise_prefetch_layers")
    if backend == "mooncake":
        return 2
    shared = extra.get("layerwise_num_shared_buffers")
    if shared is None:
        count = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
    else:
        count = _layer_count(shared, "layerwise_num_shared_buffers")
    return min(max(1, count), _MAX_DEFAULT_PREFETCH_LAYERS)


def _layer_count(value: Any, key: str):
    count = int(value)
    if count < 1 or isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    return count
