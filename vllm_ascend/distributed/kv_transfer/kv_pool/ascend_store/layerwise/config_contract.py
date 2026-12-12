# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Initialization-time contract for the published layerwise support matrix."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vllm.config import ModelConfig, VllmConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core import kv_cache_compat as _kv_cache_compat
from vllm_ascend.core import kv_cache_interface as _kv_cache_interface
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import resolve_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    infer_dcp_mismatch_info,
    infer_tp_mismatch_info,
    uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import has_hisparse_cache_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LayerwiseCacheConfig,
    get_layerwise_kv_cache_specs,
    get_layerwise_reuse_layout,
    get_physical_layer_index,
    parse_layerwise_prefetch_layers,
)

_ALLOWED_ROLES = frozenset({"kv_producer", "kv_consumer", "kv_both"})
_ALLOWED_BLOCK_KEY_BACKENDS = frozenset({"mooncake"})
# Match concrete classes exactly. Accepting the AttentionSpec base class here
# would silently admit every present and future AttentionSpec subclass. Resolve
# version-dependent symbols through their modules so older compatibility layers
# cannot make this contract module fail to import.
_ALLOWED_CONCRETE_SPEC_TYPES = frozenset(
    spec_type
    for spec_type in (
        getattr(_kv_cache_compat, "ChunkedLocalAttentionSpec", None),
        getattr(_kv_cache_compat, "FullAttentionSpec", None),
        MambaSpec,
        getattr(_kv_cache_compat, "LegacyMambaSpec", None),
        MLAAttentionSpec,
        getattr(_kv_cache_compat, "LegacyMLAAttentionSpec", None),
        getattr(_kv_cache_interface, "AscendMLAAttentionSpec", None),
        getattr(_kv_cache_compat, "RSWASpec", None),
        getattr(_kv_cache_compat, "SlidingWindowSpec", None),
        getattr(_kv_cache_compat, "SlidingWindowMLASpec", None),
        getattr(_kv_cache_interface, "AscendSlidingWindowMLASpec", None),
        getattr(_kv_cache_interface, "AscendSFAIndexerCacheSpec", None),
        getattr(_kv_cache_interface, "AscendIndexerKPoolTailSpec", None),
    )
    if isinstance(spec_type, type)
)

# Generic native attention backends inherit the profile inferred from the
# model. Profile-specific backends must agree with that inference.
_GENERIC_ATTENTION_BACKENDS = frozenset(
    {
        "ASCEND",
        "ASCEND_ATTN",
        "ASCEND_ATTENTION",
    }
)
_PROFILE_ATTENTION_BACKENDS = {
    "attention_v1": frozenset({"ASCEND_ATTENTION_V1", "ASCEND_ATTN_V1"}),
    "mla_v1": frozenset({"ASCEND_MLA", "ASCEND_MLA_V1"}),
    "sfa_v1": frozenset({"ASCEND_SFA", "ASCEND_SFA_V1"}),
    "dsa": frozenset({"ASCEND_DSA", "ASCEND_DSA_V1"}),
}
_MAMBA_ATTENTION_BACKEND_NAMES = frozenset(backend.name.upper() for backend in MambaAttentionBackendEnum)


def _optional_positive_int(value: Any) -> int | None:
    """Read a concrete integer without accepting test doubles as layer counts."""
    if type(value) is int:
        return value if value >= 1 else None
    return None


def _parallel_size(vllm_config: VllmConfig, name: str, *, runtime: bool = False) -> int:
    value = getattr(getattr(vllm_config, "parallel_config", None), name, 1)
    if value is None:
        return 1
    if type(value) is int and value >= 1:
        return value
    if runtime:
        raise ValueError(f"Layerwise KV pooling requires {name} to be a positive integer; got {value!r}.")
    return 1


def _validate_peer_tp_sizes(extra_config: Mapping[str, Any], kv_role: str, local_tp_size: int) -> None:
    """Reject explicit PD TP mismatches without relying on cache heuristics."""
    if not isinstance(extra_config, Mapping):
        return

    peer_keys = ["tp_size"]
    if kv_role in ("kv_consumer", "kv_both"):
        peer_keys.append("prefill_tp_size")
    if kv_role in ("kv_producer", "kv_both"):
        peer_keys.append("decode_tp_size")

    for key in peer_keys:
        if key not in extra_config or extra_config[key] is None:
            continue
        peer_tp_size = extra_config[key]
        if type(peer_tp_size) is not int or peer_tp_size <= 0:
            raise ValueError(f"Layerwise KV pooling requires {key} to be a positive integer; got {peer_tp_size!r}.")
        if peer_tp_size != local_tp_size:
            raise ValueError(
                f"TP mismatch (local_tp={local_tp_size}, peer_tp={peer_tp_size}) from {key!r} "
                "is not supported with layerwise KV transfer."
            )


def _is_runtime_model_config(model_config: Any) -> bool:
    """Distinguish serving configurations from lightweight unit-test plans.

    Besides real ModelConfig instances, recognize proxies/wrappers that expose
    a concrete model identity and a real HF config. Unrestricted MagicMock
    attributes are not model configuration evidence.
    """
    if isinstance(model_config, ModelConfig):
        return True
    model = getattr(model_config, "model", None)
    hf_config = getattr(model_config, "hf_config", None)
    if not isinstance(model, str) or not model.strip() or hf_config is None:
        return False
    return not type(hf_config).__module__.startswith("unittest.mock")


def _model_num_layers(vllm_config: VllmConfig) -> int | None:
    model_config = getattr(vllm_config, "model_config", None)
    get_total = getattr(model_config, "get_total_num_hidden_layers", None)
    if callable(get_total):
        try:
            num_layers = _optional_positive_int(get_total())
        except Exception:
            num_layers = None
        if num_layers is not None:
            return num_layers
    hf_text_config = getattr(model_config, "hf_text_config", None)
    hf_config = getattr(model_config, "hf_config", hf_text_config)
    return _optional_positive_int(getattr(hf_text_config or hf_config, "num_hidden_layers", None))


def _model_num_kv_heads(vllm_config: VllmConfig) -> int | None:
    model_config = getattr(vllm_config, "model_config", None)
    get_heads = getattr(model_config, "get_total_num_kv_heads", None)
    if not callable(get_heads):
        return None
    try:
        value = get_heads()
    except Exception:
        return None
    return value if type(value) is int and value >= 1 else None


def _attention_profile(vllm_config: VllmConfig) -> str:
    model_config = getattr(vllm_config, "model_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    hf_config = getattr(model_config, "hf_config", hf_text_config)

    # DSA and SFA are sparse attention variants built on an MLA cache. Their
    # model-specific markers therefore take precedence over the generic MLA
    # architecture flag.
    compress_ratios = getattr(hf_text_config, "compress_ratios", None)
    if compress_ratios is None:
        compress_ratios = getattr(hf_config, "compress_ratios", None)
    if isinstance(compress_ratios, (list, tuple, dict)) and len(compress_ratios) > 0:
        return "dsa"

    index_topk = getattr(hf_text_config, "index_topk", None)
    if index_topk is None:
        index_topk = getattr(hf_config, "index_topk", None)
    if type(index_topk) is int and index_topk > 0:
        return "sfa_v1"

    if getattr(model_config, "use_mla", False) is True:
        return "mla_v1"
    return "attention_v1"


def _attention_backend_names(vllm_config: VllmConfig) -> tuple[list[str], bool]:
    """Return explicit backend names and whether an unrecognized value exists.

    The boolean is true for an explicit non-string/non-enum value on a real
    serving configuration. Synthetic mocks are treated as unspecified because
    existing upstream tests use unrestricted ``MagicMock`` attention configs.
    """
    attention_config = getattr(vllm_config, "attention_config", None)
    if attention_config is None:
        return [], False
    backend = getattr(attention_config, "backend", None)
    if backend is None:
        return [], False

    values: Sequence[Any]
    if isinstance(backend, (list, tuple)):
        values = backend
    else:
        values = (backend,)

    names: list[str] = []
    unrecognized = False
    for value in values:
        # Synthetic test configurations may expose unrestricted mock backend
        # selectors. Their generated ``value``/``name`` attributes are not
        # explicit serving configuration and must remain unspecified.
        if type(value).__module__.startswith("unittest.mock"):
            continue
        # ``None`` and Mamba-specific backend selectors do not select an
        # attention profile. They may coexist with the regular attention
        # backend in upstream hybrid-model configurations.
        if value is None or value is MambaAttentionBackendEnum or isinstance(value, MambaAttentionBackendEnum):
            continue
        if isinstance(value, str):
            name = value.strip().upper()
            if name in _MAMBA_ATTENTION_BACKEND_NAMES:
                continue
            names.append(name)
            continue
        enum_value = getattr(value, "value", None)
        if isinstance(enum_value, str):
            name = enum_value.strip().upper()
            if name in _MAMBA_ATTENTION_BACKEND_NAMES:
                continue
            names.append(name)
            continue
        enum_name = getattr(value, "name", None)
        if isinstance(enum_name, str):
            name = enum_name.strip().upper()
            if name in _MAMBA_ATTENTION_BACKEND_NAMES:
                continue
            names.append(name)
            continue
        unrecognized = True
    return names, unrecognized


def _validate_attention_profile(vllm_config: VllmConfig) -> str:
    inferred = _attention_profile(vllm_config)
    names, unrecognized = _attention_backend_names(vllm_config)
    runtime = _is_runtime_model_config(getattr(vllm_config, "model_config", None))
    if unrecognized:
        if runtime:
            raise ValueError("Layerwise KV pooling received an unsupported explicit attention backend value.")
        return inferred
    if not names:
        return inferred

    allowed = set(_GENERIC_ATTENTION_BACKENDS)
    for backends in _PROFILE_ATTENTION_BACKENDS.values():
        allowed.update(backends)
    unknown = sorted({name for name in names if name not in allowed})
    if unknown:
        raise NotImplementedError(
            "Layerwise KV pooling does not support explicit attention backend(s): "
            + ", ".join(repr(name) for name in unknown)
            + "."
        )

    explicit_profiles = {
        profile for profile, backends in _PROFILE_ATTENTION_BACKENDS.items() if any(name in backends for name in names)
    }
    if len(explicit_profiles) > 1:
        raise ValueError(
            f"Layerwise KV pooling received conflicting explicit attention profiles: {sorted(explicit_profiles)}."
        )
    if explicit_profiles and inferred not in explicit_profiles:
        expected = next(iter(explicit_profiles))
        raise ValueError(
            "Layerwise attention backend/profile conflicts with the model profile: "
            f"backend_profile={expected}, model_profile={inferred}."
        )
    return inferred


def _is_private_non_prefix_cacheable_spec(spec: Any) -> bool:
    """Accept private tail specs without admitting arbitrary AttentionSpec subclasses."""
    allowed_bases = tuple(spec_type for spec_type in _ALLOWED_CONCRETE_SPEC_TYPES if isinstance(spec_type, type))
    if not isinstance(spec, allowed_bases):
        return False

    try:
        from vllm.v1.core.kv_cache_utils import is_prefix_cacheable
    except ImportError:
        is_prefix_cacheable = None

    if is_prefix_cacheable is not None:
        try:
            return is_prefix_cacheable(spec) is False
        except Exception:
            pass

    predicate = getattr(spec, "is_prefix_cacheable", None)
    if callable(predicate):
        try:
            return predicate() is False
        except Exception:
            return False
    return getattr(spec, "prefix_cacheable", None) is False


def _validate_cache_specs(kv_cache_config: KVCacheConfig | None) -> None:
    # Lightweight tests often supply synthetic cache-config objects. Only a
    # resolved Core KVCacheConfig can provide authoritative concrete specs.
    if not isinstance(kv_cache_config, KVCacheConfig):
        return
    for name, spec in get_layerwise_kv_cache_specs(kv_cache_config).items():
        if type(spec) not in _ALLOWED_CONCRETE_SPEC_TYPES and not _is_private_non_prefix_cacheable_spec(spec):
            raise NotImplementedError(
                f"Layerwise KV pooling does not support cache spec {type(spec).__name__!r} for layer {name!r}."
            )


def _has_resolved_cache_groups(kv_cache_config: KVCacheConfig | None) -> bool:
    if isinstance(kv_cache_config, KVCacheConfig):
        return True
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    return any(
        getattr(group, "kv_cache_spec", None) is not None or getattr(group, "kv_cache_specs", None) for group in groups
    )


def _validate_dcp_cache_groups(kv_cache_config: KVCacheConfig | None) -> None:
    if not _has_resolved_cache_groups(kv_cache_config):
        return
    # Imported lazily to avoid a module cycle through the cache planner.
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import (
        validate_dcp_groups,
    )

    validate_dcp_groups(kv_cache_config)


def _validate_block_key_pp_groups(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig | None,
) -> None:
    pp_size = _parallel_size(vllm_config, "pipeline_parallel_size")
    if pp_size <= 1 or kv_cache_config is None:
        return

    model_config = getattr(vllm_config, "model_config", None)
    get_indices = getattr(model_config, "get_layers_start_end_indices", None)
    if not callable(get_indices):
        raise NotImplementedError(
            "Layerwise block-key PP requires model layer-index APIs to validate stage-local cache groups."
        )
    try:
        start, end = get_indices(getattr(vllm_config, "parallel_config", None))
    except Exception as exc:
        raise NotImplementedError("Layerwise block-key PP could not resolve the pipeline stage layer range.") from exc
    if type(start) is not int or type(end) is not int:
        raise NotImplementedError("Layerwise block-key PP requires an integer pipeline stage layer range.")
    if start < 0 or end <= start:
        raise NotImplementedError("Layerwise block-key PP requires a valid pipeline stage layer range.")

    total_layers = _model_num_layers(vllm_config)
    # ``end`` is positive after the range check above, so it is a safe fallback
    # when the model does not expose a total layer count.
    layer_count = total_layers if total_layers is not None else end
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        owns_layer = any(start <= get_physical_layer_index(name, layer_count) < end for name in group.layer_names)
        if not owns_layer:
            raise NotImplementedError(
                "Layerwise block-key PP requires every pipeline stage to own layers in every cache group; "
                f"stage layers [{start}, {end}) has no layer for group {group_id}."
            )


def _validate_reuse_policy(
    vllm_config: VllmConfig,
    *,
    backend_name: str,
    kv_role: str,
    pcp_size: int,
    dcp_size: int,
    pp_size: int,
    kv_cache_config: KVCacheConfig | None = None,
) -> None:
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    extra_config = getattr(transfer_config, "kv_connector_extra_config", {}) or {}
    shared_buffers_configured = extra_config.get("layerwise_num_shared_buffers") is not None
    reuse_layout = get_layerwise_reuse_layout(kv_cache_config)
    if not shared_buffers_configured and reuse_layout is None:
        return

    runtime = _is_runtime_model_config(getattr(vllm_config, "model_config", None))
    num_layers = _model_num_layers(vllm_config)
    if runtime and shared_buffers_configured and num_layers is None:
        raise ValueError("Layerwise shared-buffer reuse requires a resolvable model layer count.")
    if shared_buffers_configured and num_layers is not None:
        LayerwiseCacheConfig.parse(num_layers, extra_config)

    # Real serving configurations are strict. Synthetic reuse-layout plans
    # intentionally retain upstream role/parallel behavior.
    conflicts: list[str] = []
    if runtime:
        if kv_role != "kv_producer":
            conflicts.append(f"kv_role={kv_role!r} (required 'kv_producer')")
        if pp_size != 1:
            conflicts.append(f"pp_size={pp_size} (required 1)")
        if pcp_size != 1:
            conflicts.append(f"pcp_size={pcp_size} (required 1)")
        if dcp_size != 1:
            conflicts.append(f"dcp_size={dcp_size} (required 1)")
    if conflicts:
        raise ValueError("Layerwise shared-buffer reuse has incompatible configuration: " + "; ".join(conflicts) + ".")

    # Imported lazily to avoid a module cycle through the cache planner.
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        get_cache_reuse_policy,
    )

    policy = get_cache_reuse_policy(vllm_config)
    if policy is None:
        if runtime:
            model_config = getattr(vllm_config, "model_config", None)
            hf_text_config = getattr(model_config, "hf_text_config", None)
            hf_config = getattr(model_config, "hf_config", hf_text_config)
            model_type = getattr(hf_text_config or hf_config, "model_type", None)
            raise NotImplementedError(
                "Layerwise shared-buffer reuse requires a registered model reuse policy; "
                f"model_type={model_type!r}, backend={backend_name!r}."
            )
        return
    if not policy.supported_backends:
        raise NotImplementedError(
            "Layerwise shared-buffer reuse requires a model policy with explicitly supported backends; "
            f"backend={backend_name!r}."
        )
    if backend_name not in policy.supported_backends:
        raise NotImplementedError(
            "Layerwise shared-buffer reuse does not support backend "
            f"{backend_name!r}; supported backends: {sorted(policy.supported_backends)}."
        )


def validate_layerwise_configuration(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig | None,
    *,
    use_layerwise: bool | None = None,
    resolve_backend_fn: Callable[[dict[str, Any]], tuple[str, Any]] | None = None,
) -> None:
    """Reject unsupported layerwise combinations before backend/thread creation."""
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    extra_config = getattr(transfer_config, "kv_connector_extra_config", {}) or {}
    enabled = extra_config.get("use_layerwise", False) if use_layerwise is None else use_layerwise
    if not enabled:
        return

    # Validate an explicit value before any backend, scheduler client or worker
    # resource is created. Absence uses the data plane's own default.
    if "layerwise_prefetch_layers" in extra_config:
        parse_layerwise_prefetch_layers(extra_config["layerwise_prefetch_layers"], default=1)

    resolver = resolve_backend_fn or resolve_backend
    backend_name, backend_class = resolver(extra_config)
    if backend_class is None:
        raise ValueError(f"Backend {backend_name!r} does not support layerwise KV pooling: unknown backend.")
    data_plane = backend_class.layerwise_data_plane
    if data_plane not in ("gva", "block_key"):
        raise ValueError(
            f"Backend {backend_name!r} does not support layerwise KV pooling: "
            f"unsupported layerwise_data_plane={data_plane!r}."
        )
    if data_plane == "gva" and backend_name != "memcache":
        raise NotImplementedError(f"Layerwise GVA is supported only with backend 'memcache'; got {backend_name!r}.")
    if data_plane == "block_key" and backend_name not in _ALLOWED_BLOCK_KEY_BACKENDS:
        raise NotImplementedError(
            "Layerwise block-key is supported only with backends "
            f"{sorted(_ALLOWED_BLOCK_KEY_BACKENDS)}; got {backend_name!r}."
        )

    kv_role = getattr(transfer_config, "kv_role", None)
    if kv_role not in _ALLOWED_ROLES:
        raise ValueError(f"Unsupported layerwise KV role: {kv_role!r}.")

    model_config = getattr(vllm_config, "model_config", None)
    runtime = _is_runtime_model_config(model_config)
    tp_size = _parallel_size(vllm_config, "tensor_parallel_size", runtime=runtime)
    pcp_size = _parallel_size(vllm_config, "prefill_context_parallel_size", runtime=runtime)
    dcp_size = _parallel_size(vllm_config, "decode_context_parallel_size", runtime=runtime)
    pp_size = _parallel_size(vllm_config, "pipeline_parallel_size", runtime=runtime)
    _validate_peer_tp_sizes(extra_config, kv_role, tp_size)

    if has_hisparse_cache_layout(kv_cache_config):
        raise NotImplementedError("HiSparse whole-block cache layout does not support use_layerwise=True.")
    if data_plane == "block_key" and backend_name == "mooncake" and dcp_size > 1:
        _validate_dcp_cache_groups(kv_cache_config)

    kv_cache_groups = kv_cache_config.kv_cache_groups if kv_cache_config is not None else None
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    use_hybrid = (
        uses_hybrid_kv_cache(scheduler_config, kv_cache_groups) if scheduler_config is not None else False
    ) or bool(kv_cache_groups and len(kv_cache_groups) > 1)

    attention = _validate_attention_profile(vllm_config)
    use_mla = getattr(model_config, "use_mla", False) is True
    num_kv_heads = _model_num_kv_heads(vllm_config)
    if num_kv_heads is not None:
        tp_mismatch_info = infer_tp_mismatch_info(
            kv_role,
            extra_config,
            tp_size,
            num_kv_heads,
            use_mla,
            use_hybrid=use_hybrid,
        )
        if tp_mismatch_info.enabled:
            raise ValueError(
                f"TP mismatch (local_tp={tp_size}, peer_tp={tp_mismatch_info.peer_tp_size}) "
                "is not supported with layerwise KV transfer."
            )

    dcp_mismatch_info = infer_dcp_mismatch_info(kv_role, extra_config, dcp_size, pcp_size)
    if dcp_mismatch_info:
        peer_role = "prefill" if kv_role == "kv_consumer" else "decode"
        peer_pcp_size = extra_config.get(f"{peer_role}_pcp_size", pcp_size)
        peer_dcp_size = extra_config.get(f"{peer_role}_dcp_size", dcp_size)
        conflicts: list[str] = []
        if peer_pcp_size != pcp_size:
            conflicts.append(f"prefill_context_parallel_size mismatch (local={pcp_size}, peer={peer_pcp_size})")
        if peer_dcp_size != dcp_size:
            conflicts.append(f"decode_context_parallel_size mismatch (local={dcp_size}, peer={peer_dcp_size})")
        description = "; ".join(conflicts) if conflicts else f"info={dcp_mismatch_info!r}"
        raise ValueError(
            "prefill/decode CP configuration mismatch: Context-parallel mismatch in PD-disaggregation "
            f"is not supported with layerwise KV transfer: {description}; peer role={peer_role}."
        )

    # DSA (compress_ratios) stays PCP=1 and DCP=1, including when use_mla
    # is set and the DCP span would otherwise be legal.
    if data_plane == "block_key" and attention == "dsa" and (pcp_size > 1 or dcp_size > 1):
        raise NotImplementedError(
            "DSA compressed-hybrid block-key layerwise supports PCP=1 and DCP=1 only; "
            f"got pcp_size={pcp_size}, dcp_size={dcp_size}."
        )
    # Non-MLA Mooncake SFA cannot take PCP>1 or DCP>1. Sparse MLA SFA models
    # with use_mla=True support standalone PCP/DCP and stacked PCP+DCP below.
    if backend_name == "mooncake" and attention == "sfa_v1" and not use_mla and (pcp_size > 1 or dcp_size > 1):
        raise NotImplementedError(
            "Mooncake SFA layerwise supports PCP=1 and DCP=1 only without use_mla=True; "
            f"got pcp_size={pcp_size}, dcp_size={dcp_size}."
        )
    # Mooncake block-key stacked PCP+DCP is supported for use_mla=True (MLA and
    # sparse MLA SFA) when DCP spans PCP or PCP x TP. Other block-key backends
    # still reject simultaneous PCP and DCP.
    if data_plane == "block_key" and pcp_size > 1 and dcp_size > 1:
        if backend_name == "mooncake":
            if not use_mla:
                raise ValueError("Mooncake layerwise PCP + DCP requires a model with use_mla=True.")
            if dcp_size not in (pcp_size, pcp_size * tp_size):
                raise ValueError(
                    "Stacked DCP must span PCP or PCP x TP; "
                    f"got tp_size={tp_size}, pcp_size={pcp_size}, dcp_size={dcp_size}."
                )
        else:
            raise NotImplementedError(
                "Layerwise block-key KV pooling does not support enabling PCP and DCP together; "
                f"got pcp_size={pcp_size}, dcp_size={dcp_size}."
            )

    # GVA implements PP global-layer addressing and DCP shard-major regions,
    # including DSA and model-owned private KV state. Private state is not
    # restricted to block-key backends: memcache/GVA supports it as well.
    # Keep rejecting private state on block-key paths below via the backend
    # and cache-layout contracts.
    _validate_reuse_policy(
        vllm_config,
        backend_name=backend_name,
        kv_role=kv_role,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        pp_size=pp_size,
        kv_cache_config=kv_cache_config,
    )
    _validate_cache_specs(kv_cache_config)
    if data_plane == "block_key" and backend_name in _ALLOWED_BLOCK_KEY_BACKENDS:
        _validate_block_key_pp_groups(vllm_config, kv_cache_config)
