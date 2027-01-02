# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Programmatic post-routing low-batch MoE hook for ``AscendRoutedExperts``.

Attaches an optional ``LowBatchMoEBackend`` strictly downstream of
``AscendRoutedExperts._select_experts()`` by wrapping ``apply_routed_experts()``:

- Router Replay (R3) capture in ``router.capture_fn`` remains untouched so
  recorded ``topk_ids`` match native execution bit-for-bit.
- Bulk decode and prefill calls (``M > backend.max_supported_tokens``) as well
  as any unsupported runtime mode (non-AllGather / uncoordinated multi-rank
  ``EP > 1`` / ``DP > 1`` / ``PCP > 1`` communication such as ``AllToAll``,
  ``MC2``, or ``FusedMC2``, LoRA, EPLB, ``mix_placement``,
  ``return_with_event``, ``apply_router_weight_on_input``, ``post_gemm2_hook``,
  ``global_redundant_expert_num``, split weight lists, non-ND NPU storage, or
  extra keyword arguments such as ``mega_gate`` or ``pertoken_scale``) fail
  closed to the native ``apply_routed_experts`` path.
- Supports deferred weight preparation for ``load_format="dummy"`` / ``meta``
  initialization and staged atomic weight refreshes after online RL weight sync.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Protocol, TypeGuard, runtime_checkable

_ASCEND_HOOK_MARKER = "_ascend_routed_experts_low_batch_hook"
_ACL_FORMAT_ND = 2
_SUPPORTED_NATIVE_KWARGS = frozenset({"pertoken_scale", "mc2_mask", "mega_gate", "prequantized_mx", "image_token_mask"})


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_quant_scheme(quant_type: Any) -> str:
    """Normalize string, Enum (including int-valued ``QuantType``), or value-holder quant tags."""
    if isinstance(quant_type, Enum):
        return str(quant_type.value if isinstance(quant_type.value, str) else quant_type.name).lower()
    val = getattr(quant_type, "value", quant_type)
    if isinstance(val, Enum):
        return str(val.value if isinstance(val.value, str) else val.name).lower()
    return str(val).lower()


def _extract_3d_int_shape(tensor: Any) -> tuple[int, int, int] | None:
    """Return a validated 3D strict-int shape tuple, or ``None`` if non-sequence/symbolic/bool."""
    shape = getattr(tensor, "shape", None)
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        return None
    d0, d1, d2 = shape
    if not (_is_strict_int(d0) and _is_strict_int(d1) and _is_strict_int(d2)):
        return None
    return (d0, d1, d2)


@dataclass(frozen=True)
class MoELayerGeometry:
    """Shape and precision descriptor for a routed MoE layer."""

    layer_name: str
    num_local_experts: int
    ep_start: int
    ep_end: int
    k1: int
    n1: int
    k2: int
    n2: int
    top_k: int
    weight_dtype: str = "bfloat16"
    activation_dtype: str = "bfloat16"
    quant_scheme: str = "none"
    weight_layout: str = "auto"

    def __post_init__(self) -> None:
        if not _is_strict_int(self.num_local_experts) or self.num_local_experts < 1:
            raise ValueError(f"num_local_experts must be >= 1, got {self.num_local_experts!r}")
        if not _is_strict_int(self.ep_start) or self.ep_start < 0:
            raise ValueError(f"ep_start must be >= 0, got {self.ep_start!r}")
        if not _is_strict_int(self.ep_end) or (self.ep_end - self.ep_start) != self.num_local_experts:
            raise ValueError(
                f"EP range [{self.ep_start}, {self.ep_end}) length != num_local_experts ({self.num_local_experts})"
            )
        for name, val in (
            ("k1", self.k1),
            ("n1", self.n1),
            ("k2", self.k2),
            ("n2", self.n2),
            ("top_k", self.top_k),
        ):
            if not _is_strict_int(val) or val < 1:
                raise ValueError(f"{name} must be >= 1, got {val!r}")
        if self.weight_layout not in ("auto", "enk", "ekn"):
            raise ValueError(f"weight_layout must be 'auto', 'enk', or 'ekn', got {self.weight_layout!r}")


@runtime_checkable
class LowBatchMoEBackend(Protocol):
    """Protocol for specialized low-batch (``1 <= M <= max_supported_tokens``) MoE backends."""

    @property
    def name(self) -> str: ...

    @property
    def max_supported_tokens(self) -> int: ...

    def supports_layer(self, geom: MoELayerGeometry) -> bool: ...

    def prepare_layer_weights(self, layer_module: Any, geom: MoELayerGeometry) -> Any: ...

    def forward(
        self,
        hidden_states: Any,
        topk_ids: Any,
        topk_weights: Any,
        prepared_weights: Any,
        *,
        out: Any = None,
    ) -> Any: ...


@dataclass
class LowBatchMoEHookStats:
    """Per-hook execution counters for observability and testing."""

    backend_hits: int = 0
    native_fallbacks: int = 0
    refit_repacks: int = 0
    hits_by_m: dict[int, int] = field(default_factory=dict)
    r3_captured_calls: int = 0


def _finalize_out_contract(result: Any, out: Any) -> Any:
    """Copy ``result`` into ``out`` when the caller supplied a static output buffer."""
    if out is None or result is out:
        return result
    copy_fn = getattr(out, "copy_", None)
    if callable(copy_fn):
        copy_fn(result)
        return out
    raise RuntimeError(
        "LowBatchMoEBackend returned a new object when caller supplied `out=`, and `out` does not support `.copy_()`."
    )


def _is_npu_non_nd_tensor(tensor: Any) -> bool:
    """Return True when ``tensor`` resides on NPU and cannot be verified as ND storage."""
    dev = getattr(tensor, "device", None)
    if getattr(dev, "type", None) != "npu":
        return False
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(tensor)) != _ACL_FORMAT_ND
    except Exception:
        # Fail closed when NPU storage format cannot be verified as ND.
        return True


def _module_weights_ready_for_low_batch(module: Any) -> bool:
    """Verify layer weights exist, are materialized (non-meta), non-split, and ND on NPU."""
    if getattr(module, "w13_weight_list", None) is not None or getattr(module, "w2_weight_list", None) is not None:
        return False
    w13 = getattr(module, "w13_weight", None)
    w2 = getattr(module, "w2_weight", None)
    if w13 is None or w2 is None:
        return False
    if bool(getattr(w13, "is_meta", False)) or bool(getattr(w2, "is_meta", False)):
        return False
    return not (_is_npu_non_nd_tensor(w13) or _is_npu_non_nd_tensor(w2))


def _resolve_materialized_geometry(module: Any, base_geom: MoELayerGeometry) -> MoELayerGeometry | None:
    """Re-verify materialized weight shapes, layout, dtype, and quant metadata before packing.

    Handles post-discovery layout transitions such as unquantized ``process_weights_after_loading()``
    transposing meta-discovered ENK weights to EKN while keeping ND storage. Returns ``None``
    (fail-closed) when materialized tensors are missing, meta, split, non-ND, shape-mismatched,
    or contradict an explicit ``module.weight_layout``.
    """
    if not _module_weights_ready_for_low_batch(module):
        return None
    w13 = getattr(module, "w13_weight", None)
    w2 = getattr(module, "w2_weight", None)
    w13_shape = _extract_3d_int_shape(w13)
    w2_shape = _extract_3d_int_shape(w2)
    if w13_shape is None or w2_shape is None:
        return None
    if w13_shape[0] != base_geom.num_local_experts or w2_shape[0] != base_geom.num_local_experts:
        return None

    is_enk = w13_shape[1:] == (base_geom.n1, base_geom.k1) and w2_shape[1:] == (base_geom.n2, base_geom.k2)
    is_ekn = w13_shape[1:] == (base_geom.k1, base_geom.n1) and w2_shape[1:] == (base_geom.k2, base_geom.n2)
    if not is_enk and not is_ekn:
        return None

    raw_layout = getattr(module, "weight_layout", None)
    if raw_layout is not None:
        if raw_layout not in ("enk", "ekn", "auto"):
            return None
        if (raw_layout == "enk" and not is_enk) or (raw_layout == "ekn" and not is_ekn):
            return None

    if is_enk and not is_ekn:
        resolved_layout = "enk"
    elif is_ekn and not is_enk:
        resolved_layout = "ekn"
    elif raw_layout in ("enk", "ekn"):
        resolved_layout = raw_layout
    else:
        resolved_layout = base_geom.weight_layout

    w13_dtype_raw = getattr(w13, "dtype", None)
    w2_dtype_raw = getattr(w2, "dtype", None)
    if w13_dtype_raw is not None and w2_dtype_raw is not None and w13_dtype_raw != w2_dtype_raw:
        return None
    raw_dtype = w13_dtype_raw if w13_dtype_raw is not None else w2_dtype_raw
    w_dtype = str(raw_dtype).replace("torch.", "") if raw_dtype is not None else base_geom.weight_dtype

    quant_type = getattr(module, "quant_type", None)
    quant_scheme = _normalize_quant_scheme(quant_type) if quant_type is not None else base_geom.quant_scheme

    if (
        resolved_layout == base_geom.weight_layout
        and w_dtype == base_geom.weight_dtype
        and quant_scheme == base_geom.quant_scheme
    ):
        return base_geom
    return replace(
        base_geom,
        weight_layout=resolved_layout,
        weight_dtype=w_dtype,
        quant_scheme=quant_scheme,
    )


@dataclass(frozen=True)
class _StagedLowBatchWeights:
    """Internal atomic staging container pairing packed weights with their verified geometry."""

    prepared_weights: Any
    geom: MoELayerGeometry


def _find_expert_map(module: Any) -> Any:
    """Locate the global-to-local expert map attached to ``module``, if any."""
    mgr = getattr(module, "expert_map_manager", None)
    emap = getattr(mgr, "expert_map", None) if mgr is not None else None
    for attr in ("ascend_expert_map", "expert_map", "_expert_map"):
        if emap is None:
            emap = getattr(module, attr, None)
    return emap


def _extract_contiguous_ep_range(module: Any, num_local_experts: int) -> tuple[int, int] | None:
    """Resolve contiguous ``[ep_start, ep_end)`` expert placement, rejecting masks and EPLB remaps."""
    explicit_start = getattr(module, "ep_start", None)
    explicit_end = getattr(module, "ep_end", None)
    if _is_strict_int(explicit_start) and _is_strict_int(explicit_end):
        if explicit_start >= 0 and (explicit_end - explicit_start) == num_local_experts:
            return explicit_start, explicit_end
        return None

    emap = _find_expert_map(module)

    if emap is not None:
        emap_dtype = str(getattr(emap, "dtype", "")).lower()
        if "bool" in emap_dtype:
            return None
        vals = emap.detach().cpu().tolist() if hasattr(emap, "detach") else list(emap)
        if any(not _is_strict_int(v) for v in vals):
            return None
        local_pairs = [(glob_id, loc_id) for glob_id, loc_id in enumerate(vals) if loc_id >= 0]
        if len(local_pairs) != num_local_experts:
            return None
        local_pairs.sort(key=lambda pair: pair[1])
        start = local_pairs[0][0]
        for expected_loc, (glob_id, loc_id) in enumerate(local_pairs):
            if loc_id != expected_loc or glob_id != start + expected_loc:
                return None
        return start, start + num_local_experts

    moe_cfg = getattr(module, "moe_config", None)
    ep_rank = getattr(moe_cfg, "ep_rank", getattr(module, "ep_rank", 0))
    if _is_strict_int(ep_rank) and ep_rank >= 0:
        start = ep_rank * num_local_experts
        return start, start + num_local_experts
    return None


def infer_ascend_moe_geometry(layer_name: str, module: Any) -> MoELayerGeometry | None:
    """Inspect an ``AscendRoutedExperts`` module and return its ``MoELayerGeometry``.

    Returns ``None`` if required dimensions are missing or if the layer uses split
    weight lists, non-gated activations, non-contiguous EP placement, or non-ND NPU
    weight storage.
    """
    if not callable(getattr(module, "apply_routed_experts", None)):
        return None
    if getattr(module, "w13_weight_list", None) is not None or getattr(module, "w2_weight_list", None) is not None:
        return None

    moe_cfg = getattr(module, "moe_config", None)
    num_local = getattr(module, "local_num_experts", None)
    hidden_size = getattr(module, "hidden_size", None)
    inter_size = getattr(module, "intermediate_size_per_partition", None)
    top_k = getattr(module, "top_k", None)

    if moe_cfg is not None:
        if top_k is None:
            top_k = getattr(moe_cfg, "top_k", None)
        if num_local is None:
            num_local = getattr(moe_cfg, "num_local_experts", None)
        if hidden_size is None:
            hidden_size = getattr(moe_cfg, "hidden_size", None)
        if inter_size is None:
            inter_size = getattr(moe_cfg, "intermediate_size_per_partition", None)

    w13 = getattr(module, "w13_weight", None)
    w2 = getattr(module, "w2_weight", None)
    if num_local is None and w13 is not None and hasattr(w13, "shape") and len(w13.shape) == 3:
        num_local = int(w13.shape[0])

    if (
        not _is_strict_int(num_local)
        or num_local < 1
        or not _is_strict_int(hidden_size)
        or hidden_size < 1
        or not _is_strict_int(inter_size)
        or inter_size < 1
        or not _is_strict_int(top_k)
        or top_k < 1
    ):
        return None

    mod_act_mul = getattr(module, "is_act_and_mul", None)
    cfg_act_mul = getattr(moe_cfg, "is_act_and_mul", None) if moe_cfg is not None else None
    is_act_and_mul = mod_act_mul if mod_act_mul is not None else (cfg_act_mul if cfg_act_mul is not None else True)
    if not bool(is_act_and_mul):
        return None

    if (w13 is not None and _is_npu_non_nd_tensor(w13)) or (w2 is not None and _is_npu_non_nd_tensor(w2)):
        return None

    ep_range = _extract_contiguous_ep_range(module, int(num_local))
    if ep_range is None:
        return None
    ep_start, ep_end = ep_range

    k1 = int(hidden_size)
    k2 = int(inter_size)
    n1 = 2 * k2
    n2 = int(hidden_size)

    raw_layout = getattr(module, "weight_layout", None)
    if raw_layout is not None and raw_layout not in ("enk", "ekn", "auto"):
        return None
    layout = raw_layout if raw_layout is not None else "auto"
    if layout == "auto":
        w13_s = _extract_3d_int_shape(w13)
        w2_s = _extract_3d_int_shape(w2)
        if w13_s is not None and w2_s is not None:
            is_enk = w13_s[1:] == (n1, k1) and w2_s[1:] == (n2, k2)
            is_ekn = w13_s[1:] == (k1, n1) and w2_s[1:] == (k2, n2)
            if is_enk and not is_ekn:
                layout = "enk"
            elif is_ekn and not is_enk:
                layout = "ekn"

    w_dtype = str(getattr(w13, "dtype", getattr(module, "params_dtype", "bfloat16"))).replace("torch.", "")
    quant_type = getattr(module, "quant_type", None)
    quant_scheme = _normalize_quant_scheme(quant_type) if quant_type is not None else "none"

    return MoELayerGeometry(
        layer_name=layer_name,
        num_local_experts=int(num_local),
        ep_start=ep_start,
        ep_end=ep_end,
        k1=k1,
        n1=n1,
        k2=k2,
        n2=n2,
        top_k=int(top_k),
        weight_dtype=w_dtype,
        activation_dtype=str(getattr(module, "params_dtype", "bfloat16")).replace("torch.", ""),
        quant_scheme=quant_scheme,
        weight_layout=layout,
    )


def discover_ascend_routed_experts(model: Any) -> list[tuple[str, Any, MoELayerGeometry]]:
    """Walk ``model.named_modules()`` and return all hookable routed MoE layers."""
    found: list[tuple[str, Any, MoELayerGeometry]] = []
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return found
    for name, mod in named_modules():
        if not callable(getattr(mod, "apply_routed_experts", None)):
            continue
        geom = infer_ascend_moe_geometry(name, mod)
        if geom is not None:
            found.append((name, mod, geom))
    return found


def _build_fused_experts_result(routed_out: Any) -> Any:
    from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

    return FusedExpertsResult(routed_out=routed_out)


class AscendRoutedExpertsHookHandle:
    """Lifecycle handle for a hooked ``AscendRoutedExperts.apply_routed_experts`` method."""

    def __init__(
        self,
        module: Any,
        geom: MoELayerGeometry,
        backend: LowBatchMoEBackend,
        orig_apply_fn: Callable[..., Any],
        stats: LowBatchMoEHookStats,
    ) -> None:
        self.module = module
        self.geom = geom
        self.backend = backend
        self._orig_apply_fn = orig_apply_fn
        self._wrapped_fn: Callable[..., Any] | None = None
        self.stats = stats
        self.prepared_weights: Any = None
        self.enabled: bool = True

    def clear_prepared_weights(self) -> None:
        """Fail-closed reset: clear prepared weights so calls route to native MoE."""
        self.prepared_weights = None

    def stage_weights(self) -> Any:
        """Prepare backend weights without mutating active state (for atomic multi-layer refit)."""
        effective_geom = _resolve_materialized_geometry(self.module, self.geom)
        if effective_geom is None or not self.backend.supports_layer(effective_geom):
            return None
        prepared = self.backend.prepare_layer_weights(self.module, effective_geom)
        if prepared is None:
            return None
        return _StagedLowBatchWeights(prepared_weights=prepared, geom=effective_geom)

    def commit_staged_weights(self, staged: Any) -> bool:
        """Commit previously staged weights (and verified geometry) into active low-batch dispatch."""
        if isinstance(staged, _StagedLowBatchWeights):
            self.geom = staged.geom
            self.prepared_weights = staged.prepared_weights
            self.stats.refit_repacks += 1
            return True
        self.prepared_weights = staged
        if staged is not None:
            self.stats.refit_repacks += 1
            return True
        return False

    def refresh_weights(self) -> bool:
        """Stage and commit backend weights after model load or online weight sync."""
        return self.commit_staged_weights(self.stage_weights())

    def uninstall(self) -> None:
        """Restore the original ``apply_routed_experts`` method if not externally replaced."""
        if not self.enabled and self._wrapped_fn is None:
            return
        current = getattr(self.module, "apply_routed_experts", None)
        if self._wrapped_fn is not None and current is not self._wrapped_fn:
            raise RuntimeError(
                f"Cannot uninstall hook on {self.geom.layer_name!r}: `apply_routed_experts` was replaced externally."
            )
        self.module.apply_routed_experts = self._orig_apply_fn
        self._wrapped_fn = None
        self.prepared_weights = None
        self.enabled = False


def _read_optional_int_attr(module: Any, moe_cfg: Any, attr: str, *, min_value: int) -> tuple[bool, int | None]:
    """Read and cross-check an optional strict-int attribute on ``moe_cfg`` and ``module``."""
    cfg_val = getattr(moe_cfg, attr, None) if moe_cfg is not None else None
    mod_val = getattr(module, attr, None)
    if cfg_val is not None and (not _is_strict_int(cfg_val) or cfg_val < min_value):
        return False, None
    if mod_val is not None and (not _is_strict_int(mod_val) or mod_val < min_value):
        return False, None
    if cfg_val is not None and mod_val is not None and cfg_val != mod_val:
        return False, None
    return True, cfg_val if cfg_val is not None else mod_val


def _extract_parallel_topology(
    routed_experts_module: Any,
    handle: AscendRoutedExpertsHookHandle,
) -> tuple[bool, bool]:
    """Inspect EP/DP/PCP/SP topology on host metadata (zero D2H sync).

    Returns ``(valid, is_single_rank_no_ep_dp)``. When ``is_single_rank_no_ep_dp`` is
    ``False``, low-batch dispatch is permitted only when an active ``AllGatherCommImpl``
    context with ``MoECommType.ALLGATHER`` is verified (so ``prepare()`` already gathered
    identical global tokens across ranks and ``finalize()`` performs cross-rank reduction
    without collectives inside ``apply_routed_experts()``).
    """
    moe_cfg = getattr(routed_experts_module, "moe_config", None)

    ok_ep, ep_size = _read_optional_int_attr(routed_experts_module, moe_cfg, "ep_size", min_value=1)
    ok_dp, dp_size = _read_optional_int_attr(routed_experts_module, moe_cfg, "dp_size", min_value=1)
    ok_pcp, pcp_size = _read_optional_int_attr(routed_experts_module, moe_cfg, "pcp_size", min_value=1)
    ok_sp, sp_size = _read_optional_int_attr(routed_experts_module, moe_cfg, "sp_size", min_value=1)
    ok_epr, ep_rank = _read_optional_int_attr(routed_experts_module, moe_cfg, "ep_rank", min_value=0)
    ok_dpr, dp_rank = _read_optional_int_attr(routed_experts_module, moe_cfg, "dp_rank", min_value=0)
    ok_pcpr, pcp_rank = _read_optional_int_attr(routed_experts_module, moe_cfg, "pcp_rank", min_value=0)
    if not (ok_ep and ok_dp and ok_pcp and ok_sp and ok_epr and ok_dpr and ok_pcpr):
        return False, False

    multi_rank_group = False
    if moe_cfg is not None:
        for grp_attr in ("ep_group", "dp_group", "pcp_group", "mc2_group"):
            grp = getattr(moe_cfg, grp_attr, None)
            ws = getattr(grp, "world_size", None) if grp is not None else None
            if ws is not None:
                if not _is_strict_int(ws) or ws < 1:
                    return False, False
                if ws > 1:
                    multi_rank_group = True

    use_ep = bool(getattr(moe_cfg, "use_ep", False) if moe_cfg is not None else False) or bool(
        getattr(routed_experts_module, "use_ep", False)
    )
    is_sp = bool(getattr(moe_cfg, "is_sequence_parallel", False) if moe_cfg is not None else False) or bool(
        getattr(routed_experts_module, "is_sequence_parallel", False)
    )

    has_sharded_ep = handle.geom.ep_start > 0
    cfg_global = getattr(moe_cfg, "num_experts", None) if moe_cfg is not None else None
    mod_global = getattr(routed_experts_module, "global_num_experts", None)
    if cfg_global is not None and (not _is_strict_int(cfg_global) or cfg_global < handle.geom.num_local_experts):
        return False, False
    if mod_global is not None and (not _is_strict_int(mod_global) or mod_global < handle.geom.num_local_experts):
        return False, False
    if cfg_global is not None and mod_global is not None and cfg_global != mod_global:
        return False, False
    num_global = cfg_global if cfg_global is not None else mod_global
    if num_global is not None and num_global > handle.geom.num_local_experts:
        has_sharded_ep = True

    emap = _find_expert_map(routed_experts_module)
    if emap is not None:
        if "bool" in str(getattr(emap, "dtype", "")).lower():
            return False, False
        emap_shape = getattr(emap, "shape", None)
        if emap_shape is not None:
            if len(emap_shape) != 1 or not _is_strict_int(emap_shape[0]):
                return False, False
            emap_len = int(emap_shape[0])
        elif hasattr(emap, "__len__"):
            emap_len = len(emap)
        else:
            return False, False
        if emap_len < handle.geom.num_local_experts:
            return False, False
        if emap_len > handle.geom.num_local_experts:
            has_sharded_ep = True

    is_single_rank_no_ep_dp = (
        ep_size in (None, 1)
        and dp_size in (None, 1)
        and pcp_size in (None, 1)
        and sp_size in (None, 1)
        and ep_rank in (None, 0)
        and dp_rank in (None, 0)
        and pcp_rank in (None, 0)
        and not multi_rank_group
        and not use_ep
        and not is_sp
        and not has_sharded_ep
    )
    return True, is_single_rank_no_ep_dp


def _is_allgather_comm_method(comm_method: Any) -> bool:
    try:
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
    except Exception:
        return False
    return isinstance(comm_method, AllGatherCommImpl)


def _is_allgather_comm_type(comm_type: Any) -> bool:
    try:
        from vllm_ascend.ascend_forward_context import MoECommType
    except Exception:
        return False
    return comm_type is MoECommType.ALLGATHER


def _get_active_moe_comm_state(
    routed_experts_module: Any,
    handle: AscendRoutedExpertsHookHandle,
) -> tuple[bool, bool, Any, Any, Any]:
    """Return ``(ok, has_active_ctx, ctx_comm, module_comm, comm_type)`` from Ascend forward context."""
    module_comm = getattr(routed_experts_module, "moe_comm_method", None)
    try:
        from vllm.forward_context import is_forward_context_available
    except ModuleNotFoundError:
        return True, False, None, module_comm, None
    except Exception:
        return False, False, None, None, None

    try:
        if not is_forward_context_available():
            return True, False, None, module_comm, None
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, get_moe_comm_type_for_layer

        ctx_comm = _EXTRA_CTX.moe_comm_method
        routes = getattr(_EXTRA_CTX, "draft_moe_comm_types", None)
        candidates: list[str] = []
        for cand in (getattr(routed_experts_module, "layer_name", None), handle.geom.layer_name):
            if isinstance(cand, str) and cand and cand not in candidates:
                candidates.append(cand)
        if routes:
            matched = [routes[name] for name in candidates if name in routes]
            if matched:
                if any(m is None for m in matched) or len(set(matched)) > 1:
                    return False, True, None, None, None
                comm_type = matched[0]
            else:
                comm_type = _EXTRA_CTX.moe_comm_type
        else:
            comm_type = get_moe_comm_type_for_layer(_EXTRA_CTX, candidates[0] if candidates else None)
        return True, True, ctx_comm, module_comm, comm_type
    except Exception:
        return False, False, None, None, None


def _is_comm_safe_for_low_batch(
    routed_experts_module: Any,
    handle: AscendRoutedExpertsHookHandle,
) -> bool:
    """Gate low-batch dispatch to single-rank or verified active AllGather paths.

    Non-AllGather communication modes (``AllToAll``, ``MC2``, ``FusedMC2``) execute
    cross-rank HCCL dispatch/combine collectives inside ``apply_routed_experts()``
    and do not reduce across EP/DP ranks in ``finalize()``. Bypassing ``orig_apply``
    based on rank-local ``num_tokens`` under those modes would deadlock HCCL on
    rank divergence or silently drop remote expert contributions.
    """
    topo_valid, is_single_rank_no_ep_dp = _extract_parallel_topology(routed_experts_module, handle)
    if not topo_valid:
        return False

    comm_ok, has_active_ctx, ctx_comm, module_comm, comm_type = _get_active_moe_comm_state(
        routed_experts_module, handle
    )
    if not comm_ok:
        return False
    if comm_type is not None and not _is_allgather_comm_type(comm_type):
        return False
    if module_comm is not None and not _is_allgather_comm_method(module_comm):
        return False
    if ctx_comm is not None and not _is_allgather_comm_method(ctx_comm):
        return False
    if is_single_rank_no_ep_dp:
        return True
    return has_active_ctx and _is_allgather_comm_type(comm_type) and _is_allgather_comm_method(ctx_comm)


def _can_dispatch_low_batch(
    routed_experts_module: Any,
    handle: AscendRoutedExpertsHookHandle,
    hidden_states: Any,
    topk_weights: Any,
    topk_ids: Any,
    *,
    force_native: bool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[bool, int]:
    """Evaluate all fail-closed safety guards for low-batch backend dispatch."""
    if not handle.enabled or handle.prepared_weights is None or force_native or args:
        return False, 0
    if topk_weights is None or topk_ids is None:
        return False, 0
    if not _SUPPORTED_NATIVE_KWARGS.issuperset(kwargs) or any(v is not None for v in kwargs.values()):
        return False, 0

    x_shape = getattr(hidden_states, "shape", None)
    ids_shape = getattr(topk_ids, "shape", None)
    w_shape = getattr(topk_weights, "shape", None)
    if x_shape is None or len(x_shape) != 2 or int(x_shape[1]) != handle.geom.k1:
        return False, 0
    num_tokens = int(x_shape[0])
    if not (1 <= num_tokens <= handle.backend.max_supported_tokens):
        return False, 0
    if (
        ids_shape is None
        or w_shape is None
        or len(ids_shape) != 2
        or len(w_shape) != 2
        or int(ids_shape[0]) != num_tokens
        or int(w_shape[0]) != num_tokens
        or int(ids_shape[1]) != int(w_shape[1])
        or int(ids_shape[1]) != handle.geom.top_k
    ):
        return False, 0

    router = getattr(routed_experts_module, "router", None)
    if (
        getattr(routed_experts_module, "_ascend_moe_lora_context", None) is not None
        or getattr(router, "eplb_state", None) is not None
        or getattr(routed_experts_module, "post_gemm2_hook", None) is not None
        or getattr(routed_experts_module, "_expert_offload_binding", None) is not None
        or bool(getattr(routed_experts_module, "global_redundant_expert_num", 0))
        or bool(getattr(routed_experts_module, "apply_router_weight_on_input", False))
        or bool(getattr(routed_experts_module, "return_with_event", False))
        or bool(getattr(routed_experts_module, "mix_placement", False))
    ):
        return False, 0

    if not _is_comm_safe_for_low_batch(routed_experts_module, handle):
        return False, 0

    return True, num_tokens


def install_ascend_routed_experts_hook(
    routed_experts_module: Any,
    geom: MoELayerGeometry,
    backend: LowBatchMoEBackend,
    *,
    stats: LowBatchMoEHookStats | None = None,
    protect_routing_inputs: bool = False,
    defer_weight_prepare: bool = False,
) -> AscendRoutedExpertsHookHandle:
    """Wrap ``AscendRoutedExperts.apply_routed_experts`` strictly downstream of routing.

    When ``defer_weight_prepare=True`` (or when weights are ``meta`` tensors under
    ``load_format="dummy"``), eager weight preparation is skipped and calls fall back
    to native execution until ``handle.refresh_weights()`` succeeds.
    """
    if not isinstance(backend, LowBatchMoEBackend):
        raise TypeError(f"Expected LowBatchMoEBackend implementation, got {type(backend).__name__}")
    if not _is_strict_int(backend.max_supported_tokens) or backend.max_supported_tokens < 1:
        raise ValueError(f"backend.max_supported_tokens must be >= 1, got {backend.max_supported_tokens!r}")

    orig_apply = getattr(routed_experts_module, "apply_routed_experts", None)
    if not callable(orig_apply):
        raise AttributeError(
            "Target module must expose `apply_routed_experts(hidden_states, topk_weights, topk_ids, ...)`"
        )
    if getattr(orig_apply, _ASCEND_HOOK_MARKER, None) is not None:
        raise RuntimeError(
            f"Layer {geom.layer_name!r} already has an active AscendRoutedExperts hook; uninstall first."
        )

    hook_stats = stats if stats is not None else LowBatchMoEHookStats()
    handle = AscendRoutedExpertsHookHandle(routed_experts_module, geom, backend, orig_apply, hook_stats)
    if not defer_weight_prepare and _module_weights_ready_for_low_batch(routed_experts_module):
        handle.refresh_weights()

    @functools.wraps(orig_apply)
    def _wrapped_apply_routed_experts(
        hidden_states: Any,
        topk_weights: Any,
        topk_ids: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        router = getattr(routed_experts_module, "router", None)
        if handle.enabled and getattr(router, "capture_fn", None) is not None:
            hook_stats.r3_captured_calls += 1

        force_native = bool(kwargs.pop("force_native", False))
        out_buf = kwargs.pop("out", None)

        can_dispatch, num_tokens = _can_dispatch_low_batch(
            routed_experts_module,
            handle,
            hidden_states,
            topk_weights,
            topk_ids,
            force_native=force_native,
            args=args,
            kwargs=kwargs,
        )
        if can_dispatch:
            hook_stats.backend_hits += 1
            hook_stats.hits_by_m[num_tokens] = hook_stats.hits_by_m.get(num_tokens, 0) + 1
            safe_ids = topk_ids.clone() if (protect_routing_inputs and hasattr(topk_ids, "clone")) else topk_ids
            safe_w = (
                topk_weights.clone() if (protect_routing_inputs and hasattr(topk_weights, "clone")) else topk_weights
            )
            routed_out = backend.forward(
                hidden_states,
                safe_ids,
                safe_w,
                handle.prepared_weights,
                out=out_buf,
            )
            routed_out = _finalize_out_contract(routed_out, out_buf)
            return _build_fused_experts_result(routed_out)

        hook_stats.native_fallbacks += 1
        native_res = orig_apply(hidden_states, topk_weights, topk_ids, *args, **kwargs)
        if out_buf is not None and hasattr(native_res, "routed_out"):
            native_res.routed_out = _finalize_out_contract(native_res.routed_out, out_buf)
        return native_res

    setattr(_wrapped_apply_routed_experts, _ASCEND_HOOK_MARKER, handle)
    handle._wrapped_fn = _wrapped_apply_routed_experts
    routed_experts_module.apply_routed_experts = _wrapped_apply_routed_experts
    return handle
