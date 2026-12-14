# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Patch upstream KDA checkpoint helpers and KimiGatedDeltaNetAttention for Ascend Triton KDA."""

from __future__ import annotations

import contextvars
import functools
import importlib
import types
from collections.abc import Callable
from typing import Any

import torch

from vllm_ascend.ops.kda_checkpoint import (
    CHECKPOINT_LIST_FIELDS,
    CHECKPOINT_TENSOR_FIELDS,
    KDA_PREFILL_CHECKPOINT_ALIGNMENT,
    build_cached_kda_prebuilt_meta,
    build_kda_kv_cache_spec,
    clone_with_updates,
    export_kda_prefill_checkpoint,
    get_triton_kda_checkpoint_buffer,
    initialize_kda_checkpoints,
)
from vllm_ascend.ops.triton.kda.kda import chunk_kda_with_fused_gate as ascend_chunk_kda_with_fused_gate
from vllm_ascend.utils import vllm_version_is

_KDA_CKPT_PATCH_ATTR = "_ascend_kda_checkpoint_patched"
_KDA_CKPT_HOOK_VAR_ATTR = "_ascend_kda_checkpoint_hook_var"
_KDA_CKPT_ORIG_FN_ATTR = "_ascend_kda_checkpoint_orig_fn"


def _non_bool_int(value: Any, default: int = 0) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _select_checkpoint_raw_qkv(raw_qkv_ns: Any, attn_metadata: Any, q: Any) -> tuple[Any, bool]:
    num_decodes = _non_bool_int(getattr(attn_metadata, "num_decodes", 0))
    decode_tokens = _non_bool_int(getattr(attn_metadata, "num_decode_tokens", 0)) if num_decodes > 0 else 0
    if decode_tokens <= 0:
        return raw_qkv_ns, False
    q_tokens = q.shape[1] if isinstance(q, torch.Tensor) and q.ndim >= 2 else None
    if q_tokens is not None and isinstance(raw_qkv_ns, torch.Tensor) and q_tokens == raw_qkv_ns.shape[0]:
        return raw_qkv_ns, False
    return raw_qkv_ns[decode_tokens:], True


def _scatter_masked_tensor(value: torch.Tensor, full_mask: torch.Tensor, pad_val: int) -> torch.Tensor:
    if value.shape[0] == 0:
        return value.new_full((full_mask.shape[0], *value.shape[1:]), pad_val)
    if full_mask.shape[0] == 0:
        return value.new_empty((0, *value.shape[1:]))
    counts = full_mask.to(dtype=torch.int64).cumsum(dim=0)
    # Device-side cardinality guard without D2H sync: suppress all rows to pad_val
    # if live_count != base_len so two live requests can never share a destination.
    cardinality_ok = counts[-1].eq(value.shape[0])
    effective_mask = full_mask & cardinality_ok
    src_indices = (counts - 1).clamp(min=0, max=value.shape[0] - 1)
    gathered = value.index_select(0, src_indices)
    mask_view = effective_mask.view(full_mask.shape[0], *([1] * (value.ndim - 1)))
    return torch.where(mask_view, gathered, torch.full_like(gathered, pad_val))


def _scatter_checkpoint_with_mask(
    checkpoint: Any,
    base_len: int,
    full_mask: torch.Tensor,
    pad_values: dict[str, int],
    *,
    full_mask_list: list[bool] | None,
) -> Any:
    updates: dict[str, Any] = {}
    cached_masks: dict[Any, torch.Tensor] = {}
    for field_name, pad_val in pad_values.items():
        value = getattr(checkpoint, field_name, None)
        if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == base_len:
            mask = cached_masks.get(value.device)
            if mask is None:
                mask = full_mask if full_mask.device == value.device else full_mask.to(value.device, non_blocking=True)
                cached_masks[value.device] = mask
            updates[field_name] = _scatter_masked_tensor(value, mask, pad_val)

    for field_name in CHECKPOINT_LIST_FIELDS:
        value = getattr(checkpoint, field_name, None)
        if full_mask_list is not None:
            if isinstance(value, (tuple, list)) and len(value) == base_len:
                it = iter(value)
                scattered = [next(it) if keep else 0 for keep in full_mask_list]
                updates[field_name] = tuple(scattered) if isinstance(value, tuple) else scattered
        elif value is not None:
            # Clear stale host lists on device-only fallback without triggering D2H .tolist().
            updates[field_name] = None
    return clone_with_updates(checkpoint, updates) if updates else checkpoint


def _align_checkpoint_rows(
    checkpoint: Any,
    num_seqs: int,
    num_decodes: int,
    peeled_decodes: bool,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> Any:
    """Align compacted checkpoint rows with ``num_seqs`` rows (handling decodes & zero-len pads)."""
    if checkpoint is None or num_seqs <= 0:
        return checkpoint
    ckpt_offsets = getattr(checkpoint, "checkpoint_offsets", None)
    if not isinstance(ckpt_offsets, torch.Tensor) or ckpt_offsets.ndim < 1:
        return checkpoint

    base_len = ckpt_offsets.shape[0]
    if peeled_decodes and num_decodes > 0 and base_len == num_decodes + num_seqs:
        updates: dict[str, Any] = {
            name: val[num_decodes:]
            for name in CHECKPOINT_TENSOR_FIELDS
            if isinstance((val := getattr(checkpoint, name, None)), torch.Tensor)
            and val.ndim >= 1
            and val.shape[0] == base_len
        }
        for name in CHECKPOINT_LIST_FIELDS:
            val = getattr(checkpoint, name, None)
            if isinstance(val, (tuple, list)) and len(val) == base_len:
                updates[name] = val[num_decodes:]
        return clone_with_updates(checkpoint, updates) if updates else checkpoint

    prefix_rows = 0 if peeled_decodes else max(num_decodes, 0)
    if base_len == num_seqs:
        return checkpoint
    if base_len > num_seqs or prefix_rows > num_seqs:
        return None

    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    pad_values = {"checkpoint_offsets": 0, "state_indices": NULL_BLOCK_ID, "request_rows": 0, "block_cols": -1}
    if prefix_rows > 0 and prefix_rows + base_len == num_seqs:
        updates = {}
        for name, pad_val in pad_values.items():
            val = getattr(checkpoint, name, None)
            if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == base_len:
                prefix = torch.full((prefix_rows, *val.shape[1:]), pad_val, dtype=val.dtype, device=val.device)
                updates[name] = torch.cat((prefix, val), dim=0)
        for name in CHECKPOINT_LIST_FIELDS:
            val = getattr(checkpoint, name, None)
            if isinstance(val, (tuple, list)) and len(val) == base_len:
                updates[name] = ((0,) * prefix_rows + val) if isinstance(val, tuple) else ([0] * prefix_rows + val)
        return clone_with_updates(checkpoint, updates) if updates else checkpoint

    cu_cpu = next(
        (
            c
            for c in (cu_seqlens_cpu, cu_seqlens)
            if isinstance(c, torch.Tensor) and c.device.type == "cpu" and c.ndim == 1 and c.shape[0] == num_seqs + 1
        ),
        None,
    )
    if cu_cpu is not None:
        live_cpu = (cu_cpu[prefix_rows + 1 : num_seqs + 1] - cu_cpu[prefix_rows:num_seqs]) > 0
        if int(live_cpu.sum().item()) != base_len:
            return None
        full_mask_cpu = torch.zeros((num_seqs,), dtype=torch.bool)
        full_mask_cpu[prefix_rows:] = live_cpu
        return _scatter_checkpoint_with_mask(
            checkpoint, base_len, full_mask_cpu, pad_values, full_mask_list=full_mask_cpu.tolist()
        )

    if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.shape[0] != num_seqs + 1:
        return None
    live_dev = (cu_seqlens[prefix_rows + 1 : num_seqs + 1] - cu_seqlens[prefix_rows:num_seqs]) > 0
    full_mask_dev = (
        torch.cat((cu_seqlens.new_zeros((prefix_rows,), dtype=torch.bool), live_dev), dim=0)
        if prefix_rows > 0
        else live_dev
    )
    return _scatter_checkpoint_with_mask(checkpoint, base_len, full_mask_dev, pad_values, full_mask_list=None)


def _resolve_cu_seqlens_cpu(
    attn_meta: Any,
    cu_seqlens: torch.Tensor | None,
    num_seqs: int,
    num_decodes: int,
    peeled_decodes: bool,
) -> torch.Tensor | None:
    direct_cpu = getattr(attn_meta, "non_spec_query_start_loc_cpu", None)
    if isinstance(direct_cpu, torch.Tensor) and direct_cpu.device.type == "cpu" and direct_cpu.ndim == 1:
        if direct_cpu.shape[0] == num_seqs + 1:
            return direct_cpu
        if peeled_decodes and num_decodes > 0 and direct_cpu.shape[0] == num_decodes + num_seqs + 1:
            return direct_cpu[num_decodes:] - direct_cpu[num_decodes]
    if peeled_decodes or num_decodes == 0:
        prefill_meta = getattr(attn_meta, "non_spec_prefill_metadata", None)
        chunk_meta = getattr(prefill_meta, "chunk", None)
        cu_host = getattr(chunk_meta, "cu_seqlens_host", None)
        if isinstance(cu_host, (tuple, list)) and len(cu_host) == num_seqs + 1:
            return torch.tensor(cu_host, dtype=torch.int64)
    if (
        isinstance(cu_seqlens, torch.Tensor)
        and cu_seqlens.device.type == "cpu"
        and cu_seqlens.ndim == 1
        and cu_seqlens.shape[0] == num_seqs + 1
    ):
        return cu_seqlens
    return None


def _resolve_prebuilt_meta(
    attn_meta: Any,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    num_seqs: int,
    num_decodes: int,
    peeled_decodes: bool,
) -> Any:
    if cu_seqlens is None or num_seqs <= 0:
        return None
    if peeled_decodes or num_decodes == 0:
        chunk_indices = getattr(attn_meta, "chunk_indices", None)
        chunk_offsets = getattr(attn_meta, "chunk_offsets", None)
        if (
            isinstance(chunk_indices, torch.Tensor)
            and isinstance(chunk_offsets, torch.Tensor)
            and chunk_offsets.numel() == num_seqs + 1
            and chunk_indices.device == cu_seqlens.device
            and chunk_offsets.device == cu_seqlens.device
        ):
            return types.SimpleNamespace(
                chunk_indices_chunk64=chunk_indices,
                chunk_offsets_chunk64=chunk_offsets,
            )
    if cu_seqlens_cpu is not None and cu_seqlens_cpu.ndim == 1 and cu_seqlens_cpu.shape[0] == num_seqs + 1:
        return build_cached_kda_prebuilt_meta(
            attn_meta,
            cu_seqlens_cpu,
            device=cu_seqlens.device,
            dtype=cu_seqlens.dtype,
            cache_key="non_spec",
        )
    return None


def _ascend_nvidia_kda_compat(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    *,
    prebuilt_meta: Any = None,
    **kwargs: Any,
) -> Any:
    """Adapt upstream nvidia KDA signature (positional raw_beta, out) to Ascend Triton KDA."""
    return ascend_chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=g_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens,
        out=out,
        prebuilt_meta=prebuilt_meta,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        **kwargs,
    )


def _make_kda_dispatch_wrapper(
    orig_fn: Callable[..., Any],
    hook_var: contextvars.ContextVar[Callable[..., Any] | None] | None = None,
) -> tuple[Callable[..., Any], contextvars.ContextVar[Callable[..., Any] | None]]:
    active_hook = hook_var or contextvars.ContextVar("ascend_kda_checkpoint_hook", default=None)

    @functools.wraps(orig_fn)
    def _dispatch(*args: Any, **kwargs: Any) -> Any:
        hook = active_hook.get()
        if hook is not None:
            return hook(_ascend_nvidia_kda_compat, *args, **kwargs)
        return orig_fn(*args, **kwargs)

    setattr(_dispatch, _KDA_CKPT_PATCH_ATTR, True)
    setattr(_dispatch, _KDA_CKPT_HOOK_VAR_ATTR, active_hook)
    setattr(_dispatch, _KDA_CKPT_ORIG_FN_ATTR, orig_fn)
    return _dispatch, active_hook


def _install_kda_dispatch_binding(
    target_mod: Any,
    dispatch_fn: Callable[..., Any] | None,
    hook_var: contextvars.ContextVar[Callable[..., Any] | None] | None,
) -> tuple[Callable[..., Any] | None, contextvars.ContextVar[Callable[..., Any] | None] | None]:
    current = getattr(target_mod, "chunk_kda_with_fused_gate", None)
    if current is None:
        return dispatch_fn, hook_var
    if getattr(current, _KDA_CKPT_PATCH_ATTR, False):
        return current, getattr(current, _KDA_CKPT_HOOK_VAR_ATTR, hook_var)

    if not callable(current):
        return dispatch_fn, hook_var
    if dispatch_fn is not None and getattr(dispatch_fn, _KDA_CKPT_ORIG_FN_ATTR, None) is current:
        hook_var = getattr(dispatch_fn, _KDA_CKPT_HOOK_VAR_ATTR, hook_var)
        target_mod.chunk_kda_with_fused_gate = dispatch_fn  # type: ignore[attr-defined]
        return dispatch_fn, hook_var

    wrapped, hook_var = _make_kda_dispatch_wrapper(current, hook_var)
    target_mod.chunk_kda_with_fused_gate = wrapped  # type: ignore[attr-defined]
    return wrapped, hook_var


def _extract_eager_break_decorator(fn: Any) -> tuple[Any, Callable[[Any], Any] | None]:
    inner = getattr(fn, "__wrapped__", None)
    code = getattr(fn, "__code__", None)
    if inner is None or not isinstance(code, types.CodeType):
        return fn, None
    if "BreakableCUDAGraphCapture" not in code.co_names or "add_eager" not in code.co_names:
        return fn, None
    fn_globals = getattr(fn, "__globals__", None)
    decorator = fn_globals.get("eager_break_during_capture") if isinstance(fn_globals, dict) else None
    if not callable(decorator):
        try:
            bc_mod = importlib.import_module("vllm.compilation.breakable_cudagraph")
            decorator = getattr(bc_mod, "eager_break_during_capture", None)
        except ImportError:
            decorator = None
    return (inner, decorator) if callable(decorator) else (fn, None)


def _wrap_kimi_gdn_forward(
    layer_cls: Any,
    orig_forward: Any,
    hook_var: contextvars.ContextVar[Callable[..., Any] | None],
) -> None:
    import vllm.forward_context as forward_context_mod
    import vllm.model_executor.layers.mamba.mamba_utils as mamba_utils_mod

    inner_forward, eager_break_decorator = _extract_eager_break_decorator(orig_forward)

    @functools.wraps(inner_forward)
    def _forward_with_checkpoint(
        self: Any, mixed_qkv: Any, g1: Any, g2: Any, beta: Any, core_attn_out: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if not getattr(self, "_ascend_internal_checkpoint_enabled", False):
            return inner_forward(self, mixed_qkv, g1, g2, beta, core_attn_out, *args, **kwargs)
        attn_raw = forward_context_mod.get_forward_context().attn_metadata
        attn_meta = attn_raw.get(self.prefix) if isinstance(attn_raw, dict) else None
        checkpoint = getattr(attn_meta, "checkpoint", None)
        if attn_meta is None or checkpoint is None or _non_bool_int(getattr(attn_meta, "num_prefills", 0)) <= 0:
            return inner_forward(self, mixed_qkv, g1, g2, beta, core_attn_out, *args, **kwargs)

        trimmed = mixed_qkv[: _non_bool_int(getattr(attn_meta, "num_actual_tokens", mixed_qkv.shape[0]))]
        non_spec_indx = getattr(attn_meta, "non_spec_token_indx", None)
        raw_qkv_ns = (
            trimmed.index_select(0, non_spec_indx)
            if getattr(attn_meta, "spec_sequence_masks", None) is not None and non_spec_indx is not None
            else trimmed
        )
        num_decodes = _non_bool_int(getattr(attn_meta, "num_decodes", 0))
        dim_first = mamba_utils_mod.is_conv_state_dim_first()

        def _chunk_kda_and_export(
            base_chunk_fn: Callable[..., Any],
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            raw_g: torch.Tensor,
            raw_beta: torch.Tensor,
            A_log: torch.Tensor,
            g_bias: torch.Tensor | None = None,
            scale: float | None = None,
            initial_state: torch.Tensor | None = None,
            output_final_state: bool = False,
            lower_bound: float | None = None,
            use_qk_l2norm_in_kernel: bool = False,
            cu_seqlens: torch.Tensor | None = None,
            out: torch.Tensor | None = None,
            checkpoint_state: torch.Tensor | None = None,
            checkpoint_offsets: torch.Tensor | None = None,
            **extra_kwargs: Any,
        ) -> Any:
            num_seqs = (
                initial_state.shape[0]
                if initial_state is not None
                else (cu_seqlens.numel() - 1 if cu_seqlens is not None else 0)
            )
            raw_qkv_for_export, peeled = _select_checkpoint_raw_qkv(raw_qkv_ns, attn_meta, q)
            cu_seqlens_cpu = _resolve_cu_seqlens_cpu(attn_meta, cu_seqlens, num_seqs, num_decodes, peeled)
            active_ckpt = _align_checkpoint_rows(
                checkpoint,
                num_seqs,
                num_decodes,
                peeled,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
            ckpt_state, ckpt_offsets = get_triton_kda_checkpoint_buffer(
                active_ckpt, self._triton_checkpoint_spec, num_seqs, reference_tensor=self.kv_cache[1]
            )
            prebuilt_meta = extra_kwargs.pop("prebuilt_meta", None)
            if prebuilt_meta is None:
                prebuilt_meta = _resolve_prebuilt_meta(
                    attn_meta, cu_seqlens, cu_seqlens_cpu, num_seqs, num_decodes, peeled
                )
            output, last_state = base_chunk_fn(
                q=q,
                k=k,
                v=v,
                raw_g=raw_g,
                raw_beta=raw_beta,
                A_log=A_log,
                g_bias=g_bias,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                lower_bound=lower_bound,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                cu_seqlens=cu_seqlens,
                out=out,
                prebuilt_meta=prebuilt_meta,
                checkpoint_state=ckpt_state,
                checkpoint_offsets=ckpt_offsets,
                **extra_kwargs,
            )
            if active_ckpt is not None:
                export_kda_prefill_checkpoint(
                    self._checkpoint_exporter,
                    active_ckpt,
                    raw_qkv=raw_qkv_for_export,
                    conv_state=self.kv_cache[0],
                    conv_state_is_dim_first=dim_first,
                    recurrent_checkpoint=ckpt_state,
                    recurrent_state=self.kv_cache[1],
                    cu_seqlens=cu_seqlens,
                )
            return output, last_state

        token = hook_var.set(_chunk_kda_and_export)
        mask_upstream_checkpoint = not vllm_version_is("0.34.0")
        if mask_upstream_checkpoint:
            attn_meta.checkpoint = None
        try:
            return inner_forward(self, mixed_qkv, g1, g2, beta, core_attn_out, *args, **kwargs)
        finally:
            if mask_upstream_checkpoint:
                attn_meta.checkpoint = checkpoint
            hook_var.reset(token)

    setattr(_forward_with_checkpoint, _KDA_CKPT_PATCH_ATTR, True)
    # Keep @eager_break_during_capture outermost so capture skips host/graph-break work.
    wrapped = (
        eager_break_decorator(_forward_with_checkpoint)
        if eager_break_decorator is not None
        else _forward_with_checkpoint
    )
    setattr(wrapped, _KDA_CKPT_PATCH_ATTR, True)
    layer_cls._forward = wrapped


def _patch_kimi_gdn_linear_attn(
    dispatch_fn: Callable[..., Any] | None,
    hook_var: contextvars.ContextVar[Callable[..., Any] | None] | None,
) -> None:
    try:
        kimi_gdn_mod = importlib.import_module("vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn")
    except ImportError:
        return
    layer_cls = getattr(kimi_gdn_mod, "KimiGatedDeltaNetAttention", None)
    if layer_cls is None:
        return

    dispatch_fn, hook_var = _install_kda_dispatch_binding(kimi_gdn_mod, dispatch_fn, hook_var)
    orig_init = layer_cls.__init__
    if not getattr(orig_init, _KDA_CKPT_PATCH_ATTR, False):

        @functools.wraps(orig_init)
        def _init_with_checkpoints(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            vllm_config = (
                kwargs.get("vllm_config") or (args[1] if len(args) >= 2 else None) or getattr(self, "vllm_config", None)
            )
            initialize_kda_checkpoints(self, vllm_config)

        setattr(_init_with_checkpoints, _KDA_CKPT_PATCH_ATTR, True)
        layer_cls.__init__ = _init_with_checkpoints

    def _get_alignment(self: Any) -> int | None:
        return KDA_PREFILL_CHECKPOINT_ALIGNMENT if getattr(self, "_ascend_internal_checkpoint_enabled", False) else None

    setattr(_get_alignment, _KDA_CKPT_PATCH_ATTR, True)
    cls_dict = getattr(layer_cls, "__dict__", {})
    for attr_name in ("get_prefill_checkpoint_alignment", "get_cache_checkpoint_alignment"):
        if not getattr(cls_dict.get(attr_name), _KDA_CKPT_PATCH_ATTR, False):
            setattr(layer_cls, attr_name, _get_alignment)

    if vllm_version_is("0.34.0"):
        orig_get_kv_spec = getattr(layer_cls, "get_kv_cache_spec", None)
        if orig_get_kv_spec is not None and not getattr(orig_get_kv_spec, _KDA_CKPT_PATCH_ATTR, False):

            @functools.wraps(orig_get_kv_spec)
            def _get_kv_cache_spec(self: Any, vllm_config: Any) -> Any:
                return build_kda_kv_cache_spec(self, vllm_config, orig_get_kv_spec(self, vllm_config))

            setattr(_get_kv_cache_spec, _KDA_CKPT_PATCH_ATTR, True)
            layer_cls.get_kv_cache_spec = _get_kv_cache_spec

    orig_forward = getattr(layer_cls, "_forward", None)
    if orig_forward is not None and hook_var is not None and not getattr(orig_forward, _KDA_CKPT_PATCH_ATTR, False):
        _wrap_kimi_gdn_forward(layer_cls, orig_forward, hook_var)


def _patch_bailing_moe_v3_kda() -> None:
    try:
        bailing_mod = importlib.import_module("vllm.model_executor.models.bailing_moe_v3")
    except ImportError:
        return
    layer_cls = getattr(bailing_mod, "BailingMoeV3KimiDeltaAttention", None)
    if layer_cls is None:
        return

    orig_init = layer_cls.__init__
    if not getattr(orig_init, _KDA_CKPT_PATCH_ATTR, False):

        @functools.wraps(orig_init)
        def _init_disable_checkpoints(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            self._ascend_internal_checkpoint_enabled = False
            self._triton_checkpoint_spec = None

        setattr(_init_disable_checkpoints, _KDA_CKPT_PATCH_ATTR, True)
        layer_cls.__init__ = _init_disable_checkpoints

    def _no_alignment(self: Any) -> int | None:
        return None

    setattr(_no_alignment, _KDA_CKPT_PATCH_ATTR, True)
    cls_dict = getattr(layer_cls, "__dict__", {})
    for attr_name in ("get_prefill_checkpoint_alignment", "get_cache_checkpoint_alignment"):
        if not getattr(cls_dict.get(attr_name), _KDA_CKPT_PATCH_ATTR, False):
            setattr(layer_cls, attr_name, _no_alignment)


def apply_patch() -> None:
    """Apply KDA checkpoint patches for Triton bindings and upstream KDA layers."""
    try:
        nvidia_kda_mod = importlib.import_module("vllm.models.kimi_k3.nvidia.ops.third_party.kda")
        dispatch_fn, hook_var = _install_kda_dispatch_binding(nvidia_kda_mod, None, None)
    except ImportError:
        dispatch_fn, hook_var = None, None
    _patch_kimi_gdn_linear_attn(dispatch_fn, hook_var)
    if not vllm_version_is("0.34.0"):
        _patch_bailing_moe_v3_kda()


apply_patch()
