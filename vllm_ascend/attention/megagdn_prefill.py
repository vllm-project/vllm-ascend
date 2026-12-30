# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer MegaGDN prefill fast path for Ascend A3."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym

from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.models.common.ops.fused_norm_quant import get_ascend_input_quant_key
from vllm_ascend.ops.triton.mamba.state_index import fused_gather_conv_ssm, fused_scatter_conv_ssm_

SUPPORTED_TP_SIZES: dict[tuple[int, int, int], tuple[int, ...]] = {(2048, 16, 32): (1, 2, 4), (2560, 16, 48): (1, 2)}
_A3_KERNEL_IDS = frozenset(
    {
        "ascendc/qwen/mega_gdn_prefill/catlass/op_package/Ascend910C",
        "ascendc/qwen/mega_gdn_prefill/catlass/Ascend910C",
    }
)
# TODO(flashinfer-ascend#179): Remove direct torch.ops.flashinfer_aclnn._execute
# dispatch and _NATIVE_WIDTHS once FlashInfer provides a cached C++ prefill binding.
_NATIVE_WIDTHS = (1, 1, 1, 1, -1, 1, 1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1)
_NATIVE_EXEC: Any = None
_NATIVE_TOKEN: Any = None
_NATIVE_BIND_PROBED = False
# Worker-level static workspaces: (device, C, V) -> (r_max, conv_ws, ssm_ws, dense).
_WS_CACHE: dict[tuple[torch.device, int, int], tuple[int, Tensor, Tensor, Tensor]] = {}


@dataclass
class MegaGDNPrefillMeta:
    """CPU-prevalidated batch metadata attached once per step during metadata build."""

    num_reqs: int
    num_prefill_tokens: int
    p_start: int
    p_end: int
    d_start: int
    d_end: int
    is_hybrid_decode: bool
    is_hybrid_spec: bool
    offsets_npu: Tensor | None


@lru_cache(maxsize=1)
def is_megagdn_available() -> bool:
    """Check once whether A3 hardware, FlashInfer #179 API, and A3 op-package exist (read-only)."""
    if get_ascend_device_type() != AscendDeviceType.A3:
        return False
    try:
        from flashinfer.qwen import mega_gdn_prefill

        req = {"qkvz_layout", "validate_request_metadata", "backend"}
        if not req <= set(inspect.signature(mega_gdn_prefill).parameters):
            return False
    except Exception:
        return False
    try:
        from flashinfer.jit.discovery import op_package_search_paths

        roots = [Path(p) for p in op_package_search_paths()]
    except Exception:
        import flashinfer

        extra = [Path(v).expanduser() for v in os.environ.get("FLASHINFER_AOT_PATHS", "").split(os.pathsep) if v]
        roots = [Path(flashinfer.__file__).resolve().parent / "data" / "op_packages", *extra]
    for root in (r for r in roots if r.is_dir()):
        if (root / "op-package.json").is_file() or (root / "manifest.json").is_file():
            pkgs = [root / "op-package.json"]
        else:
            pkgs = [c / "op-package.json" for c in sorted(root.iterdir()) if c.is_dir() and not c.name.startswith(".")]
        for pkg in (p for p in pkgs if p.is_file()):
            with suppress(Exception):
                data = json.loads(pkg.read_text(encoding="utf-8"))
                rec = data.get("recipe")
                kid = (rec.get("kernel_id") if isinstance(rec, dict) else None) or data.get("kernel_id")
                api_lib = data.get("api_library")
                if (
                    kid in _A3_KERNEL_IDS
                    and isinstance(api_lib, str)
                    and bool(api_lib.strip())
                    and (pkg.parent / api_lib).is_file()
                ):
                    return True
    return False


def resolve_contiguous_slice(
    m: Any, qsl_cpu: Tensor | None, prefill_qsl_cpu: Tensor | None, spec_masks_cpu: Tensor | None
) -> tuple[Tensor, int, int, int, int, bool, bool] | None:
    """Validate prefill offsets and resolve a contiguous prefill/decode split on CPU."""
    t_pref = int(m.num_prefill_tokens)
    if prefill_qsl_cpu is None or t_pref <= 0:
        return None
    off = prefill_qsl_cpu.to(dtype=torch.int32).contiguous()
    valid_off = off.ndim == 1 and off.numel() >= 2 and (int(off[0]), int(off[-1])) == (0, t_pref)
    if not valid_off or not bool((off.diff() > 0).all()):
        return None
    r, n_act = int(off.numel() - 1), int(m.num_actual_tokens)
    n_dec, n_dec_t = int(m.num_decodes), int(m.num_decode_tokens)
    n_spec, n_spec_t = int(m.num_spec_decodes), int(m.num_spec_decode_tokens)
    if n_dec == 0 and n_spec == 0:
        return (off, 0, t_pref, 0, 0, False, False) if n_act == t_pref else None
    if n_dec > 0 and n_spec == 0 and spec_masks_cpu is None and qsl_cpu is not None:
        ok = n_dec < qsl_cpu.numel() and int(qsl_cpu[n_dec]) == n_dec_t and n_dec_t + t_pref == n_act
        return (off, n_dec_t, n_act, 0, n_dec_t, True, False) if ok else None
    if n_spec > 0 and n_dec == 0 and spec_masks_cpu is not None and qsl_cpu is not None and n_spec_t + t_pref == n_act:
        rows = (~spec_masks_cpu).nonzero(as_tuple=True)[0]
        if rows.numel() != r:
            return None
        r0, r1 = int(rows[0]), int(rows[-1])
        if (r1 - r0 + 1) != r or (r0 != 0 and r1 != int(spec_masks_cpu.numel()) - 1):
            return None
        p0, p1 = int(qsl_cpu[r0]), int(qsl_cpu[r1 + 1])
        if p1 - p0 != t_pref or not bool(torch.equal((qsl_cpu[r0 : r1 + 2] - p0).to(dtype=torch.int32), off)):
            return None
        d0, d1 = (p1, n_act) if p0 == 0 else (0, p0)
        return (off, p0, p1, d0, d1, False, True) if d1 - d0 == n_spec_t else None
    return None


def _nd_init_only(x: Tensor) -> Tensor:
    """Format-cast to ACL_FORMAT_ND (2) once during weight pack or workspace allocation."""
    if x.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(x) != 2:
            x = torch_npu.npu_format_cast(x, 2)
    return x.contiguous()


def _get_workspace(dev: torch.device, c: int, v: int, r: int) -> tuple[Tensor, Tensor, Tensor]:
    key = (dev, c, v)
    ws = _WS_CACHE.get(key)
    if ws is not None and ws[0] >= r:
        return ws[1], ws[2], ws[3]
    r_max = max(64, r) if ws is None else max(ws[0] * 2, r)
    conv_ws = _nd_init_only(torch.zeros((r_max, 3, c), dtype=torch.bfloat16, device=dev))
    ssm_ws = _nd_init_only(torch.zeros((r_max, v, 128, 128), dtype=torch.float32, device=dev))
    dense = _nd_init_only(torch.arange(r_max, dtype=torch.int32, device=dev))
    _WS_CACHE[key] = (r_max, conv_ws, ssm_ws, dense)
    return conv_ws, ssm_ws, dense


def _call_public_megagdn(
    x: Tensor, fw: tuple[Tensor, ...], ws: tuple[Tensor, ...], shape: tuple[int, int, int], eps: float, out: Tensor
) -> None:
    from flashinfer.qwen import mega_gdn_prefill

    kw = dict(num_k_heads=shape[1], num_v_heads=shape[2], qkvz_layout="flat_sigmoid", eps=eps, out=out)
    mega_gdn_prefill(x, *fw[:3], None, *fw[3:], None, *ws, backend="ascendc", validate_request_metadata=False, **kw)


def _ensure_native_binding(
    fw: tuple[Tensor, ...], shape: tuple[int, int, int], eps: float, dev: torch.device
) -> tuple[Any, Any] | None:
    """Bind direct _execute.default once when unique; otherwise return None for public API fallback."""
    global _NATIVE_EXEC, _NATIVE_TOKEN, _NATIVE_BIND_PROBED
    if _NATIVE_BIND_PROBED:
        return (_NATIVE_EXEC, _NATIVE_TOKEN) if _NATIVE_EXEC is not None and _NATIVE_TOKEN is not None else None
    _NATIVE_BIND_PROBED = True
    with suppress(Exception):
        import flashinfer.aclnn._native as fi_native

        h, k, v = shape
        c_ws, s_ws, d_ws = _get_workspace(dev, (2 * k + v) * 128, v, 1)
        before = set(fi_native._owners.keys())
        warm = torch.zeros((1,), dtype=torch.bool, device=dev)
        off = torch.tensor([0, 16], dtype=torch.int32, device=dev)
        tx = _nd_init_only(torch.zeros((16, h), dtype=torch.bfloat16, device=dev))
        to = _nd_init_only(torch.empty((16, h), dtype=torch.bfloat16, device=dev))
        _call_public_megagdn(tx, fw, (c_ws[:1], s_ws[:1], d_ws[:1], warm, off), shape, eps, to)
        new_keys = set(fi_native._owners.keys()) - before
        if len(new_keys) == 1:
            token = next(iter(new_keys))
        else:
            matches = [tk for tk, o in fi_native._owners.items() if "mega_gdn_prefill" in repr(o).lower()]
            matches = matches or [tk for tk, o in fi_native._owners.items() if "megagdnprefill" in repr(o).lower()]
            token = matches[0] if len(matches) == 1 else None
        if token is not None:
            _NATIVE_TOKEN, _NATIVE_EXEC = token, torch.ops.flashinfer_aclnn._execute.default
            return _NATIVE_EXEC, _NATIVE_TOKEN
    return None


def geometry(layer: Any, h: int) -> tuple[int, int, int] | None:
    """Return local (H, K, V) when the layer matches a supported FlashInfer geometry."""
    tp = layer.tp_size
    mods = (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj) if hasattr(layer, "in_proj_qkvz") else ()
    bad_mod = any(getattr(m, "bias", None) is not None or getattr(m, "custom_op", None) is not None for m in mods)
    head_cfg = (layer.head_k_dim, layer.head_v_dim, layer.conv_kernel_size, layer.beta_scale, layer.norm.activation)
    ckpt = getattr(layer, "_ascend_internal_checkpoint_enabled", False) and layer._exports_checkpoints
    if getattr(getattr(layer, "vllm_config", None), "lora_config", None) is not None:
        return None
    if not mods or hasattr(layer, "in_proj_qkv") or bad_mod or ckpt or layer.gqa_interleaved_layout:
        return None
    if get_ascend_input_quant_key(layer.in_proj_qkvz) != kInt8DynamicTokenSym:
        return None
    if not all(
        isinstance(getattr(m, "quant_method", None), UnquantizedLinearMethod)
        for m in (layer.in_proj_ba, layer.out_proj)
    ):
        return None
    if tp not in SUPPORTED_TP_SIZES.get((h, layer.num_k_heads, layer.num_v_heads), ()):
        return None
    if head_cfg != (128, 128, 4, 1, "sigmoid") or getattr(layer.out_proj, "pcp_group", None) is not None:
        return None
    return h, layer.num_k_heads // tp, layer.num_v_heads // tp


def pack(layer: Any, shape: tuple[int, int, int]) -> tuple[Tensor, ...] | None:
    """Prepare 8-tuple ND weight views once; keep Qwen4 TP2 square [2048, 2048] out_proj [out, in]."""
    from vllm_ascend.attention.gdn import _get_packed_conv_weights

    h, k, v = shape
    z, c = v * 128, (2 * k + v) * 128
    q, ba, out = layer.in_proj_qkvz, layer.in_proj_ba.weight, layer.out_proj.weight
    qs, cw = getattr(q, "weight_scale", None), _get_packed_conv_weights(layer)
    sig = (q.weight.dtype, q.weight.shape, ba.dtype, ba.shape, out.dtype, out.shape, cw.shape)
    exp = (torch.int8, (h, c + z), torch.bfloat16, (2 * v, h), torch.bfloat16, (h, z), (4, c))
    if qs is None or qs.numel() != c + z or sig != exp:
        return None
    raw = (q.weight, qs.reshape(-1).bfloat16(), ba, cw.bfloat16(), layer.A_log.float(), layer.dt_bias.float())
    return tuple(_nd_init_only(t) for t in (*raw, layer.norm.weight.bfloat16(), out))


@torch.no_grad()
def refresh_megagdn_layer_weights(layer: Any) -> None:
    """Refresh cached ND weights in-place after weight reload, preserving data_ptr()."""
    old = getattr(layer, "_megagdn_flat_weights", None)
    if old is None:
        return
    shape = geometry(layer, int(layer.in_proj_qkvz.weight.shape[0]))
    fresh = None if shape is None else pack(layer, shape)
    if shape is None or fresh is None:
        layer._megagdn_shape = None
        layer._megagdn_flat_weights = None
        return
    refreshed: list[Tensor] = []
    for old_t, new_t in zip(old, fresh):
        if (old_t.shape, old_t.dtype, old_t.device) == (new_t.shape, new_t.dtype, new_t.device):
            if old_t.data_ptr() != new_t.data_ptr():
                old_t.copy_(new_t)
            refreshed.append(old_t)
        else:
            refreshed.append(new_t)
    layer._megagdn_flat_weights = tuple(refreshed)


@torch.no_grad()
def refresh_megagdn_prefill_weights(model: Any) -> None:
    """Refresh MegaGDN prefill weights across all modules in a model."""
    for layer in model.modules():
        refresh_megagdn_layer_weights(layer)


def should_fallback_short_seq(v: int, num_reqs: int, num_prefill_tokens: int) -> bool:
    """Fallback on V >= 32 (e.g. TP1) when many short prefill requests hurt fused throughput."""
    return v >= 32 and num_reqs > 32 and (num_prefill_tokens / num_reqs) < 256


def _prepare_layer_state(
    layer: Any, x: Tensor, *, is_hybrid_spec: bool = False
) -> tuple[tuple[int, int, int], Tensor, Tensor, tuple[Tensor, ...]] | None:
    """Validate geometry, kv_cache shapes/strides, and pack weights once (zero D2H syncs)."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        return None
    shape = getattr(layer, "_megagdn_shape", None)
    if shape is None:
        shape = geometry(layer, x.shape[-1])
        if shape is None:
            return None
        layer._megagdn_shape = shape
    if len(layer.kv_cache) not in ((2,) if is_hybrid_spec else (2, 3)):
        return None
    cv, hs = layer.kv_cache[0], layer.kv_cache[1]
    _, k, v = shape
    c = (2 * k + v) * 128
    kv_sig = (cv.dtype, cv.ndim, cv.shape[2], cv.stride()[1:], hs.shape[1:], hs.stride()[1:])
    kv_exp = (torch.bfloat16, 3, c, (c, 1), (v, 128, 128), (16384, 128, 1))
    if kv_sig != kv_exp or cv.shape[1] < 3 or hs.dtype not in (torch.float32, torch.bfloat16):
        return None
    if cv.stride(0) < 3 * c or hs.stride(0) < v * 16384:
        return None
    fw = getattr(layer, "_megagdn_flat_weights", None)
    if fw is None:
        fw = pack(layer, shape)
        if fw is None:
            return None
        layer._megagdn_flat_weights = fw
        layer._megagdn_attrs = [k, v, "flat_sigmoid", float(layer.layer_norm_epsilon), 3 * c, v * 16384]
    return shape, cv, hs, fw


def _resolve_prefill_tensors(
    m: Any, meta: MegaGDNPrefillMeta, dev: torch.device, ctx: Any
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Normalize 2D slots, validate lengths, and fetch NPU tensors without D2H syncs."""
    raw_slots, warm = m.prefill_state_indices, m.prefill_has_initial_state
    offsets = meta.offsets_npu if meta.offsets_npu is not None else m.prefill_query_start_loc
    if raw_slots is None or warm is None or offsets is None:
        return None
    slots = raw_slots[:, 0] if raw_slots.ndim == 2 and raw_slots.shape[1] > 0 else raw_slots
    r = meta.num_reqs
    if (slots.ndim, warm.ndim, offsets.ndim, slots.numel(), warm.numel(), offsets.numel()) != (1, 1, 1, r, r, r + 1):
        return None
    if slots.dtype != torch.int32 or not slots.is_contiguous():
        cache = getattr(ctx, "_megagdn_slots_cache", None)
        if cache is None:
            cache = ctx._megagdn_slots_cache = {}
        if id(raw_slots) not in cache:
            cache[id(raw_slots)] = slots.to(device=dev, dtype=torch.int32).contiguous()
        slots = cache[id(raw_slots)]
    if warm.dtype != torch.bool or not warm.is_contiguous():
        warm = warm.to(device=dev, dtype=torch.bool).contiguous()
    return slots, offsets, warm


def _run_core(
    layer: Any,
    x: Tensor,
    out: Tensor,
    cv: Tensor,
    hs: Tensor,
    tensors: tuple[Tensor, Tensor, Tensor],
    shape: tuple[int, int, int],
    fw: tuple[Tensor, ...],
) -> Tensor:
    """Execute fused Triton gather, MegaGDN kernel (direct or public fallback), and scatter."""
    slots, offsets, warm = tensors
    _, k, v = shape
    r, eps = slots.numel(), float(layer.layer_norm_epsilon)
    binding = _ensure_native_binding(fw, shape, eps, x.device)
    conv_f, ssm_f, dense_f = _get_workspace(x.device, (2 * k + v) * 128, v, r)
    conv_ws, ssm_ws, dense, cv3 = conv_f[:r], ssm_f[:r], dense_f[:r], cv[:, :3]
    fused_gather_conv_ssm(cv3, hs, conv_ws, ssm_ws, slots, warm)
    ws_args = (conv_ws, ssm_ws, dense, warm, offsets)
    if binding is not None:
        binding[0](binding[1], [x, *fw, *ws_args], [out], layer._megagdn_attrs, _NATIVE_WIDTHS)
    else:
        _call_public_megagdn(x, fw, ws_args, shape, eps, out)
    fused_scatter_conv_ssm_(cv3, hs, conv_ws, ssm_ws, slots)
    if layer.tp_size > 1 and layer.out_proj.reduce_results:
        from vllm.distributed import tensor_model_parallel_all_reduce

        reduced = tensor_model_parallel_all_reduce(out)
        if reduced.data_ptr() != out.data_ptr():
            out.copy_(reduced)
    return out


def _build_decode_only_meta(m: Any, meta: MegaGDNPrefillMeta, ctx: Any) -> Any:
    """Build and cache shallow-copied decode/spec-only metadata for hybrid slice routing."""
    cache = getattr(ctx, "_megagdn_decode_meta_cache", None)
    if cache is None:
        cache = ctx._megagdn_decode_meta_cache = {}
    if id(m) in cache:
        return cache[id(m)]
    dm = copy(m)
    dm.num_prefills = dm.num_prefill_tokens = 0
    dm.non_spec_prefill_metadata = dm.prefill_query_start_loc = dm.prefill_state_indices = None
    dm.prefill_has_initial_state = dm.has_initial_state = dm.megagdn_meta = None
    dm._megagdn_in_native_decode = dm._megagdn_defer_connector_save = True
    if meta.is_hybrid_decode:
        n_dec, dm.num_actual_tokens = m.num_decodes, m.num_decode_tokens
        if m.non_spec_query_start_loc is not None:
            dm.non_spec_query_start_loc = m.non_spec_query_start_loc[: n_dec + 1]
        if m.non_spec_state_indices_tensor is not None:
            dm.non_spec_state_indices_tensor = m.non_spec_state_indices_tensor[:n_dec]
    elif meta.is_hybrid_spec:
        dm.num_decodes, dm.num_decode_tokens, dm.num_actual_tokens = 0, 0, m.num_spec_decode_tokens
        dm.non_spec_decode_metadata = dm.non_spec_query_start_loc = dm.non_spec_state_indices_tensor = None
        dm.spec_token_indx = dm.non_spec_token_indx = None
    cache[id(m)] = dm
    return dm


def prefill(
    layer: Any,
    x: Tensor,
    output: Tensor | None,
    m: Any,
    ctx: Any,
    run_native_decode_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> Tensor | None:
    """Run MegaGDN prefill for pure-prefill or contiguous hybrid batches, or return None."""
    meta: MegaGDNPrefillMeta | None = getattr(m, "megagdn_meta", None) if m is not None else None
    if not is_megagdn_available() or m is None or not m.num_prefill_tokens or meta is None:
        return None
    is_hybrid = meta.is_hybrid_decode or meta.is_hybrid_spec
    if meta.p_end > x.shape[0] or meta.d_end > x.shape[0] or (is_hybrid and run_native_decode_fn is None):
        return None
    if meta.is_hybrid_decode and (dec_m := getattr(m, "non_spec_decode_metadata", None)) is not None:
        if getattr(dec_m, "causal_conv1d", None) is not None:
            return None
    prep = _prepare_layer_state(layer, x, is_hybrid_spec=meta.is_hybrid_spec)
    if prep is None:
        return None
    shape, cv, hs, fw = prep
    h, _, v = shape
    t = meta.num_prefill_tokens
    tensors = (
        None if should_fallback_short_seq(v, meta.num_reqs, t) else _resolve_prefill_tensors(m, meta, x.device, ctx)
    )
    if tensors is None:
        return None

    from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector

    ok_out = output is not None and output.ndim == 2 and output.dtype == torch.bfloat16 and output.is_contiguous()
    in_place = ok_out and output is not None and output.shape[0] >= x.shape[0] and output.shape[1] == h
    out_buf = (
        output
        if (in_place and output is not None)
        else torch.empty((x.shape[0], h), dtype=torch.bfloat16, device=x.device)
    )
    if is_hybrid:
        dm, orig = _build_decode_only_meta(m, meta, ctx), ctx.attn_metadata[layer.prefix]
        ctx.attn_metadata[layer.prefix] = dm
        try:
            assert run_native_decode_fn is not None
            run_native_decode_fn(x[meta.d_start : meta.d_end], out_buf[meta.d_start : meta.d_end])
        finally:
            ctx.attn_metadata[layer.prefix] = orig
    else:
        wait_for_kv_layer_from_connector(layer.prefix)
    xp = x[meta.p_start : meta.p_end]
    xp = xp if xp.is_contiguous() else xp.contiguous()
    _run_core(layer, xp, out_buf[meta.p_start : meta.p_end], cv, hs, tensors, shape, fw)
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    num_actual = m.num_actual_tokens if is_hybrid else t
    if x.shape[0] > num_actual:
        out_buf[num_actual : x.shape[0]].zero_()
    if not in_place and output is not None:
        output[: x.shape[0]].copy_(out_buf)
    return out_buf[: x.shape[0]]
