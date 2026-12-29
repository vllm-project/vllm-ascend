# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""FlashInfer MegaGDN prefill fast path for Ascend A3.

Provides zero forward-time D2H synchronization (CPU build-time validation with
async H2D offsets), worker-level reusable static workspaces, fused Triton
gather/scatter kernels, direct C++ ``torch.ops.flashinfer_aclnn._execute``
dispatch, a multi-short-request gate for ``V >= 32``, and contiguous
hybrid-batch slice routing.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from typing import Any

import torch
from vllm.triton_utils import tl, triton

# Full checkpoint geometry (hidden_size, num_k_heads, num_v_heads) -> supported TP sizes.
SUPPORTED_TP_SIZES: dict[tuple[int, int, int], tuple[int, ...]] = {
    (2048, 16, 32): (1, 2, 4),
    (2560, 16, 48): (1, 2),
}

_NATIVE_WIDTHS = (1, 1, 1, 1, -1, 1, 1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1)
_NATIVE_EXEC: Any = None
_NATIVE_TOKEN: Any = None
_MEGAGDN_AVAILABLE: bool | None = None
_TRITON_PROPS_READY = False


@dataclass
class MegaGDNPrefillMeta:
    """CPU-prevalidated batch metadata attached once per step during metadata build."""

    valid: bool
    num_reqs: int
    num_prefill_tokens: int
    p_start: int
    p_end: int
    d_start: int
    d_end: int
    is_hybrid_decode: bool
    is_hybrid_spec: bool
    offsets_npu: torch.Tensor | None
    spec_token_indx_local: torch.Tensor | None = None
    empty_token_indx: torch.Tensor | None = None


@dataclass
class _MegaGDNWorkspace:
    r_max: int
    conv_ws_full: torch.Tensor
    ssm_ws_full: torch.Tensor
    dense_full: torch.Tensor
    conv_elems: int
    ssm_elems: int
    block_size: int
    conv_blocks: int
    total_blocks: int


# Worker-level reusable static workspaces keyed by (device, C, V).
_WS_CACHE: dict[tuple[torch.device, int, int], _MegaGDNWorkspace] = {}


def is_megagdn_available() -> bool:
    """Probe once whether FlashInfer PR #179 mega_gdn_prefill is installed."""
    global _MEGAGDN_AVAILABLE
    if _MEGAGDN_AVAILABLE is not None:
        return _MEGAGDN_AVAILABLE
    try:
        import flashinfer.aclnn._native as fi_native
        from flashinfer.qwen import mega_gdn_prefill

        params = inspect.signature(mega_gdn_prefill).parameters
        _MEGAGDN_AVAILABLE = (
            hasattr(fi_native, "_owners")
            and "qkvz_layout" in params
            and "validate_request_metadata" in params
            and "backend" in params
        )
    except Exception:
        _MEGAGDN_AVAILABLE = False
    return _MEGAGDN_AVAILABLE


def resolve_contiguous_slice(
    *,
    num_prefill_tokens: int,
    num_decodes: int,
    num_decode_tokens: int,
    num_spec_decodes: int,
    num_spec_decode_tokens: int,
    num_actual_tokens: int,
    prefill_query_start_loc_cpu: torch.Tensor | None,
    query_start_loc_cpu: torch.Tensor | None,
    spec_sequence_masks_cpu: torch.Tensor | None,
) -> tuple[torch.Tensor, int, int, int, int, bool, bool] | None:
    """Validate prefill offsets and resolve a contiguous prefill/decode split on CPU."""
    if prefill_query_start_loc_cpu is None or num_prefill_tokens <= 0:
        return None
    off_cpu = prefill_query_start_loc_cpu.to(dtype=torch.int32).contiguous()
    if (
        off_cpu.ndim != 1
        or off_cpu.numel() < 2
        or int(off_cpu[0]) != 0
        or int(off_cpu[-1]) != num_prefill_tokens
        or not bool((off_cpu.diff() > 0).all())
    ):
        return None

    num_reqs = int(off_cpu.numel() - 1)
    if num_decodes == 0 and num_spec_decodes == 0:
        if num_actual_tokens != num_prefill_tokens:
            return None
        return off_cpu, 0, num_prefill_tokens, 0, 0, False, False

    if num_decodes > 0 and num_spec_decodes == 0 and spec_sequence_masks_cpu is None:
        if (
            query_start_loc_cpu is None
            or num_decodes >= query_start_loc_cpu.numel()
            or int(query_start_loc_cpu[num_decodes]) != num_decode_tokens
            or num_decode_tokens + num_prefill_tokens != num_actual_tokens
        ):
            return None
        return off_cpu, num_decode_tokens, num_actual_tokens, 0, num_decode_tokens, True, False

    if num_spec_decodes > 0 and num_decodes == 0 and spec_sequence_masks_cpu is not None:
        if query_start_loc_cpu is None or num_spec_decode_tokens + num_prefill_tokens != num_actual_tokens:
            return None
        pref_rows = (~spec_sequence_masks_cpu).nonzero(as_tuple=True)[0]
        if pref_rows.numel() != num_reqs:
            return None
        r0 = int(pref_rows[0])
        r1 = int(pref_rows[-1])
        if (r1 - r0 + 1) != num_reqs or (r0 != 0 and r1 != int(spec_sequence_masks_cpu.numel()) - 1):
            return None
        p_start = int(query_start_loc_cpu[r0])
        p_end = int(query_start_loc_cpu[r1 + 1])
        if p_end - p_start != num_prefill_tokens:
            return None
        expected_off = (query_start_loc_cpu[r0 : r1 + 2] - p_start).to(dtype=torch.int32)
        if not bool(torch.equal(expected_off, off_cpu)):
            return None
        d_start, d_end = (p_end, num_actual_tokens) if p_start == 0 else (0, p_start)
        if d_end - d_start != num_spec_decode_tokens:
            return None
        return off_cpu, p_start, p_end, d_start, d_end, False, True

    return None


def _nd_init_only(x: torch.Tensor) -> torch.Tensor:
    """Format-cast to ACL_FORMAT_ND (2) once during weight pack or workspace allocation."""
    if x.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(x) != 2:
            x = torch_npu.npu_format_cast(x, 2)
    return x.contiguous()


def _ensure_triton_ready() -> None:
    global _TRITON_PROPS_READY
    if not _TRITON_PROPS_READY:
        with suppress(Exception):
            from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

            init_device_properties_triton()
        _TRITON_PROPS_READY = True


@triton.jit
def _fused_gather_conv_ssm_kernel(
    conv_cache_ptr,
    ssm_cache_ptr,
    conv_ws_ptr,
    ssm_ws_ptr,
    slots_ptr,
    warm_ptr,
    conv_stride0,
    ssm_stride0,
    conv_elems,
    ssm_elems,
    cache_cap,
    conv_blocks,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0)
    blk = tl.program_id(1)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    is_warm = tl.load(warm_ptr + r) != 0
    valid_slot = (slot >= 0) & (slot < cache_cap)
    do_load = is_warm & valid_slot

    if blk < conv_blocks:
        c_offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        c_mask = c_offs < conv_elems
        dst_c = r.to(tl.int64) * conv_elems + c_offs
        src_c = slot * conv_stride0 + c_offs
        c_vals = tl.load(conv_cache_ptr + src_c, mask=c_mask & do_load, other=0.0).to(tl.bfloat16)
        tl.store(conv_ws_ptr + dst_c, c_vals, mask=c_mask)
    else:
        s_offs = (blk - conv_blocks) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        s_mask = s_offs < ssm_elems
        dst_s = r.to(tl.int64) * ssm_elems + s_offs
        src_s = slot * ssm_stride0 + s_offs
        s_vals = tl.load(ssm_cache_ptr + src_s, mask=s_mask & do_load, other=0.0).to(tl.float32)
        tl.store(ssm_ws_ptr + dst_s, s_vals, mask=s_mask)


@triton.jit
def _fused_scatter_conv_ssm_kernel(
    conv_cache_ptr,
    ssm_cache_ptr,
    conv_ws_ptr,
    ssm_ws_ptr,
    slots_ptr,
    conv_stride0,
    ssm_stride0,
    conv_elems,
    ssm_elems,
    cache_cap,
    conv_blocks,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0)
    blk = tl.program_id(1)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    valid_slot = (slot >= 0) & (slot < cache_cap)
    if not valid_slot:
        return

    if blk < conv_blocks:
        c_offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        c_mask = c_offs < conv_elems
        src_c = r.to(tl.int64) * conv_elems + c_offs
        dst_c = slot * conv_stride0 + c_offs
        c_vals = tl.load(conv_ws_ptr + src_c, mask=c_mask, other=0.0)
        tl.store(conv_cache_ptr + dst_c, c_vals, mask=c_mask)
    else:
        s_offs = (blk - conv_blocks) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        s_mask = s_offs < ssm_elems
        src_s = r.to(tl.int64) * ssm_elems + s_offs
        dst_s = slot * ssm_stride0 + s_offs
        s_vals = tl.load(ssm_ws_ptr + src_s, mask=s_mask, other=0.0)
        tl.store(ssm_cache_ptr + dst_s, s_vals.to(ssm_cache_ptr.dtype.element_ty), mask=s_mask)


def _get_workspace(device: torch.device, c: int, v: int, r_needed: int) -> _MegaGDNWorkspace:
    key = (device, c, v)
    ws = _WS_CACHE.get(key)
    if ws is not None and ws.r_max >= r_needed:
        return ws
    r_max = max(64, r_needed)
    if ws is not None:
        r_max = max(ws.r_max * 2, r_needed)
    conv_elems = 3 * c
    ssm_elems = v * 128 * 128
    block_size = 4096
    conv_blocks = (conv_elems + block_size - 1) // block_size
    ssm_blocks = (ssm_elems + block_size - 1) // block_size
    ws = _MegaGDNWorkspace(
        r_max=r_max,
        conv_ws_full=_nd_init_only(torch.zeros((r_max, 3, c), dtype=torch.bfloat16, device=device)),
        ssm_ws_full=_nd_init_only(torch.zeros((r_max, v, 128, 128), dtype=torch.float32, device=device)),
        dense_full=_nd_init_only(torch.arange(r_max, dtype=torch.int32, device=device)),
        conv_elems=conv_elems,
        ssm_elems=ssm_elems,
        block_size=block_size,
        conv_blocks=conv_blocks,
        total_blocks=conv_blocks + ssm_blocks,
    )
    _WS_CACHE[key] = ws
    return ws


def _ensure_native_binding(
    weights: tuple[torch.Tensor | None, ...],
    shape: tuple[int, int, int],
    eps: float,
    device: torch.device,
) -> tuple[Any, Any]:
    """Bind direct C++ torch.ops.flashinfer_aclnn._execute.default handle once per worker."""
    global _NATIVE_EXEC, _NATIVE_TOKEN
    if _NATIVE_TOKEN is not None and _NATIVE_EXEC is not None:
        return _NATIVE_EXEC, _NATIVE_TOKEN

    import flashinfer.aclnn._native as fi_native
    from flashinfer.qwen import mega_gdn_prefill

    h, k, v = shape
    c = (2 * k + v) * 128
    ws = _get_workspace(device, c, v, 1)
    before_keys = set(fi_native._owners.keys())

    tmp_x = _nd_init_only(torch.zeros((16, h), dtype=torch.bfloat16, device=device))
    tmp_out = _nd_init_only(torch.empty((16, h), dtype=torch.bfloat16, device=device))
    tmp_warm = torch.zeros((1,), dtype=torch.bool, device=device)
    tmp_off = torch.tensor([0, 16], dtype=torch.int32, device=device)
    mega_gdn_prefill(
        tmp_x,
        *weights,
        ws.conv_ws_full[:1],
        ws.ssm_ws_full[:1],
        ws.dense_full[:1],
        tmp_warm,
        tmp_off,
        num_k_heads=k,
        num_v_heads=v,
        qkvz_layout="flat_sigmoid",
        eps=eps,
        out=tmp_out,
        backend="ascendc",
        validate_request_metadata=False,
    )
    new_keys = set(fi_native._owners.keys()) - before_keys
    if len(new_keys) == 1:
        token = next(iter(new_keys))
    else:
        token = None
        for tk, owner in fi_native._owners.items():
            if "mega_gdn_prefill" in repr(owner).lower() or "megagdnprefill" in repr(owner).lower():
                token = tk
                break
        if token is None:
            token = next(iter(fi_native._owners.keys()))

    _NATIVE_TOKEN = token
    _NATIVE_EXEC = torch.ops.flashinfer_aclnn._execute.default
    return _NATIVE_EXEC, _NATIVE_TOKEN


def geometry(layer: Any, h: int) -> tuple[int, int, int] | None:
    """Return local (H, K, V) when the layer matches a supported FlashInfer geometry."""
    tp = layer.tp_size
    if tp not in SUPPORTED_TP_SIZES.get((h, layer.num_k_heads, layer.num_v_heads), ()):
        return None
    if (layer.head_k_dim, layer.head_v_dim, layer.conv_kernel_size) != (128, 128, 4):
        return None
    if layer.gqa_interleaved_layout or layer.beta_scale != 1 or layer.norm.activation != "sigmoid":
        return None
    if not hasattr(layer, "in_proj_qkvz") or hasattr(layer, "in_proj_qkv"):
        return None
    if any(
        getattr(mod, "bias", None) is not None or getattr(mod, "custom_op", None) is not None
        for mod in (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj)
    ):
        return None
    if getattr(layer.out_proj, "pcp_group", None) is not None:
        return None
    if getattr(layer, "_ascend_internal_checkpoint_enabled", False) and layer._exports_checkpoints:
        return None
    return h, layer.num_k_heads // tp, layer.num_v_heads // tp


def pack(layer: Any, shape: tuple[int, int, int]) -> tuple[torch.Tensor | None, ...] | None:
    """Prepare ND weight views once without mutating native FRACTAL_NZ weights.

    Ascend W8A8_DYNAMIC already transposes QKVZ to [H, C + Z], while BF16
    projections remain [out, in]. Square [2048, 2048] out_proj weights (such as
    Qwen4 TP2) are never inferred or transposed by shape.
    """
    h, k, v = shape
    z = v * 128
    c = (2 * k + v) * 128
    q = layer.in_proj_qkvz
    q_scale = getattr(q, "weight_scale", None)
    ba, out = layer.in_proj_ba.weight, layer.out_proj.weight
    if (
        q.weight.dtype != torch.int8
        or q.weight.shape != (h, c + z)
        or q_scale is None
        or q_scale.numel() != c + z
        or ba.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or ba.shape != (2 * v, h)
        or out.shape != (h, z)
    ):
        return None
    return (
        _nd_init_only(q.weight),
        _nd_init_only(q_scale.reshape(-1).bfloat16()),
        _nd_init_only(ba),
        None,
        _nd_init_only(layer.conv1d.weight.reshape(c, 4).t().bfloat16()),
        _nd_init_only(layer.A_log.float()),
        _nd_init_only(layer.dt_bias.float()),
        _nd_init_only(layer.norm.weight.bfloat16()),
        _nd_init_only(out),
        None,
    )


def should_fallback_short_seq(v: int, num_reqs: int, num_prefill_tokens: int) -> bool:
    """Fallback on V >= 32 (e.g. TP1) when many short prefill requests hurt fused throughput."""
    return v >= 32 and num_reqs > 32 and (num_prefill_tokens / num_reqs) < 256


def _prepare_layer_state(
    layer: Any,
    x: torch.Tensor,
) -> tuple[tuple[int, int, int], int, torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...]] | None:
    """Validate geometry, kv_cache, and pack weights once (zero D2H syncs)."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        return None
    shape = getattr(layer, "_megagdn_shape", None)
    if shape is None:
        shape = geometry(layer, x.shape[-1])
        if shape is None:
            return None
        layer._megagdn_shape = shape
    if len(layer.kv_cache) != 2:
        return None
    cv, hs = layer.kv_cache
    _, k, v = shape
    c = (2 * k + v) * 128
    if (
        cv.dtype != torch.bfloat16
        or hs.dtype not in (torch.float32, torch.bfloat16)
        or cv.ndim != 3
        or cv.shape[1] < 3
        or cv.shape[2] != c
        or hs.shape[1:] != (v, 128, 128)
    ):
        return None
    weights = getattr(layer, "_megagdn_weights", None)
    if weights is None:
        weights = pack(layer, shape)
        if weights is None:
            return None
        layer._megagdn_weights = weights
        layer._megagdn_flat_weights = (
            weights[0],
            weights[1],
            weights[2],
            weights[4],
            weights[5],
            weights[6],
            weights[7],
            weights[8],
        )
        layer._megagdn_attrs = [k, v, "flat_sigmoid", float(layer.layer_norm_epsilon), 3 * c, v * 128 * 128]
    return shape, c, cv, hs, weights


def _resolve_prefill_tensors(
    m: Any,
    meta: MegaGDNPrefillMeta,
    device: torch.device,
    context: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fetch pre-placed NPU slots, offsets, and warm flags without D2H syncs."""
    slots = m.prefill_state_indices
    warm = m.prefill_has_initial_state
    offsets = meta.offsets_npu if meta.offsets_npu is not None else m.prefill_query_start_loc
    if slots is None or warm is None or offsets is None:
        return None
    if slots.dtype != torch.int32 or not slots.is_contiguous():
        cache = getattr(context, "_megagdn_slots_cache", None)
        if cache is None:
            cache = context._megagdn_slots_cache = {}
        sk = id(slots)
        if sk not in cache:
            cache[sk] = slots.to(device=device, dtype=torch.int32).contiguous()
        slots = cache[sk]
    if warm.dtype != torch.bool or not warm.is_contiguous():
        warm = warm.to(device=device, dtype=torch.bool).contiguous()
    return slots, offsets, warm


def _run_core(
    layer: Any,
    x_slice: torch.Tensor,
    out_slice: torch.Tensor,
    cv: torch.Tensor,
    hs: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
    warm: torch.Tensor,
    shape: tuple[int, int, int],
    c: int,
    r_reqs: int,
    weights: tuple[torch.Tensor | None, ...],
) -> torch.Tensor:
    """Execute fused Triton gather, direct C++ MegaGDN kernel, and fused Triton scatter."""
    _ensure_triton_ready()
    _, _, v = shape
    ws = _get_workspace(x_slice.device, c, v, r_reqs)
    native_exec, native_token = _ensure_native_binding(weights, shape, float(layer.layer_norm_epsilon), x_slice.device)

    conv_ws = ws.conv_ws_full[:r_reqs]
    ssm_ws = ws.ssm_ws_full[:r_reqs]
    dense = ws.dense_full[:r_reqs]
    cv3 = cv[:, :3]
    cache_cap = min(cv.shape[0], hs.shape[0])
    grid = (r_reqs, ws.total_blocks)

    _fused_gather_conv_ssm_kernel[grid](
        cv3,
        hs,
        conv_ws,
        ssm_ws,
        slots,
        warm,
        cv3.stride(0),
        hs.stride(0),
        ws.conv_elems,
        ws.ssm_elems,
        cache_cap,
        ws.conv_blocks,
        BLOCK_SIZE=ws.block_size,
    )

    fw = layer._megagdn_flat_weights
    flat_inputs = [
        x_slice,
        fw[0],
        fw[1],
        fw[2],
        fw[3],
        fw[4],
        fw[5],
        fw[6],
        fw[7],
        conv_ws,
        ssm_ws,
        dense,
        warm,
        offsets,
    ]
    native_exec(native_token, flat_inputs, [out_slice], layer._megagdn_attrs, _NATIVE_WIDTHS)

    _fused_scatter_conv_ssm_kernel[grid](
        cv3,
        hs,
        conv_ws,
        ssm_ws,
        slots,
        cv3.stride(0),
        hs.stride(0),
        ws.conv_elems,
        ws.ssm_elems,
        cache_cap,
        ws.conv_blocks,
        BLOCK_SIZE=ws.block_size,
    )

    if layer.tp_size > 1 and layer.out_proj.reduce_results:
        from vllm.distributed import tensor_model_parallel_all_reduce

        reduced = tensor_model_parallel_all_reduce(out_slice)
        if reduced.data_ptr() != out_slice.data_ptr():
            out_slice.copy_(reduced)
    return out_slice


def _build_decode_only_meta(m: Any, meta: MegaGDNPrefillMeta, context: Any) -> Any:
    """Build and cache shallow-copied decode/spec-only metadata for hybrid slice routing."""
    cache = getattr(context, "_megagdn_decode_meta_cache", None)
    if cache is None:
        cache = context._megagdn_decode_meta_cache = {}
    key = id(m)
    cached = cache.get(key)
    if cached is not None:
        return cached

    dm = copy(m)
    dm.num_prefills = 0
    dm.num_prefill_tokens = 0
    dm.non_spec_prefill_metadata = None
    dm.prefill_query_start_loc = None
    dm.prefill_state_indices = None
    dm.prefill_has_initial_state = None
    dm.has_initial_state = None
    dm.megagdn_meta = None
    dm._megagdn_in_native_decode = True
    dm._megagdn_defer_connector_save = True

    if meta.is_hybrid_decode:
        n_dec = m.num_decodes
        dm.num_actual_tokens = m.num_decode_tokens
        if m.non_spec_query_start_loc is not None:
            dm.non_spec_query_start_loc = m.non_spec_query_start_loc[: n_dec + 1]
        if m.non_spec_state_indices_tensor is not None:
            dm.non_spec_state_indices_tensor = m.non_spec_state_indices_tensor[:n_dec]
    elif meta.is_hybrid_spec:
        dm.num_decodes = 0
        dm.num_decode_tokens = 0
        dm.num_actual_tokens = m.num_spec_decode_tokens
        dm.non_spec_decode_metadata = None
        dm.non_spec_query_start_loc = None
        dm.non_spec_state_indices_tensor = None
        dm.spec_token_indx = meta.spec_token_indx_local
        dm.non_spec_token_indx = meta.empty_token_indx

    cache[key] = dm
    return dm


def prefill(
    layer: Any,
    x: torch.Tensor,
    output: torch.Tensor | None,
    m: Any,
    context: Any,
    run_native_decode_fn: Callable[[torch.Tensor, torch.Tensor, Any], torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Run MegaGDN prefill for pure-prefill or contiguous hybrid batches, or return None."""
    if not is_megagdn_available() or m is None or not m.num_prefill_tokens:
        return None
    meta: MegaGDNPrefillMeta | None = getattr(m, "megagdn_meta", None)
    if meta is None or not meta.valid:
        return None
    if meta.p_end > x.shape[0] or meta.d_end > x.shape[0]:
        return None

    is_hybrid = meta.is_hybrid_decode or meta.is_hybrid_spec
    if is_hybrid and run_native_decode_fn is None:
        return None

    prep = _prepare_layer_state(layer, x)
    if prep is None:
        return None
    shape, c, cv, hs, weights = prep
    h, _, v = shape
    t = meta.num_prefill_tokens

    if should_fallback_short_seq(v, meta.num_reqs, t):
        return None

    tensors = _resolve_prefill_tensors(m, meta, x.device, context)
    if tensors is None:
        return None
    slots, offsets, warm = tensors

    from vllm_ascend.attention.utils import (
        maybe_save_kv_layer_to_connector,
        wait_for_kv_layer_from_connector,
    )

    if (
        output is not None
        and output.ndim == 2
        and output.dtype == torch.bfloat16
        and output.is_contiguous()
        and output.shape[0] >= x.shape[0]
        and output.shape[1] == h
    ):
        out_buf = output
        alloc_out = False
    else:
        out_buf = torch.empty((x.shape[0], h), dtype=torch.bfloat16, device=x.device)
        alloc_out = True

    if not is_hybrid:
        wait_for_kv_layer_from_connector(layer.prefix)
        x_slice = x[:t] if x.is_contiguous() else x[:t].contiguous()
        out_slice = out_buf[:t]
        _run_core(layer, x_slice, out_slice, cv, hs, slots, offsets, warm, shape, c, meta.num_reqs, weights)
        maybe_save_kv_layer_to_connector(layer.prefix, [])
        if x.shape[0] > t:
            out_buf[t : x.shape[0]].zero_()
        if alloc_out and output is not None:
            output[: x.shape[0]].copy_(out_buf)
        return out_buf[: x.shape[0]]

    dm = _build_decode_only_meta(m, meta, context)
    x_dec = x[meta.d_start : meta.d_end]
    out_dec = out_buf[meta.d_start : meta.d_end]
    attn_meta_dict = context.attn_metadata
    orig_meta = attn_meta_dict[layer.prefix]
    attn_meta_dict[layer.prefix] = dm
    try:
        assert run_native_decode_fn is not None
        run_native_decode_fn(x_dec, out_dec, dm)
    finally:
        attn_meta_dict[layer.prefix] = orig_meta

    x_pref = x[meta.p_start : meta.p_end]
    if not x_pref.is_contiguous():
        x_pref = x_pref.contiguous()
    out_pref = out_buf[meta.p_start : meta.p_end]
    _run_core(layer, x_pref, out_pref, cv, hs, slots, offsets, warm, shape, c, meta.num_reqs, weights)

    maybe_save_kv_layer_to_connector(layer.prefix, [])
    num_actual = m.num_actual_tokens
    if x.shape[0] > num_actual:
        out_buf[num_actual : x.shape[0]].zero_()
    if alloc_out and output is not None:
        output[: x.shape[0]].copy_(out_buf)
    return out_buf[: x.shape[0]]
