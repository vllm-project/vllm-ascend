# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""FlashInfer MegaGDN decode (#181) integration for Qwen GDN RecoverSSM on Ascend A3."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.models.common.ops.fused_norm_quant import get_ascend_input_quant_key
from vllm_ascend.ops import mega_gdn_decode_aot as aot

_Bundle = tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor | None, ...], str | None]
_SSM_DTYPES = (torch.bfloat16, torch.float32)


def _nd(t: torch.Tensor) -> torch.Tensor:
    t = t.detach()
    if t.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(t) not in (0, 2):
            t = torch_npu.npu_format_cast(t, 2)
    return t.contiguous()


def _copy_or_keep(prev: torch.Tensor | None, src: torch.Tensor) -> torch.Tensor:
    if prev is not None and (prev.shape, prev.dtype, prev.device) == (src.shape, src.dtype, src.device):
        if prev.data_ptr() != src.data_ptr():
            prev.copy_(src)
        return prev
    return src


def _is_npu_capturing() -> bool:
    npu = getattr(torch, "npu", None)
    return bool(npu and npu.is_available() and npu.is_current_stream_capturing())


def _has_valid_recoverssm_cache(kv: Any) -> bool:
    return (
        isinstance(kv, (tuple, list))
        and len(kv) >= 3
        and all(isinstance(t, torch.Tensor) and t.numel() > 0 for t in kv[:3])
        and kv[0].dtype == torch.bfloat16
        and kv[1].dtype in _SSM_DTYPES
        and kv[2].dtype == torch.float32
    )


def _proj_supported(mod: Any) -> bool:
    w = getattr(mod, "weight", None)
    if w is None or getattr(mod, "bias", None) is not None or getattr(mod, "custom_op", None) is not None:
        return False
    if w.dtype == torch.bfloat16:
        return isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod)
    return w.dtype == torch.int8 and get_ascend_input_quant_key(mod) == kInt8DynamicTokenSym


def supports_mega_gdn(layer: Any) -> bool:
    cfg = getattr(layer, "vllm_config", None)
    tp, nk, nv = getattr(layer, "tp_size", 1), getattr(layer, "num_k_heads", 0), getattr(layer, "num_v_heads", 0)
    pcp = getattr(getattr(cfg, "parallel_config", None), "prefill_context_parallel_size", 1)
    if not aot.is_mega_gdn_decode_available(cfg) or not getattr(layer, "use_gdn_recoverssm", False):
        return False
    if getattr(cfg, "lora_config", None) is not None or pcp != 1 or tp <= 0 or nk % tp or nv % tp:
        return False
    lv = nv // tp
    dims = (getattr(layer, "head_k_dim", 0), getattr(layer, "head_v_dim", 0), getattr(layer, "conv_kernel_size", 0))
    projs = tuple(getattr(layer, n, None) for n in ("in_proj_qkvz", "in_proj_ba", "out_proj"))
    ok = (getattr(layer, "hidden_size", 0), nk // tp, lv) in aot.MEGA_GDN_DECODE_GEOMETRIES and dims == (128, 128, 4)
    bad_f = getattr(layer, "gqa_interleaved_layout", False) or getattr(layer, "disable_tp_for_ba_proj", False)
    if not ok or bad_f or hasattr(layer, "in_proj_qkv") or getattr(layer, "beta_scale", 1.0) != 1.0:
        return False
    if getattr(projs[2], "pcp_group", None) is not None or getattr(getattr(layer, "conv1d", None), "bias", None):
        return False
    norm, a_log, dt_b = getattr(layer, "norm", None), getattr(layer, "A_log", None), getattr(layer, "dt_bias", None)
    act, nw = getattr(norm, "activation", "silu"), getattr(norm, "weight", None)
    if norm is None or nw is None or a_log is None or dt_b is None or not all(_proj_supported(m) for m in projs):
        return False
    ok = bool(getattr(norm, "norm_before_gate", True)) and getattr(norm, "bias", None) is None
    ok = ok and getattr(norm, "group_size", None) in (None, 128) and int(nw.numel()) == 128
    ok = ok and int(a_log.numel()) == lv and int(dt_b.numel()) == lv
    ok = ok and (act == "silu" or (act == "sigmoid" and aot.supports_gate_activation()))
    ccfg, kv = getattr(cfg, "cache_config", None), getattr(layer, "kv_cache", None)
    ok = ok and getattr(getattr(cfg, "model_config", None), "dtype", torch.bfloat16) == torch.bfloat16
    ok = ok and getattr(ccfg, "mamba_cache_dtype", "auto") in ("auto", "bfloat16")
    ok = ok and getattr(ccfg, "mamba_ssm_cache_dtype", "auto") in ("auto", "bfloat16", "float32")
    if isinstance(kv, (tuple, list)) and any(isinstance(t, torch.Tensor) and t.numel() > 0 for t in kv):
        ok = ok and _has_valid_recoverssm_cache(kv)
    return ok


def _pack_linear(
    mod: Any, in_features: int, out_features: int, prev: tuple[torch.Tensor, torch.Tensor | None] | None = None
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    weight = getattr(mod, "weight", None)
    if weight is None or weight.is_meta:
        return None
    w, (prev_w, prev_s) = _nd(weight), prev if prev is not None else (None, None)
    if w.dtype == torch.int8:
        scale = getattr(mod, "weight_scale", None)
        if tuple(w.shape) != (in_features, out_features) or scale is None or scale.numel() != out_features:
            return None
        pad_in, pad_out = (-in_features) % 16, (-out_features) % 32
        w = F.pad(w, (0, pad_out, 0, pad_in), value=0) if (pad_in or pad_out) else w
        nz = w.reshape(w.shape[0] // 16, 16, w.shape[1] // 32, 32).permute(2, 0, 1, 3).contiguous()
        return _copy_or_keep(prev_w, nz), _copy_or_keep(prev_s, _nd(scale).reshape(out_features).to(torch.bfloat16))
    if w.dtype == torch.bfloat16 and tuple(w.shape) == (out_features, in_features):
        return _copy_or_keep(prev_w, w), None
    return None


@torch.no_grad()
def _prepare_weights(layer: Any, *, refresh: bool = False) -> _Bundle | None:
    prev: _Bundle | None = getattr(layer, "_mega_gdn_weights", None)
    if (prev is not None and not refresh) or _is_npu_capturing():
        return prev
    from vllm_ascend.attention.gdn import _get_packed_conv_weights

    h, tp = int(layer.hidden_size), int(layer.tp_size)
    k, v = int(layer.num_k_heads) // tp, int(layer.num_v_heads) // tp
    z, c = v * 128, (2 * k + v) * 128
    projs = ((layer.in_proj_qkvz, h, c + z), (layer.in_proj_ba, h, 2 * v), (layer.out_proj, z, h))
    ps = [_pack_linear(m, i, o, (prev[0][n], prev[1][n]) if prev else None) for n, (m, i, o) in enumerate(projs)]
    conv_w = _get_packed_conv_weights(layer)
    if any(p is None for p in ps) or conv_w.is_meta:
        return None
    a_dt = (_nd(layer.A_log).reshape(v).float(), _nd(layer.dt_bias).reshape(v).float())
    t_src = (_nd(conv_w).bfloat16(), *a_dt, _nd(layer.norm.weight).reshape(128).bfloat16())
    tail = tuple(_copy_or_keep(prev[0][3 + i] if prev else None, s) for i, s in enumerate(t_src))
    gate = getattr(layer.norm, "activation", "silu") if aot.supports_gate_activation() else None
    ws, ss = tuple(p[0] for p in ps if p is not None), tuple(p[1] for p in ps if p is not None)
    layer._mega_gdn_weights = ((*ws, *tail), ss, gate)
    return layer._mega_gdn_weights


@torch.no_grad()
def refresh_mega_gdn_weights(model: Any) -> None:
    for layer in model.modules() if callable(getattr(model, "modules", None)) else ():
        if getattr(layer, "_use_mega_gdn", False):
            _prepare_weights(layer, refresh=True)


def _dispatch_gdn_forward(layer: Any, hidden_states: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
    ctx = get_forward_context()
    meta = (ctx.attn_metadata or {}).get(layer.prefix)
    bundle, op = _prepare_weights(layer), aot.get_mega_gdn_decode_op()
    cmeta = getattr(getattr(meta, "spec_decode_metadata", None), "spec_causal_conv1d", None)
    kv, capturing = getattr(layer, "kv_cache", None), bool(getattr(ctx, "capturing", False)) or _is_npu_capturing()
    pure = bool(meta and getattr(meta, "num_spec_decodes", 0) > 0 and not getattr(meta, "num_prefills", 0))
    pure = pure and not getattr(meta, "num_decodes", 0) and getattr(meta, "checkpoint", None) is None
    if pure and getattr(layer.out_proj, "pcp_group", None) is None and isinstance(kv, (tuple, list)):
        ok_in = _has_valid_recoverssm_cache(kv) and hidden_states.ndim == 2 and hidden_states.dtype == torch.bfloat16
        if ok_in and bundle and cmeta and op:
            loc = cmeta.query_start_loc
            ids = cmeta.cache_indices[:, 0] if cmeta.cache_indices.ndim == 2 else cmeta.cache_indices
            n, rows = int(loc.numel()) - 1, int(hidden_states.shape[0])
            actual, limit = getattr(meta, "num_actual_tokens", None), n * int(kv[2].shape[2])
            t = min(rows, limit) if actual is None else min(rows, int(actual), limit)
            if n > 0 and int(ids.numel()) == n and t > 0 and (not capturing or t == rows):
                wait_for_kv_layer_from_connector(layer.prefix)
                args, sc, gate = bundle
                eps = float(getattr(layer.norm, "eps", getattr(layer, "layer_norm_epsilon", 1e-6)))
                kw: dict[str, Any] = {"qkvz_scale": sc[0], "ba_scale": sc[1], "o_scale": sc[2], "gated_eps": eps}
                kw.update({"backend": "ascendc", **({"gate_activation": gate} if gate is not None else {})})
                x_in, loc_in, ids_in = hidden_states[:t].contiguous(), loc.contiguous(), ids.reshape(-1).contiguous()
                y = op(x_in, *args, kv[0], kv[1], kv[2], loc_in, ids_in, **kw)
                maybe_save_kv_layer_to_connector(layer.prefix, [])
                if getattr(layer, "tp_size", 1) > 1 and getattr(layer.out_proj, "reduce_results", True):
                    y = tensor_model_parallel_all_reduce(y)
                if output is None and t == rows:
                    return y
                dst = hidden_states.new_zeros((rows, y.shape[-1]), dtype=y.dtype) if output is None else output[:rows]
                dst[:t].copy_(y)
                dst[t:].zero_()
                return dst
    from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention

    return AscendGatedDeltaNetAttention.forward(layer, hidden_states, output)


def _op(x: torch.Tensor, name: str) -> torch.Tensor:
    return _dispatch_gdn_forward(get_forward_context().no_compile_layers[name], x, None)


def _fake(x: torch.Tensor, name: str) -> torch.Tensor:
    return torch.empty_like(x)


@eager_break_during_capture
def _out(x: torch.Tensor, output: torch.Tensor, name: str) -> None:
    _dispatch_gdn_forward(get_forward_context().no_compile_layers[name], x, output)


def _fake_out(x: torch.Tensor, output: torch.Tensor, name: str) -> None:
    return None


direct_register_custom_op("mega_gdn_decode", _op, mutates_args=[], fake_impl=_fake, dispatch_key="PrivateUse1")
direct_register_custom_op(
    "mega_gdn_decode_with_output", _out, mutates_args=["output"], fake_impl=_fake_out, dispatch_key="PrivateUse1"
)


def mega_gdn_forward(self: Any, hidden_states: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
    mode = getattr(getattr(getattr(self, "vllm_config", None), "compilation_config", None), "cudagraph_mode", None)
    if not (mode is not None and mode.requires_piecewise_compilation()) and output is None:
        return torch.ops.vllm.mega_gdn_decode(hidden_states, self.prefix)
    out_buf = torch.empty_like(hidden_states) if output is None else output
    torch.ops.vllm.mega_gdn_decode_with_output(hidden_states, out_buf, self.prefix)
    return out_buf[: hidden_states.shape[0]] if output is not None else out_buf
