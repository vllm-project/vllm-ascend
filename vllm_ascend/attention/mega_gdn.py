# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""FlashInfer MegaGDN decode (#181) integration for Qwen GDN RecoverSSM on Ascend A3."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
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
    if prev is not None and prev.shape == src.shape and prev.dtype == src.dtype and prev.device == src.device:
        if prev.data_ptr() != src.data_ptr():
            prev.copy_(src)
        return prev
    return src


def supports_mega_gdn(layer: Any) -> bool:
    """Return True when the GDN layer satisfies the FlashInfer #181 decode contract."""
    cfg = getattr(layer, "vllm_config", None)
    tp, nk, nv = getattr(layer, "tp_size", 1), getattr(layer, "num_k_heads", 0), getattr(layer, "num_v_heads", 0)
    if not aot.is_mega_gdn_decode_available(cfg) or not getattr(layer, "use_gdn_recoverssm", False) or tp <= 0:
        return False
    pcp = getattr(getattr(cfg, "parallel_config", None), "prefill_context_parallel_size", 1)
    geom = (getattr(layer, "hidden_size", 0), nk // tp, nv // tp)
    if pcp != 1 or nk % tp or nv % tp or geom not in aot.MEGA_GDN_DECODE_GEOMETRIES:
        return False
    if getattr(getattr(layer, "out_proj", None), "pcp_group", None) is not None or not hasattr(layer, "in_proj_qkvz"):
        return False
    dims = (getattr(layer, "head_k_dim", 0), getattr(layer, "head_v_dim", 0), getattr(layer, "conv_kernel_size", 0))
    bad = getattr(layer, "gqa_interleaved_layout", False) or getattr(layer, "disable_tp_for_ba_proj", False)
    if bad or hasattr(layer, "in_proj_qkv") or getattr(layer, "beta_scale", 1.0) != 1.0 or dims != (128, 128, 4):
        return False
    norm = getattr(layer, "norm", None)
    act = getattr(norm, "activation", "silu") if norm is not None else None
    ok_act = norm is not None and bool(getattr(norm, "norm_before_gate", True))
    ok_act = ok_act and (act == "silu" or (act == "sigmoid" and aot.supports_gate_activation()))
    mods = (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj, layer.conv1d)
    if not ok_act or any(getattr(m, "bias", None) is not None for m in mods):
        return False
    ccfg, kv = getattr(cfg, "cache_config", None), getattr(layer, "kv_cache", None)
    ok_cfg = getattr(getattr(cfg, "model_config", None), "dtype", torch.bfloat16) == torch.bfloat16
    ok_cfg = ok_cfg and getattr(ccfg, "mamba_cache_dtype", "auto") in ("auto", "bfloat16")
    ok_cfg = ok_cfg and getattr(ccfg, "mamba_ssm_cache_dtype", "auto") in ("auto", "bfloat16", "float32")
    if isinstance(kv, (tuple, list)) and len(kv) >= 3:
        ok_cfg = ok_cfg and kv[0].dtype == torch.bfloat16 and kv[1].dtype in _SSM_DTYPES
        ok_cfg = ok_cfg and kv[2].dtype == torch.float32
    return ok_cfg


def _pack_linear(
    mod: Any, in_features: int, out_features: int, prev: tuple[torch.Tensor, torch.Tensor | None] | None = None
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Pack BF16 [out, in] or W8A8 INT8 [in, out] weight for FlashInfer #181."""
    weight = getattr(mod, "weight", None)
    if weight is None or weight.is_meta:
        return None
    w = _nd(weight)
    prev_w, prev_s = prev if prev is not None else (None, None)
    if w.dtype == torch.int8:
        scale = getattr(mod, "weight_scale", None)
        if tuple(w.shape) != (in_features, out_features) or scale is None or scale.numel() != out_features:
            return None
        pad_in, pad_out = (-in_features) % 16, (-out_features) % 32
        if pad_in or pad_out:
            w = F.pad(w, (0, pad_out, 0, pad_in), value=0)
        nz = w.reshape(w.shape[0] // 16, 16, w.shape[1] // 32, 32).permute(2, 0, 1, 3).contiguous()
        return _copy_or_keep(prev_w, nz), _copy_or_keep(prev_s, _nd(scale).reshape(out_features).to(torch.bfloat16))
    if w.dtype == torch.bfloat16 and tuple(w.shape) == (out_features, in_features):
        return _copy_or_keep(prev_w, w), None
    return None


@torch.no_grad()
def _prepare_weights(layer: Any, *, refresh: bool = False) -> _Bundle | None:
    prev: _Bundle | None = getattr(layer, "_mega_gdn_weights", None)
    npu = getattr(torch, "npu", None)
    if (prev is not None and not refresh) or (npu and npu.is_available() and npu.is_current_stream_capturing()):
        return prev
    h, tp = int(layer.hidden_size), int(layer.tp_size)
    k, v = int(layer.num_k_heads) // tp, int(layer.num_v_heads) // tp
    z, c = v * 128, (2 * k + v) * 128
    projs = ((layer.in_proj_qkvz, h, c + z), (layer.in_proj_ba, h, 2 * v), (layer.out_proj, z, h))
    ps = [_pack_linear(m, i, o, (prev[0][n], prev[1][n]) if prev else None) for n, (m, i, o) in enumerate(projs)]
    conv_w = getattr(layer.conv1d, "base_layer", layer.conv1d).weight
    if any(p is None for p in ps) or conv_w.is_meta:
        return None
    conv_t = _nd(conv_w).reshape(c, 4).t().contiguous().bfloat16()
    t_src = (conv_t, _nd(layer.A_log).reshape(v).float(), _nd(layer.dt_bias).reshape(v).float())
    tail = tuple(
        _copy_or_keep(prev[0][3 + i] if prev else None, s)
        for i, s in enumerate((*t_src, _nd(layer.norm.weight).reshape(128).bfloat16()))
    )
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
    meta = (get_forward_context().attn_metadata or {}).get(layer.prefix)
    bundle, op = _prepare_weights(layer), aot.get_mega_gdn_decode_op()
    cmeta = getattr(getattr(meta, "spec_decode_metadata", None), "spec_causal_conv1d", None)
    kv = getattr(layer, "kv_cache", None)
    pure = bool(meta and getattr(meta, "num_spec_decodes", 0) > 0 and not getattr(meta, "num_prefills", 0))
    pure = pure and not getattr(meta, "num_decodes", 0) and getattr(layer.out_proj, "pcp_group", None) is None
    if pure and isinstance(kv, (tuple, list)) and len(kv) >= 3 and bundle and cmeta and op:
        ok_dt = kv[0].dtype == torch.bfloat16 and kv[1].dtype in _SSM_DTYPES and kv[2].dtype == torch.float32
        if hidden_states.ndim == 2 and hidden_states.dtype == torch.bfloat16 and ok_dt:
            loc = cmeta.query_start_loc
            ids = cmeta.cache_indices[:, 0] if cmeta.cache_indices.ndim == 2 else cmeta.cache_indices
            n, rows = int(loc.numel()) - 1, int(hidden_states.shape[0])
            actual, limit = getattr(meta, "num_actual_tokens", None), n * int(kv[2].shape[2])
            t = min(rows, limit) if actual is None else min(rows, int(actual), limit)
            if n > 0 and int(ids.numel()) == n and t > 0:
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


def _register_custom_ops() -> None:
    def _op(x: torch.Tensor, name: str) -> torch.Tensor:
        return _dispatch_gdn_forward(get_forward_context().no_compile_layers[name], x, None)

    def _out(x: torch.Tensor, out: torch.Tensor, name: str) -> None:
        _dispatch_gdn_forward(get_forward_context().no_compile_layers[name], x, out)

    reg, k = direct_register_custom_op, "PrivateUse1"
    reg("mega_gdn_forward", _op, mutates_args=[], fake_impl=lambda x, _: torch.empty_like(x), dispatch_key=k)
    reg("mega_gdn_forward_with_output", _out, mutates_args=["output"], fake_impl=lambda x, o, _: None, dispatch_key=k)


_register_custom_ops()


def mega_gdn_forward(layer: Any, hidden_states: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
    if output is not None:
        torch.ops.vllm.mega_gdn_forward_with_output(hidden_states, output, layer.prefix)
        return output[: hidden_states.shape[0]]
    return torch.ops.vllm.mega_gdn_forward(hidden_states, layer.prefix)
