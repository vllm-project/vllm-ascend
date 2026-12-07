# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Pure vector-core 3-in-1 fused linear attention decode kernel bridge for Ascend 910C.

Fuses causal 1D convolution with Sigmoid Linear Unit activation, recurrent linear
attention state update, and gated root mean square output normalization into one
vector-core launch with zero intermediate global-memory round trips.
"""

from __future__ import annotations

import contextlib
import math
import struct
import types
from typing import Any

import torch
import torch.nn.modules.module as _torch_nn_module
from vllm.forward_context import get_forward_context

import vllm_ascend.utils as ascend_utils
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

_MAX_H = 64
_K = 128
_V = 128
_WIDTH = 4
_HIST_LEN = 3
# Physical dispatch window: fused 3-in-1 vector kernel owns full V=128 per (b, h) task
# and wins in the low-latency sweet spot (B * H <= 64, e.g. B <= 4 at TP=4/H=16,
# B <= 8 at TP=8/H=8, B <= 16 at TP=16/H=4, B <= 2 at TP=2/H=32, B <= 1 at TP=1/H=64);
# larger batches hand off automatically to the separate conv1d + recurrent + o_norm path.
_KERNEL_MAX_B = 32
_KERNEL_MAX_T = 256
_SWEET_SPOT_BH_TASKS = 64
_MAX_SEQ_LEN_PER_REQ = 4
_MAX_META_IDX = 256
_MAX_DMA_GAP_BF16_ELEMS = 0xFFFFFFFF // 2
_FLT_MIN = 1.1754943508222875e-38

_AIV_CORES_CACHE: dict[int, int] = {}
_IS_A3_CACHE: dict[int, bool] = {}


def model_uses_glm5next_kda(model_config: Any) -> bool:
    """Return True if ``model_config`` describes a GLM5Next model with KDA linear attention layers."""
    if model_config is None:
        return False
    hf_text_cfg = getattr(model_config, "hf_text_config", None)
    if hf_text_cfg is None:
        hf_cfg = getattr(model_config, "hf_config", None)
        hf_text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
    if hf_text_cfg is None:
        return False
    model_type = getattr(hf_text_cfg, "model_type", None)
    layer_types = getattr(hf_text_cfg, "layer_types", None)
    return (
        model_type in ("glm5_next", "glm5_next_text") and layer_types is not None and "linear_attention" in layer_types
    )


def _max_batch_for_heads(num_heads: int) -> int:
    return max(1, min(_KERNEL_MAX_B, _SWEET_SPOT_BH_TASKS // num_heads))


def _get_native_op(dev: torch.device | None = None, *, capturing: bool | None = None) -> Any | None:
    if capturing is None:
        capturing = _is_stream_capturing(dev)
    if capturing:
        if ascend_utils._CUSTOM_OP_ENABLED is not True:
            return None
    elif not ascend_utils.enable_custom_op():
        return None
    ns = getattr(torch.ops, "_C_ascend", None)
    return getattr(ns, "glm5next_direct_kda_3in1", None) if ns is not None else None


def _is_stream_capturing(dev: torch.device | None = None) -> bool:
    if dev is not None and dev.type != "npu":
        return False
    try:
        fwd_ctx = get_forward_context()
        extra = getattr(fwd_ctx, "additional_kwargs", None)
        if getattr(fwd_ctx, "capturing", False) or (isinstance(extra, dict) and extra.get("capturing", False)):
            return True
    except (AssertionError, ImportError):
        pass
    except Exception:
        return True
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        return False
    is_init_fn = getattr(npu_mod, "is_initialized", None)
    if callable(is_init_fn):
        try:
            if not is_init_fn():
                return False
        except Exception:
            return True
    fn = getattr(npu_mod, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    dev_ctx = getattr(npu_mod, "device", None)
    try:
        if dev is not None and dev.type == "npu" and callable(dev_ctx):
            with dev_ctx(dev):
                return bool(fn())
        return bool(fn())
    except Exception:
        return True


def _get_a3_and_aiv_cores(dev: torch.device) -> tuple[bool, int] | None:
    idx = 0 if dev.index is None else int(dev.index)
    cached_cores = _AIV_CORES_CACHE.get(idx)
    cached_a3 = _IS_A3_CACHE.get(idx)
    if cached_cores is not None and cached_a3 is not None:
        return (cached_a3, cached_cores)
    if _is_stream_capturing(dev):
        return None
    with contextlib.suppress(Exception):
        if get_ascend_device_type() != AscendDeviceType.A3:
            _IS_A3_CACHE[idx] = False
            _AIV_CORES_CACHE[idx] = 40
            return (False, 40)
    try:
        import torch_npu

        props = torch_npu.npu.get_device_properties(idx)
        name = str(getattr(props, "name", ""))
        vcores = int(getattr(props, "vector_core_num", None) or 0)
    except Exception:
        return None
    is_a3 = name.startswith("Ascend910_93")
    cores = vcores if 1 <= vcores <= 64 else 40
    _IS_A3_CACHE[idx] = is_a3
    _AIV_CORES_CACHE[idx] = cores
    return (is_a3, cores)


def preload_direct_kda_3in1_ext(dev: torch.device | None = None) -> bool:
    """Eagerly cache AIV core count and device eligibility for ``dev``.

    During active static graph stream capture, never calls ``enable_custom_op()`` or
    ``get_device_properties()`` and returns True only if the native operator and device
    cache are already warm.
    """
    if torch.compiler.is_compiling():
        return False
    npu_dev: torch.device | None = None
    capturing = False
    if dev is not None:
        if dev.type == "npu":
            idx = 0 if dev.index is None else int(dev.index)
            capturing = _is_stream_capturing(dev)
            if idx in _AIV_CORES_CACHE and idx in _IS_A3_CACHE:
                if not _IS_A3_CACHE[idx]:
                    return False
                return _get_native_op(capturing=capturing) is not None
            if capturing:
                return False
            npu_dev = dev
        else:
            capturing = _is_stream_capturing()
            if capturing:
                return False
    else:
        npu_mod = getattr(torch, "npu", None)
        is_init_fn = getattr(npu_mod, "is_initialized", None) if npu_mod is not None else None
        if callable(is_init_fn):
            try:
                if is_init_fn():
                    cur_idx = int(npu_mod.current_device())
                    cand = torch.device("npu", cur_idx)
                    capturing = _is_stream_capturing(cand)
                    if cur_idx in _AIV_CORES_CACHE and cur_idx in _IS_A3_CACHE:
                        if not _IS_A3_CACHE[cur_idx]:
                            return False
                        return _get_native_op(capturing=capturing) is not None
                    if capturing:
                        return False
                    npu_dev = cand
            except Exception:
                return False
        else:
            capturing = _is_stream_capturing()
            if capturing:
                return False

    if _get_native_op(capturing=capturing) is None:
        return False
    if npu_dev is not None:
        info = _get_a3_and_aiv_cores(npu_dev)
        if info is None or not info[0]:
            return False
    return True


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return (0, 0)
    ptr = int(t.data_ptr())
    if ptr == 0:
        return None
    elem_size = int(t.element_size())
    max_off = 0
    for sz, st in zip(t.shape, t.stride()):
        if st < 0 or sz < 0:
            return None
        if sz > 1 and st > 0:
            max_off += (int(sz) - 1) * int(st)
    return (ptr, ptr + (max_off + 1) * elem_size)


def _tensors_overlap_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    sa = _tensor_byte_span(a)
    sb = _tensor_byte_span(b)
    if sa is None or sb is None:
        return True
    return sa[0] < sb[1] and sb[0] < sa[1]


def _conv_ssm_disjoint(conv_state: torch.Tensor, ssm_state: torch.Tensor) -> bool:
    if not _tensors_overlap_bytes(conv_state, ssm_state):
        return True
    p_conv = int(conv_state.data_ptr())
    p_ssm = int(ssm_state.data_ptr())
    dim = int(conv_state.shape[2])
    num_heads = int(ssm_state.shape[1])
    conv_slot_bytes = int(conv_state.shape[1]) * dim * 2
    ssm_slot_bytes = ((num_heads - 1) * int(ssm_state.stride(1)) + _V * _K) * 4
    conv_stride_bytes = int(conv_state.stride(0)) * 2
    ssm_stride_bytes = int(ssm_state.stride(0)) * 4
    if conv_stride_bytes == ssm_stride_bytes and conv_state.shape[0] == ssm_state.shape[0]:
        page_bytes = conv_stride_bytes
        if p_conv < p_ssm:
            delta = p_ssm - p_conv
            if delta >= conv_slot_bytes and delta <= page_bytes and (page_bytes - delta) >= ssm_slot_bytes:
                return True
        elif p_ssm < p_conv:
            delta = p_conv - p_ssm
            if delta >= ssm_slot_bytes and delta <= page_bytes and (page_bytes - delta) >= conv_slot_bytes:
                return True
    return False


def _validate_o_norm(o_norm: Any, dev: torch.device) -> tuple[torch.Tensor, float] | None:
    if o_norm is None:
        return None
    norm_cls = type(o_norm)
    is_upstream_o_norm = norm_cls.__name__ == "FusedRMSNormGated" and norm_cls.__module__.endswith(".ops.kda")
    is_ascend_o_norm = (
        norm_cls.__name__ == "AscendFusedRMSNormGated" and norm_cls.__module__ == "vllm_ascend.ops.fused_rms_norm_gated"
    )
    if not (is_upstream_o_norm or is_ascend_o_norm):
        return None
    o_norm_dict = getattr(o_norm, "__dict__", {})
    if any(k in o_norm_dict for k in ("forward", "forward_oot", "forward_native", "forward_cuda", "forward_xpu")):
        return None
    # Upstream CustomOp.forward() dispatches via the cached bound method `_forward_method`.
    # Require `_forward_method` to be bound to `o_norm` and point to an unmodified supported
    # implementation so replacing `_forward_method` always falls back cleanly.
    forward_method = getattr(o_norm, "_forward_method", None)
    if type(forward_method) is not types.MethodType or forward_method.__self__ is not o_norm:
        return None
    fm_func = forward_method.__func__
    allowed_names = (
        ("forward_oot", "forward_native")
        if is_ascend_o_norm
        else ("forward_native", "forward_cuda", "forward_xpu", "forward_oot")
    )
    allowed_funcs = [fn for mname in allowed_names if (fn := getattr(norm_cls, mname, None)) is not None]
    if not any(fm_func is fn for fn in allowed_funcs):
        return None
    fm_mod = getattr(fm_func, "__module__", "") or ""
    if is_ascend_o_norm:
        if not (fm_mod == "vllm_ascend.ops.fused_rms_norm_gated" or fm_mod.endswith(".ops.kda")):
            return None
    elif not fm_mod.endswith(".ops.kda"):
        return None
    if (
        bool(getattr(o_norm, "_forward_hooks", None))
        or bool(getattr(o_norm, "_forward_pre_hooks", None))
        or bool(_torch_nn_module._global_forward_hooks)
        or bool(_torch_nn_module._global_forward_pre_hooks)
    ):
        return None
    if getattr(o_norm, "activation", None) != "sigmoid":
        return None
    if getattr(o_norm, "bias", None) is not None:
        return None
    if getattr(o_norm, "norm_before_gate", True) is not True:
        return None
    if getattr(o_norm, "group_size", None) not in (None, _V):
        return None
    weight = getattr(o_norm, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    if (
        weight.device != dev
        or weight.dim() != 1
        or weight.shape[0] != _V
        or not weight.is_contiguous()
        or weight.dtype not in (torch.float32, torch.bfloat16)
    ):
        return None
    raw_eps = getattr(o_norm, "eps", None)
    if raw_eps is None or isinstance(raw_eps, bool):
        return None
    try:
        eps_f64 = float(raw_eps)
        if not math.isfinite(eps_f64) or eps_f64 < _FLT_MIN:
            return None
        eps = struct.unpack("<f", struct.pack("<f", eps_f64))[0]
    except (OverflowError, TypeError, ValueError):
        return None
    if not (math.isfinite(eps) and eps >= _FLT_MIN):
        return None
    return weight, eps


def try_direct_kda_3in1(
    qkv_raw: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    raw_gate1: torch.Tensor,
    raw_beta: torch.Tensor,
    gate2: torch.Tensor,
    ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    conv_indices: torch.Tensor,
    ssm_indices: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm: Any,
    *,
    lower_bound: float | None,
    num_accepted_tokens: torch.Tensor | None = None,
    output_buffer: torch.Tensor | None = None,
    num_spec: int = 0,
    max_seq_len_per_req: int | None = None,
    all_rows_active_single_token: bool = False,
) -> torch.Tensor | None:
    """Attempt fused 3-in-1 KDA execution; returns gated output tensor or None to fall back cleanly."""
    if torch.compiler.is_compiling():
        return None
    if lower_bound is None or isinstance(lower_bound, bool):
        return None
    try:
        lb_f64 = float(lower_bound)
        if not math.isfinite(lb_f64):
            return None
        lb = struct.unpack("<f", struct.pack("<f", lb_f64))[0]
    except (OverflowError, TypeError, ValueError):
        return None
    if not (math.isfinite(lb) and -5.0 <= lb < 0.0):
        return None
    if num_spec < 0 or num_spec > 3:
        return None
    if (
        conv_state.requires_grad
        or ssm_state.requires_grad
        or (output_buffer is not None and output_buffer.requires_grad)
    ):
        return None
    if qkv_raw.device.type != "npu" or qkv_raw.dim() != 2 or qkv_raw.dtype != torch.bfloat16:
        return None
    dev = qkv_raw.device
    idx = 0 if dev.index is None else int(dev.index)
    aiv_cores = _AIV_CORES_CACHE.get(idx)
    is_a3 = _IS_A3_CACHE.get(idx)
    capturing: bool | None = None
    if aiv_cores is None or is_a3 is None:
        capturing = _is_stream_capturing(dev)
        if not capturing:
            preload_direct_kda_3in1_ext(dev)
        aiv_cores = _AIV_CORES_CACHE.get(idx)
        is_a3 = _IS_A3_CACHE.get(idx)
    if aiv_cores is None or not is_a3:
        return None
    o_norm_info = _validate_o_norm(o_norm, dev)
    if o_norm_info is None:
        return None
    o_norm_weight, norm_eps = o_norm_info
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (qkv_raw, conv_weight, raw_gate1, raw_beta, gate2, a_log, dt_bias, o_norm_weight)
    ):
        return None

    all_tensors = [
        qkv_raw,
        conv_weight,
        conv_state,
        raw_gate1,
        raw_beta,
        gate2,
        ssm_state,
        cu_seqlens,
        conv_indices,
        ssm_indices,
        a_log,
        dt_bias,
        o_norm_weight,
    ]
    if num_accepted_tokens is not None:
        all_tensors.append(num_accepted_tokens)
    if output_buffer is not None:
        all_tensors.append(output_buffer)
    if any(t.device != dev for t in all_tensors):
        return None

    tokens, dim = int(qkv_raw.shape[0]), int(qkv_raw.shape[1])
    if dim <= 0 or (dim % (3 * _K)) != 0:
        return None
    num_heads = dim // (3 * _K)
    if not (1 <= num_heads <= _MAX_H):
        return None
    proj = num_heads * _K
    max_b = _max_batch_for_heads(num_heads)
    max_t = min(_KERNEL_MAX_T, max_b * _MAX_SEQ_LEN_PER_REQ)
    if not (1 <= tokens <= max_t):
        return None
    if qkv_raw.stride(1) != 1 or qkv_raw.stride(0) < dim or (qkv_raw.stride(0) - _K) > _MAX_DMA_GAP_BF16_ELEMS:
        return None

    if (
        conv_weight.dtype != torch.bfloat16
        or tuple(conv_weight.shape) != (_WIDTH, dim)
        or not conv_weight.is_contiguous()
        or (conv_weight.storage_offset() % 16) != 0
        or (int(conv_weight.data_ptr()) & 31) != 0
    ):
        return None

    min_conv_state_len = (2 + (num_spec + 1)) if num_accepted_tokens is not None else _HIST_LEN
    if (
        conv_state.dtype != torch.bfloat16
        or conv_state.dim() != 3
        or conv_state.shape[0] < 1
        or conv_state.shape[1] < min_conv_state_len
        or conv_state.shape[2] != dim
        or conv_state.stride(2) != 1
        or conv_state.stride(1) != dim
        or conv_state.stride(0) < int(conv_state.shape[1]) * dim
        or (conv_state.stride(0) % 16) != 0
        or (conv_state.storage_offset() % 16) != 0
        or (int(conv_state.data_ptr()) & 31) != 0
    ):
        return None

    if cu_seqlens.dim() != 1 or not cu_seqlens.is_contiguous() or cu_seqlens.dtype not in (torch.int32, torch.int64):
        return None
    batch = int(cu_seqlens.shape[0]) - 1
    if not (1 <= batch <= max_b):
        return None
    # Speculative varlen causal_conv1d_update switches to 2D single-token mode at tokens == batch;
    # fall back cleanly unless tokens > batch so speculative T == B matches stock semantics.
    if num_accepted_tokens is not None and tokens <= batch:
        return None
    # Plain decode at tokens == batch enters stock 2D Conv1d (row r -> req r); require caller
    # host proof that every row holds one live token AND disallow during ACLGraph capture
    # because a later replay can update cu_seqlens with an interior inactive row (e.g. [0,1,1,2])
    # without re-running host guards.
    if num_accepted_tokens is None and tokens == batch:
        if not all_rows_active_single_token:
            return None
        if capturing is None:
            capturing = _is_stream_capturing(dev)
        if capturing:
            return None
    max_tokens_per_req = (num_spec + 1) if num_accepted_tokens is not None else 1
    eff_max_seq_len = tokens if max_seq_len_per_req is None else int(max_seq_len_per_req)
    max_supported_len = min(max_tokens_per_req, _MAX_SEQ_LEN_PER_REQ)
    if num_accepted_tokens is not None:
        max_supported_len = min(max_supported_len, int(conv_state.shape[1]) - 2)
    if not (1 <= eff_max_seq_len <= max_supported_len):
        return None
    if tokens > batch * eff_max_seq_len:
        return None

    if (
        raw_gate1.dtype != torch.bfloat16
        or raw_gate1.dim() != 4
        or tuple(raw_gate1.shape) != (1, tokens, num_heads, _K)
        or raw_gate1.stride(3) != 1
        or raw_gate1.stride(2) != _K
        or raw_gate1.stride(1) < proj
        or (raw_gate1.stride(1) - _K) > _MAX_DMA_GAP_BF16_ELEMS
    ):
        return None

    if (
        raw_beta.dtype != torch.bfloat16
        or raw_beta.dim() != 3
        or tuple(raw_beta.shape) != (1, tokens, num_heads)
        or raw_beta.stride(2) != 1
        or raw_beta.stride(1) < num_heads
        or (raw_beta.stride(1) - num_heads) > _MAX_DMA_GAP_BF16_ELEMS
    ):
        return None

    if (
        gate2.dtype != torch.bfloat16
        or gate2.dim() != 3
        or tuple(gate2.shape) != (tokens, num_heads, _V)
        or gate2.stride(2) != 1
        or gate2.stride(1) != _V
        or gate2.stride(0) < proj
        or (gate2.stride(0) - _V) > _MAX_DMA_GAP_BF16_ELEMS
    ):
        return None

    if (
        ssm_state.dtype != torch.float32
        or ssm_state.dim() != 4
        or ssm_state.shape[0] < 1
        or ssm_state.shape[1] != num_heads
        or ssm_state.shape[2] != _V
        or ssm_state.shape[3] != _K
        or ssm_state.stride(3) != 1
        or ssm_state.stride(2) != _K
        or ssm_state.stride(1) < _V * _K
        or (ssm_state.stride(1) % 8) != 0
        or ssm_state.stride(0) < (num_heads - 1) * ssm_state.stride(1) + _V * _K
        or (ssm_state.stride(0) % 8) != 0
        or (ssm_state.storage_offset() % 8) != 0
        or (int(ssm_state.data_ptr()) & 31) != 0
    ):
        return None

    if (
        conv_indices.dim() not in (1, 2)
        or conv_indices.shape[0] < batch
        or (conv_indices.dim() == 2 and conv_indices.shape[1] < 1)
        or conv_indices.stride(0) < 1
        or conv_indices.dtype not in (torch.int32, torch.int64)
    ):
        return None
    conv_idx_span = (batch - 1) * int(conv_indices.stride(0)) + 1
    if not (1 <= conv_idx_span <= _MAX_META_IDX):
        return None

    if (
        ssm_indices.dim() not in (1, 2)
        or not ssm_indices.is_contiguous()
        or ssm_indices.dtype not in (torch.int32, torch.int64)
        or not (1 <= ssm_indices.numel() <= _MAX_META_IDX)
        or (ssm_indices.dim() == 1 and (num_accepted_tokens is not None or ssm_indices.shape[0] < tokens))
        or (ssm_indices.dim() == 2 and (ssm_indices.shape[0] != batch or ssm_indices.shape[1] < eff_max_seq_len))
    ):
        return None

    if num_accepted_tokens is not None and (
        num_accepted_tokens.dim() != 1
        or not num_accepted_tokens.is_contiguous()
        or num_accepted_tokens.shape[0] != batch
        or num_accepted_tokens.dtype not in (torch.int32, torch.int64)
    ):
        return None

    if (
        a_log.dtype != torch.float32
        or not a_log.is_contiguous()
        or a_log.numel() != num_heads
        or dt_bias.dtype != torch.float32
        or not dt_bias.is_contiguous()
        or tuple(dt_bias.shape) not in ((proj,), (num_heads, _K))
    ):
        return None

    read_inputs = [
        qkv_raw,
        conv_weight,
        raw_gate1,
        raw_beta,
        gate2,
        cu_seqlens,
        conv_indices,
        ssm_indices,
        a_log,
        dt_bias,
        o_norm_weight,
    ]
    if num_accepted_tokens is not None:
        read_inputs.append(num_accepted_tokens)

    if (
        any(_tensors_overlap_bytes(conv_state, inp) for inp in read_inputs)
        or any(_tensors_overlap_bytes(ssm_state, inp) for inp in read_inputs)
        or not _conv_ssm_disjoint(conv_state, ssm_state)
    ):
        return None

    if output_buffer is not None:
        if (
            output_buffer.dtype != torch.bfloat16
            or output_buffer.dim() != 4
            or output_buffer.shape[0] != 1
            or output_buffer.shape[1] < tokens
            or output_buffer.shape[2] != num_heads
            or output_buffer.shape[3] != _V
            or not output_buffer.is_contiguous()
            or (output_buffer.storage_offset() % 16) != 0
            or (int(output_buffer.data_ptr()) & 31) != 0
            or _tensors_overlap_bytes(output_buffer, conv_state)
            or _tensors_overlap_bytes(output_buffer, ssm_state)
            or any(_tensors_overlap_bytes(output_buffer, inp) for inp in read_inputs)
        ):
            return None

    op = _get_native_op(dev, capturing=capturing)
    if op is None:
        return None
    return op(
        qkv_raw,
        conv_weight,
        conv_state,
        raw_gate1,
        raw_beta,
        gate2,
        ssm_state,
        cu_seqlens,
        conv_indices,
        ssm_indices,
        num_accepted_tokens,
        a_log,
        dt_bias,
        o_norm_weight,
        output_buffer,
        float(_K**-0.5),
        lb,
        norm_eps,
        aiv_cores,
        True,
        bool(all_rows_active_single_token),
    )
