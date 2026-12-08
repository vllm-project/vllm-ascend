# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
"""Pure vector-core 3-in-1 fused linear attention decode kernel bridge for Ascend 910C.

Fuses causal 1D convolution with Sigmoid Linear Unit activation, recurrent linear
attention state update, and gated root mean square output normalization into one
vector-core launch with zero intermediate global-memory round trips.
"""

from __future__ import annotations

import types
from importlib.resources import files
from typing import Any

import torch
import torch.nn.modules.module as _torch_nn_module
from vllm.forward_context import get_forward_context, is_forward_context_available

import vllm_ascend.envs as ascend_envs
from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import enable_custom_op

_DEFAULT_GET_FORWARD_CONTEXT = get_forward_context

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only unit test environments
    torch_npu = None  # type: ignore[assignment]

# Physical/algorithmic constraints of csrc/glm5next/direct_kda_3in1_a3.cpp:
# - K=128, V=128 match GLM-5.3-Flash linear attention head geometry and 64-row UB subtiling.
# - 1 <= H <= 64 and 1 <= B <= 32 are bounded by on-chip UB metadata/parameter tables
#   (aLog[64], padded beta width <= 64, cu_seqlens[33]).
# - Each AIV core owns full V=128 for one (b, h) task; capping B * H <= _MAX_AIV_WAVES * aiv_cores
#   (<= 3 AIV scheduling waves per layer: 120 tasks on 40-AIV / 144 tasks on 48-AIV) keeps the
#   fused kernel inside its low-latency sweet spot before larger batches hand off to separate kernels.
# - Up to 4 tokens per request (MTP <= 3) fits the 7-row sliding conv window in UB.
_MAX_H = 64
_K = 128
_V = 128
_KERNEL_MAX_B = 32
_MAX_AIV_WAVES = 3
_MAX_SEQ_LEN_PER_REQ = 4

_AIV_CORES_CACHE: dict[int, int] = {}
_IS_A3_CACHE: dict[int, bool] = {}


def is_direct_kda_3in1_enabled() -> bool:
    """Return whether the fused 3-in-1 linear attention vector kernel is enabled."""
    return bool(ascend_envs.VLLM_ASCEND_KDA_3IN1_AIV)


def _max_batch_for_heads(num_heads: int, aiv_cores: int) -> int:
    return max(1, min(_KERNEL_MAX_B, (_MAX_AIV_WAVES * aiv_cores) // num_heads))


def _get_native_op(dev: torch.device | None = None, *, capturing: bool | None = None) -> Any | None:
    ns = getattr(torch.ops, "_C_ascend", None)
    op = getattr(ns, "glm5next_direct_kda_3in1", None) if ns is not None else None
    if op is not None:
        return op
    if capturing is None:
        capturing = _is_stream_capturing(dev)
    if capturing or not is_direct_kda_3in1_enabled() or not enable_custom_op():
        return None
    try:
        torch.ops.load_library(str(files("vllm_ascend") / "libglm5next_direct_kda_3in1_ops.so"))
    except OSError:
        return None
    ns = getattr(torch.ops, "_C_ascend", None)
    return getattr(ns, "glm5next_direct_kda_3in1", None) if ns is not None else None


def _is_stream_capturing(dev: torch.device | None = None) -> bool:
    if dev is not None and dev.type != "npu":
        return False
    try:
        if get_forward_context is not _DEFAULT_GET_FORWARD_CONTEXT or is_forward_context_available():
            fwd_ctx = get_forward_context()
            if getattr(fwd_ctx, "capturing", False):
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


def _get_vector_core_count() -> int:
    """Return vector-core count from community triton_utils, initializing lazily if needed."""
    try:
        vcores = int(get_vectorcore_num())
        if vcores > 0:
            return vcores
    except AssertionError:
        pass
    except Exception:
        return 0
    try:
        init_device_properties_triton()
        vcores = int(get_vectorcore_num())
        return vcores if vcores > 0 else 0
    except Exception:
        return 0


def _get_a3_and_aiv_cores(dev: torch.device) -> tuple[bool, int] | None:
    idx = 0 if dev.index is None else int(dev.index)
    cached_cores = _AIV_CORES_CACHE.get(idx)
    cached_a3 = _IS_A3_CACHE.get(idx)
    if cached_cores is not None and cached_a3 is not None:
        return (cached_a3, cached_cores)
    if _is_stream_capturing(dev):
        return None
    if torch_npu is None:
        return None
    try:
        runtime_soc = int(torch_npu.npu.get_soc_version())
    except Exception:
        return None
    try:
        is_a3 = device_type_from_runtime_soc(runtime_soc) == AscendDeviceType.A3
    except RuntimeError:
        is_a3 = False
    if not is_a3:
        _IS_A3_CACHE[idx] = False
        _AIV_CORES_CACHE[idx] = 0
        return (False, 0)
    vcores = _get_vector_core_count()
    if vcores < 1:
        return None
    _IS_A3_CACHE[idx] = True
    _AIV_CORES_CACHE[idx] = vcores
    return (True, vcores)


def preload_direct_kda_3in1_ext(dev: torch.device | None = None) -> bool:
    """Eagerly cache AIV core count and device eligibility for ``dev``.

    Flag OFF (unset or '0') remains strictly zero-op-lookup and zero-device-query.
    During active static graph stream capture, never calls ``enable_custom_op()`` or
    device queries and returns True only if the native operator and device cache are warm.
    """
    if not is_direct_kda_3in1_enabled() or torch.compiler.is_compiling():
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

    if npu_dev is not None:
        info = _get_a3_and_aiv_cores(npu_dev)
        if info is None or not info[0]:
            return False
    return _get_native_op(capturing=capturing) is not None


def _validate_o_norm(o_norm: Any) -> tuple[torch.Tensor, float] | None:
    """Validate Python-level FusedRMSNormGated module semantics and extract (weight, eps).

    Tensor device/shape/contiguity/dtype and FP32 normal positive eps bounds are
    enforced in csrc/glm5next/direct_kda_3in1_binding.cpp.
    """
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
        getattr(o_norm, "_compiled_call_impl", None) is not None
        or bool(getattr(o_norm, "_forward_hooks", None))
        or bool(getattr(o_norm, "_forward_pre_hooks", None))
        or bool(_torch_nn_module._global_forward_hooks)
        or bool(_torch_nn_module._global_forward_pre_hooks)
    ):
        return None
    if (
        getattr(o_norm, "activation", None) != "sigmoid"
        or getattr(o_norm, "bias", None) is not None
        or getattr(o_norm, "norm_before_gate", True) is not True
        or getattr(o_norm, "group_size", None) not in (None, _V)
    ):
        return None
    weight = getattr(o_norm, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    raw_eps = getattr(o_norm, "eps", None)
    if raw_eps is None or isinstance(raw_eps, bool):
        return None
    try:
        eps = float(raw_eps)
    except (TypeError, ValueError):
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
    null_conv_slot_id: int = -1,
) -> torch.Tensor | None:
    """Attempt fused 3-in-1 KDA execution; returns gated output tensor or None to fall back cleanly."""
    if not is_direct_kda_3in1_enabled() or torch.compiler.is_compiling():
        return None
    if lower_bound is None or isinstance(lower_bound, bool) or not (0 <= num_spec <= 3):
        return None
    try:
        lb = float(lower_bound)
    except (TypeError, ValueError):
        return None
    if qkv_raw.device.type != "npu" or qkv_raw.dim() != 2 or cu_seqlens.dim() != 1:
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

    o_norm_info = _validate_o_norm(o_norm)
    if o_norm_info is None:
        return None
    o_norm_weight, norm_eps = o_norm_info

    tokens, dim = int(qkv_raw.shape[0]), int(qkv_raw.shape[1])
    if dim <= 0 or (dim % (3 * _K)) != 0:
        return None
    num_heads = dim // (3 * _K)
    if not (1 <= num_heads <= _MAX_H):
        return None
    max_b = _max_batch_for_heads(num_heads, aiv_cores)
    batch = int(cu_seqlens.shape[0]) - 1
    if not (1 <= batch <= max_b) or tokens < 1:
        return None

    # Enforce host-proven per-request token limits and spec conv_state / 2D ssm_indices widths
    # that are not passed as separate arguments to the C++ binding. Plain T == B host-proof
    # and ACLGraph stream-capture checks are enforced once in direct_kda_3in1_binding.cpp.
    max_tokens_per_req = (num_spec + 1) if num_accepted_tokens is not None else 1
    eff_max_seq_len = tokens if max_seq_len_per_req is None else int(max_seq_len_per_req)
    max_supported_len = min(max_tokens_per_req, _MAX_SEQ_LEN_PER_REQ)
    if num_accepted_tokens is not None:
        if conv_state.dim() != 3 or int(conv_state.shape[1]) < 3 + num_spec:
            return None
        max_supported_len = min(max_supported_len, int(conv_state.shape[1]) - 2)
    if not (1 <= eff_max_seq_len <= max_supported_len) or tokens > batch * eff_max_seq_len:
        return None
    if ssm_indices.dim() == 2 and int(ssm_indices.shape[1]) < eff_max_seq_len:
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
        int(null_conv_slot_id),
    )
