# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Pure-AIV per-request DirectKeyPoolCompressAndWrite bridge for Ascend 910C.

Genuine physical/algorithmic constraints enforced with csrc/glm5next/kpool_direct_binding.cpp:
- pool_size == 4 and head_dim == 128 match the UB ring/APE layout and 4-way pairwise softmax
  in csrc/glm5next/kpool_direct_a3.cpp.
- Atlas A3 (AscendDeviceType.A3 runtime SoC) AscendC AIV binary requires 32B-aligned tensor
  bases and a 64B-aligned overflow slot, validated once in C++ along with tensor dtypes,
  devices, contiguity, ND format, overlap, shared-page slab layout, requires_grad, and
  positive normal FP32 norm_eps.
- Grid-stride dispatch sizes blocks from community triton_utils.get_vectorcore_num().
"""

from __future__ import annotations

import threading
from importlib.resources import files
from typing import Any

import torch
import torch.nn.functional as F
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

_HEAD_DIM = 128
_POOL_SIZE = 4
_OVERFLOW_FLOATS = 16  # 64B slot for AscendC __ascendc_overflow (zero aclrtMalloc in capture)

_INIT_LOCK = threading.Lock()
_READY_DEVICES: set[int] = set()
_AIV_CORES_CACHE: dict[int, int] = {}
_IS_A3_CACHE: dict[int, bool] = {}
# Keyed by pure-integer (device_index, stream_id).
_OVERFLOW_BUFS: dict[tuple[int, int], torch.Tensor] = {}


def is_kpool_direct_enabled() -> bool:
    return bool(ascend_envs.VLLM_ASCEND_INDEXER_KPOOL_DIRECT)


def _stream_key(device: torch.device, dev_idx: int) -> tuple[int, int]:
    get_cur_stream = getattr(getattr(torch_npu, "_C", None), "_npu_getCurrentStream", None)
    if callable(get_cur_stream):
        stream_id, stream_dev_idx, _ = get_cur_stream(dev_idx)
        return (int(stream_dev_idx), int(stream_id))
    stream = torch.npu.current_stream(device)
    return (int(stream.device_index), int(stream.stream_id))


def _is_capturing(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "npu":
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
    dev_idx = device.index if (device is not None and device.type == "npu") else None
    if dev_idx is None or dev_idx not in _READY_DEVICES:
        is_init = getattr(npu_mod, "is_initialized", None)
        if callable(is_init):
            try:
                if not is_init():
                    return False
            except Exception:
                return True
    cap_fn = getattr(npu_mod, "is_current_stream_capturing", None)
    if not callable(cap_fn):
        return False
    try:
        if device is not None and device.type == "npu":
            cur_dev = int(npu_mod.current_device())
            target_dev = int(dev_idx) if dev_idx is not None else cur_dev
            if target_dev != cur_dev:
                with npu_mod.device(target_dev):
                    return bool(cap_fn())
        return bool(cap_fn())
    except Exception:
        # Fail closed: if capture state cannot be queried safely, treat as capturing.
        return True


def _is_a3_device(dev_idx: int, *, capturing: bool) -> bool:
    cached = _IS_A3_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if capturing or torch_npu is None:
        return False
    try:
        runtime_soc = int(torch_npu.npu.get_soc_version())
    except Exception:
        return False
    try:
        is_a3 = device_type_from_runtime_soc(runtime_soc) == AscendDeviceType.A3
    except RuntimeError:
        is_a3 = False
    _IS_A3_CACHE[dev_idx] = is_a3
    return is_a3


def _get_cached_vector_core_num(dev_idx: int, *, capturing: bool) -> int:
    cached = _AIV_CORES_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if capturing:
        return 0
    try:
        vcores = get_vectorcore_num()
    except AssertionError:
        try:
            init_device_properties_triton()
            vcores = get_vectorcore_num()
        except Exception:
            return 0
    if vcores < 1:
        return 0
    _AIV_CORES_CACHE[dev_idx] = vcores
    return vcores


def _get_registered_ops(*, capturing: bool) -> tuple[Any, Any] | None:
    ns = getattr(torch.ops, "_C_ascend", None)
    op_run = getattr(ns, "glm5next_direct_keypool_compress_and_write", None) if ns is not None else None
    op_ready = getattr(ns, "glm5next_direct_keypool_ensure_ready", None) if ns is not None else None
    if op_run is not None and op_ready is not None:
        return op_run, op_ready
    if capturing or not is_kpool_direct_enabled() or not enable_custom_op():
        return None
    try:
        torch.ops.load_library(str(files("vllm_ascend") / "libglm5next_kpool_direct_ops.so"))
    except OSError:
        return None
    ns = getattr(torch.ops, "_C_ascend", None)
    op_run = getattr(ns, "glm5next_direct_keypool_compress_and_write", None) if ns is not None else None
    op_ready = getattr(ns, "glm5next_direct_keypool_ensure_ready", None) if ns is not None else None
    if op_run is None or op_ready is None:
        return None
    return op_run, op_ready


def _ensure_device_ready(op_ready: Any, dev_idx: int) -> bool:
    if dev_idx in _READY_DEVICES:
        return True
    with _INIT_LOCK:
        if dev_idx not in _READY_DEVICES:
            try:
                op_ready(dev_idx)
            except RuntimeError:
                # Native readiness does not launch the operator or mutate caches.
                # Leave the device eligible for retry and let callers use stock CANN.
                return False
            _READY_DEVICES.add(dev_idx)
    return True


def _get_overflow_buf(device: torch.device, dev_idx: int, *, capturing: bool) -> torch.Tensor:
    if capturing:
        # Capture-local allocation inside active NPUGraph pool so independent graphs never alias.
        with torch.inference_mode(False), torch.no_grad():
            return torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=device)
    key = _stream_key(device, dev_idx)
    buf = _OVERFLOW_BUFS.get(key)
    if buf is not None:
        return buf
    with _INIT_LOCK:
        buf = _OVERFLOW_BUFS.get(key)
        if buf is None:
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.empty(_OVERFLOW_FLOATS, dtype=torch.float32, device=device)
            _OVERFLOW_BUFS[key] = buf
    return buf


def prepare_kpool_direct_ready(device: torch.device | int | str | None) -> bool:
    """Eagerly validate Atlas A3 hardware, register device binary, and warm overflow buffer outside capture."""
    if not is_kpool_direct_enabled() or torch.compiler.is_compiling():
        return False
    try:
        if device is None:
            dev = torch.device("npu", int(torch.npu.current_device()))
        elif isinstance(device, int) and not isinstance(device, bool):
            dev = torch.device("npu", int(device))
        elif isinstance(device, (torch.device, str)):
            parsed = torch.device(device) if isinstance(device, str) else device
            if parsed.type != "npu":
                return False
            idx = parsed.index if parsed.index is not None else int(torch.npu.current_device())
            dev = torch.device("npu", idx)
        else:
            return False
    except Exception:
        return False
    dev_idx = int(dev.index if dev.index is not None else torch.npu.current_device())
    if _is_capturing(dev) or not _is_a3_device(dev_idx, capturing=False):
        return False
    if _get_cached_vector_core_num(dev_idx, capturing=False) < 1:
        return False
    ops = _get_registered_ops(capturing=False)
    if ops is None:
        return False
    _, op_ready = ops
    # Warm overflow buffer before op_ready so the target ACL runtime context is active.
    _get_overflow_buf(dev, dev_idx, capturing=False)
    return _ensure_device_ready(op_ready, dev_idx)


def try_direct_keypool_compress_and_write(
    hidden_states: torch.Tensor,
    key_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    ape: torch.Tensor,
    norm_weight_f32: torch.Tensor | None,
    norm_bias_f32: torch.Tensor | None,
    tail_cache: torch.Tensor,
    indexer_cache: torch.Tensor,
    indexer_metadata: Any,
    tail_metadata: Any,
    *,
    pool_size: int,
    head_dim: int,
    norm_eps: float,
    allow_shared_page_backing: bool = False,
    enabled: bool | None = None,
) -> bool:
    """Fast decode path replacing prepare_keypool_state + cann.key_pool + write_keypool_caches.

    Uses two separate N=128 BF16 F.linear calls followed by a single per-request Pure-AIV
    AscendC kernel registered in torch.ops._C_ascend. Returns True if executed, False to
    cleanly fall back to the stock CANN path.
    """
    is_enabled = is_kpool_direct_enabled() if enabled is None else enabled
    if not is_enabled or torch.compiler.is_compiling():
        return False
    dev = hidden_states.device
    if dev.type != "npu":
        return False

    # Python-only constraints not passed to C++ and pre-F.linear guards for hidden/weight inputs.
    # All C++ kernel tensor dtypes, devices, strides, ND format, alignment, overlap, shared-page
    # slab invariants, requires_grad, and FP32 norm_eps bounds are enforced once in
    # csrc/glm5next/kpool_direct_binding.cpp.
    if pool_size != _POOL_SIZE or head_dim != _HEAD_DIM or indexer_metadata.query_metadata is not None:
        return False
    if isinstance(norm_eps, bool):
        return False
    try:
        norm_eps_f = float(norm_eps)
    except (TypeError, ValueError):
        return False
    if (norm_weight_f32 is None) != (norm_bias_f32 is None):
        return False
    if (
        hidden_states.dim() != 2
        or hidden_states.shape[0] < 1
        or hidden_states.dtype != torch.bfloat16
        or key_weight.device != dev
        or gate_weight.device != dev
        or key_weight.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or tuple(key_weight.shape) != (_HEAD_DIM, hidden_states.shape[1])
        or tuple(gate_weight.shape) != (_HEAD_DIM, hidden_states.shape[1])
    ):
        return False

    start_offsets = indexer_metadata.keypool_start_offsets
    if start_offsets is None:
        return False
    qsl = indexer_metadata.query_start_loc
    slot_mapping = indexer_metadata.slot_mapping
    inputs = tail_metadata.cann_inputs

    dev_idx = int(dev.index if dev.index is not None else torch.npu.current_device())
    capturing = _is_capturing(dev)
    if not _is_a3_device(dev_idx, capturing=capturing):
        return False
    vcores = _get_cached_vector_core_num(dev_idx, capturing=capturing)
    if vcores < 1:
        return False
    ops = _get_registered_ops(capturing=capturing)
    if ops is None:
        return False
    op_run, op_ready = ops
    if capturing:
        # Never call aclrtBinaryLoadFromData or allocate capture scratch on a cold device.
        if dev_idx not in _READY_DEVICES:
            return False
        overflow_buf = _get_overflow_buf(dev, dev_idx, capturing=True)
    else:
        # Warm overflow buffer before op_ready so the target ACL runtime context is active.
        overflow_buf = _get_overflow_buf(dev, dev_idx, capturing=False)
        if not _ensure_device_ready(op_ready, dev_idx):
            return False

    # Keep two separate N=128 BF16 GEMMs for exact K and G numerical parity.
    k_bf16 = F.linear(hidden_states, key_weight)
    g_bf16 = F.linear(hidden_states, gate_weight)
    if not k_bf16.is_contiguous():
        k_bf16 = k_bf16.contiguous()
    if not g_bf16.is_contiguous():
        g_bf16 = g_bf16.contiguous()

    has_norm = norm_weight_f32 is not None
    speculative = inputs.retained_indices is not None
    return bool(
        op_run(
            k_bf16,
            g_bf16,
            norm_weight_f32 if has_norm else ape,
            norm_bias_f32 if has_norm else ape,
            ape,
            tail_cache,
            indexer_cache,
            qsl,
            start_offsets,
            inputs.history_indices,
            inputs.write_indices,
            slot_mapping,
            overflow_buf,
            int(inputs.page_rows),
            vcores,
            has_norm,
            speculative,
            norm_eps_f,
            bool(allow_shared_page_backing),
        )
    )
