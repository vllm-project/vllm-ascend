# SPDX-License-Identifier: Apache-2.0
"""Ascend 950DT Direct-UB ReduceScatter v2 (All-8-In-Flight + Zero-Copy + Optional 2-Chunk N-Split Pipe2).

Supported runtime modes via ``VLLM_ASCEND_UB_RS_MODE``:
  - ``zerocopy`` (default): ``MatMulV3`` writes directly into the symmetric UB slot (0 Stage-1 copy,
    0 MB extra weight HBM, 100% WeightSwitch-safe), then 64-AIV All-8-Peers-In-Flight Direct-UB RS
    reduces across all 7 UB ports simultaneously. Default ``VLLM_ASCEND_UB_RS_MIN_TOKENS=128``
    (covers both Mode A Draft-7 ``bs=2..4`` and Mode B HiSparse ``bs=12..32``).
  - ``pipe2``: 2-Chunk N-Split ``MatMulV3 KN_NZ`` on ``main_stream`` (AIC) overlapped with zero-copy
    All-8-In-Flight strided Direct-UB RS on ``comm_stream`` (AIV, 0 post-concat).
  - ``copy``: Legacy C42 copy-in Direct-UB RS (default ``min_tokens=384``).

Set ``VLLM_ASCEND_UB_RS_ENABLE=0`` to instantly disable and fall back to stock HCCL ``CCU_SCHED``.
"""

from __future__ import annotations

import os
import socket
import weakref
from dataclasses import dataclass

import torch
import torch.distributed as dist
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default


def is_ub_rs_enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_UB_RS_ENABLE", "1").strip().lower() not in ("0", "false", "no", "off")


def get_ub_rs_mode() -> str:
    mode = os.environ.get("VLLM_ASCEND_UB_RS_MODE", "zerocopy").strip().lower()
    if mode not in ("copy", "zerocopy", "pipe2"):
        return "zerocopy"
    return mode


def is_ub_rs_shexp_enabled() -> bool:
    return is_ub_rs_enabled() and os.environ.get("VLLM_ASCEND_UB_RS_SHEXP", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _ub_rs_ops_available() -> bool:
    ops_ns = getattr(torch.ops, "_C_ascend", None)
    return ops_ns is not None and callable(getattr(ops_ns, "ub_reduce_scatter", None))


def _ub_rs_slot_ops_available() -> bool:
    ops_ns = getattr(torch.ops, "_C_ascend", None)
    return (
        ops_ns is not None
        and callable(getattr(ops_ns, "ub_rs_get_slot_tensor", None))
        and callable(getattr(ops_ns, "ub_reduce_scatter_slot", None))
    )


def _is_stream_capturing() -> bool:
    npu_mod = getattr(torch, "npu", None)
    fn = getattr(npu_mod, "is_current_stream_capturing", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return False


@dataclass(frozen=True)
class _UbRsGroupHandle:
    enabled: bool
    ctx_id: int
    world_size: int
    min_tokens: int
    copy_min_tokens: int
    slot_data_bytes: int
    mode: str
    comm_stream: object | None = None


_DISABLED_HANDLE = _UbRsGroupHandle(
    enabled=False,
    ctx_id=-1,
    world_size=1,
    min_tokens=128,
    copy_min_tokens=384,
    slot_data_bytes=0,
    mode="copy",
    comm_stream=None,
)


def _destroy_ctx_safe(ctx_id: int) -> None:
    if ctx_id <= 0:
        return
    try:
        ops_ns = getattr(torch.ops, "_C_ascend", None)
        destroy_fn = getattr(ops_ns, "ub_rs_destroy_ctx", None)
        if callable(destroy_fn):
            destroy_fn(ctx_id)
    except Exception:
        pass


def ensure_ub_rs_context(comm_group) -> _UbRsGroupHandle:
    """Initialize and cache the intra-node Direct-UB ReduceScatter context on ``comm_group``.

    Must be called outside ACLGraph capture (e.g. during layer ``__init__``).
    If any rank in ``comm_group`` is on another host or fails ACL IPC setup, all ranks
    unanimously cache a disabled handle and fall back cleanly to HCCL ``reduce_scatter``.
    """
    cached = getattr(comm_group, "_ub_rs_handle", None)
    if cached is not None:
        return cached

    if not is_ub_rs_enabled() or not _ub_rs_ops_available():
        comm_group._ub_rs_handle = _DISABLED_HANDLE
        return _DISABLED_HANDLE

    world_size = getattr(comm_group, "world_size", 1)
    rank = getattr(comm_group, "rank_in_group", 0)
    cpu_group = getattr(comm_group, "cpu_group", None)
    if world_size < 2 or world_size > 8 or cpu_group is None:
        comm_group._ub_rs_handle = _DISABLED_HANDLE
        return _DISABLED_HANDLE

    if _is_stream_capturing():
        return _DISABLED_HANDLE

    mode = get_ub_rs_mode()
    if mode in ("zerocopy", "pipe2") and not _ub_rs_slot_ops_available():
        mode = "copy"

    default_min_tok = 384 if mode == "copy" else 128
    min_tokens = max(1, _parse_int_env("VLLM_ASCEND_UB_RS_MIN_TOKENS", default_min_tok))
    copy_min_tokens = max(1, _parse_int_env("VLLM_ASCEND_UB_RS_COPY_MIN_TOKENS", 384))
    slot_mb = max(4, _parse_int_env("VLLM_ASCEND_UB_RS_SLOT_MB", 32))
    slot_data_bytes = slot_mb * 1024 * 1024

    # Step 1: Verify all ranks in comm_group are strictly intra-node (safe for 8-node EP64).
    hostnames = [None] * world_size
    dist.all_gather_object(hostnames, socket.gethostname(), group=cpu_group)
    if len(set(hostnames)) != 1:
        if rank == 0:
            logger.info(
                "UB ReduceScatter disabled for group %s (multi-node hosts=%d)",
                getattr(comm_group, "unique_name", "unknown"),
                len(set(hostnames)),
            )
        comm_group._ub_rs_handle = _DISABLED_HANDLE
        return _DISABLED_HANDLE

    ops = torch.ops._C_ascend
    ctx_id = -1
    local_ok = False
    export_payload = None
    multi_port_ret = -1
    need_pid_wl = 0

    try:
        ctx_id = int(ops.ub_rs_create_ctx(rank, world_size, slot_data_bytes))
        if ctx_id > 0:
            key_u8, pid, need_pid_wl, multi_port_ret = ops.ub_rs_get_export_info(ctx_id)
            export_payload = (int(pid), bytes(key_u8.tolist()))
            local_ok = True
    except Exception as exc:
        logger.warning("UB ReduceScatter create_ctx failed on rank %d: %s", rank, exc)
        local_ok = False

    # Step 2: Unanimous vote + key exchange over Gloo CPU group.
    gathered = [None] * world_size
    dist.all_gather_object(gathered, (local_ok, export_payload), group=cpu_group)
    if not all(item is not None and item[0] for item in gathered):
        _destroy_ctx_safe(ctx_id)
        comm_group._ub_rs_handle = _DISABLED_HANDLE
        return _DISABLED_HANDLE

    # Step 3: Whitelist peer PIDs only if DISABLE_PID_VALIDATION was unavailable.
    wl_ok = True
    if need_pid_wl:
        peer_pids = [int(item[1][0]) for r, item in enumerate(gathered) if r != rank]
        try:
            wl_ret = int(ops.ub_rs_set_import_pids(ctx_id, peer_pids))
            wl_ok = wl_ret == 0
        except Exception as exc:
            logger.warning("UB ReduceScatter set_import_pids failed on rank %d: %s", rank, exc)
            wl_ok = False
    dist.barrier(group=cpu_group)

    # Step 4: Import all peer UB pointers.
    import_ok = wl_ok
    if import_ok:
        for peer_r, (_, payload) in enumerate(gathered):
            if peer_r == rank:
                continue
            peer_key_u8 = torch.tensor(list(payload[1]), dtype=torch.uint8, device="cpu")
            try:
                imp_ret = int(ops.ub_rs_import_peer(ctx_id, peer_r, peer_key_u8))
                if imp_ret != 0:
                    logger.warning("UB ReduceScatter import_peer(%d -> %d) returned %d", rank, peer_r, imp_ret)
                    import_ok = False
                    break
            except Exception as exc:
                logger.warning("UB ReduceScatter import_peer(%d -> %d) failed: %s", rank, peer_r, exc)
                import_ok = False
                break

    all_ok = [False] * world_size
    dist.all_gather_object(all_ok, import_ok, group=cpu_group)
    if not all(all_ok):
        _destroy_ctx_safe(ctx_id)
        comm_group._ub_rs_handle = _DISABLED_HANDLE
        return _DISABLED_HANDLE

    comm_stream = None
    if mode == "pipe2":
        npu_mod = getattr(torch, "npu", None)
        stream_cls = getattr(npu_mod, "Stream", None)
        if stream_cls is not None:
            try:
                comm_stream = stream_cls()
            except Exception:
                comm_stream = None
        if comm_stream is None:
            mode = "zerocopy"

    handle = _UbRsGroupHandle(
        enabled=True,
        ctx_id=ctx_id,
        world_size=world_size,
        min_tokens=min_tokens,
        copy_min_tokens=copy_min_tokens,
        slot_data_bytes=slot_data_bytes,
        mode=mode,
        comm_stream=comm_stream,
    )
    comm_group._ub_rs_handle = handle
    weakref.finalize(comm_group, _destroy_ctx_safe, ctx_id)
    if rank == 0:
        logger.info(
            "UB ReduceScatter v2 enabled for intra-node group=%s mode=%s W=%d "
            "min_tokens=%d slot=%dMB ub_multi_port_ret=%d",
            getattr(comm_group, "unique_name", "unknown"),
            mode,
            world_size,
            min_tokens,
            slot_mb,
            multi_port_ret,
        )
    return handle


def _get_or_build_split_kn_nz_weights(layer) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Lazily prepare N-split [K, N/2] FRACTAL_NZ weight halves for pipe2 mode (outside capture).

    Tracks weight data_ptr and _version so RL/WeightSwitch reloads refresh automatically.
    Returns None if inside ACLGraph capture before initialization or if weight is incompatible.
    """
    weight = getattr(layer, "weight", None)
    if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
        return None
    n, k = weight.shape
    if (n % 32) != 0 or (k % 16) != 0:
        return None

    sig = (weight.data_ptr(), getattr(weight, "_version", 0), n, k)
    cached_sig = getattr(layer, "_ub_rs_pipe2_sig", None)
    cached_pair = getattr(layer, "_ub_rs_pipe2_weights", None)
    if cached_sig == sig and cached_pair is not None:
        return cached_pair

    if _is_stream_capturing():
        return None

    try:
        import torch_npu

        from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ

        if weight.device.type == "npu":
            w_nd = (
                torch_npu.npu_format_cast(weight.t(), ACL_FORMAT_FRACTAL_ND).t()
                if not weight.is_contiguous() and weight.stride(0) == 1
                else torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_ND)
            )
            n_half = n // 2
            w0_nz = torch_npu.npu_format_cast(w_nd[:n_half].t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
            w1_nz = torch_npu.npu_format_cast(w_nd[n_half:].t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
        else:
            n_half = n // 2
            w0_nz = weight[:n_half].t().contiguous()
            w1_nz = weight[n_half:].t().contiguous()

        pair = (w0_nz, w1_nz)
        layer._ub_rs_pipe2_sig = sig
        layer._ub_rs_pipe2_weights = pair
        return pair
    except Exception as exc:
        logger.warning("UB ReduceScatter pipe2 weight split failed; falling back to zerocopy: %s", exc)
        return None


def maybe_ub_matmul_reduce_scatter(
    comm_group,
    layer,
    input_parallel: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-copy (or 2-chunk N-split pipe2) MatMulV3 + All-8-In-Flight Direct-UB ReduceScatter.

    Returns the reduced [M/W, N] BF16 shard when eligible, or None to fall back cleanly to
    standard quant_method.apply + reduce_scatter.
    """
    handle = getattr(comm_group, "_ub_rs_handle", None)
    if handle is None or not handle.enabled or handle.mode == "copy":
        return None
    if bias is not None or input_parallel.ndim != 2 or input_parallel.dtype != torch.bfloat16:
        return None
    if not isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod):
        return None
    weight = getattr(layer, "weight", None)
    if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
        return None

    m, k = input_parallel.shape
    n, wk = weight.shape
    w = handle.world_size
    if k != wk or m < handle.min_tokens or (m % w) != 0:
        return None
    m_shard = m // w
    if (n % 16) != 0 or ((m_shard * n) % 16) != 0:
        return None

    ops = torch.ops._C_ascend

    # Mode 2: 2-Chunk N-Split MatMulV3 KN_NZ (main_stream, AIC) || Strided Direct-UB RS (comm_stream, AIV)
    if handle.mode == "pipe2" and handle.comm_stream is not None and (n % 32) == 0:
        n_half = n // 2
        if ((m_shard * n_half) % 16) == 0 and (m * n_half * 2 <= handle.slot_data_bytes):
            pair = _get_or_build_split_kn_nz_weights(layer)
            if pair is not None:
                w0, w1 = pair
                sym0 = ops.ub_rs_get_slot_tensor(handle.ctx_id, 0, m, n_half)
                sym1 = ops.ub_rs_get_slot_tensor(handle.ctx_id, 1, m, n_half)
                out = torch.empty((m_shard, n), dtype=torch.bfloat16, device=input_parallel.device)

                main_stream = torch.npu.current_stream()
                comm_stream = handle.comm_stream
                ev_g0 = torch.npu.Event()
                ev_g1 = torch.npu.Event()
                ev_rs_done = torch.npu.Event()

                torch.matmul(input_parallel, w0, out=sym0)
                ev_g0.record(main_stream)

                with torch.npu.stream(comm_stream):
                    comm_stream.wait_event(ev_g0)
                    ops.ub_reduce_scatter_slot(out, handle.ctx_id, 0, m_shard, n_half, 0)

                torch.matmul(input_parallel, w1, out=sym1)
                ev_g1.record(main_stream)

                with torch.npu.stream(comm_stream):
                    comm_stream.wait_event(ev_g1)
                    ops.ub_reduce_scatter_slot(out, handle.ctx_id, 1, m_shard, n_half, n_half)
                    ev_rs_done.record(comm_stream)

                main_stream.wait_event(ev_rs_done)
                return out

    # Mode 1 (default): Zero-copy single-chunk MatMulV3(out=sym_slot[0]) -> All-8-In-Flight Direct-UB RS
    if m * n * 2 > handle.slot_data_bytes:
        return None
    sym0 = ops.ub_rs_get_slot_tensor(handle.ctx_id, 0, m, n)
    torch.matmul(input_parallel, weight.t(), out=sym0)
    out = torch.empty((m_shard, n), dtype=torch.bfloat16, device=input_parallel.device)
    return ops.ub_reduce_scatter_slot(out, handle.ctx_id, 0, m_shard, n, 0)


def maybe_ub_reduce_scatter(comm_group, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor | None:
    """Copy-in All-8-In-Flight Direct-UB ReduceScatter when eligible (M >= copy_min_tokens)."""
    handle = getattr(comm_group, "_ub_rs_handle", None)
    if handle is None or not handle.enabled:
        return None
    if dim != 0 or tensor.ndim != 2 or tensor.dtype != torch.bfloat16:
        return None
    m, n = tensor.shape
    w = handle.world_size
    if m < handle.copy_min_tokens or (m % w) != 0:
        return None
    if ((m // w) * n) % 16 != 0:
        return None
    if m * n * 2 > handle.slot_data_bytes:
        return None
    return torch.ops._C_ascend.ub_reduce_scatter(tensor, handle.ctx_id)


def maybe_ub_reduce_scatter_into(
    comm_group,
    tensor: torch.Tensor,
    out: torch.Tensor,
    out_col_off: int = 0,
    min_tokens: int | None = None,
) -> bool:
    """Copy-in All-8-In-Flight strided Direct-UB ReduceScatter directly into out[:, out_col_off:].

    Returns True if dispatched, False to let caller fall back cleanly to HCCL.
    """
    handle = getattr(comm_group, "_ub_rs_handle", None)
    if handle is None or not handle.enabled:
        return False
    ops_ns = getattr(torch.ops, "_C_ascend", None)
    fn = getattr(ops_ns, "ub_reduce_scatter_into", None)
    if not callable(fn):
        return False
    if tensor.ndim != 2 or tensor.dtype != torch.bfloat16:
        return False
    if out.ndim != 2 or not out.is_contiguous() or out.dtype != torch.bfloat16:
        return False
    m, n_chunk = tensor.shape
    w = handle.world_size
    thresh = handle.min_tokens if min_tokens is None else min_tokens
    if m < thresh or (m % w) != 0:
        return False
    m_shard = m // w
    out_row_stride = out.shape[1]
    if out.shape[0] != m_shard:
        return False
    if (n_chunk % 16) != 0 or (out_col_off % 16) != 0 or (out_row_stride % 16) != 0:
        return False
    if out_col_off < 0 or out_col_off + n_chunk > out_row_stride:
        return False
    if m * n_chunk * 2 > handle.slot_data_bytes:
        return False
    fn(tensor, handle.ctx_id, out, out_col_off)
    return True


def ub_rs_get_slot_tensor(comm_group, slot: int, m: int, n: int) -> torch.Tensor | None:
    """Return zero-copy [m, n] BF16 view backed by symmetric UB slot (for MatMulV3 out=sym)."""
    handle = getattr(comm_group, "_ub_rs_handle", None)
    if handle is None or not handle.enabled:
        return None
    if m * n * 2 > handle.slot_data_bytes:
        return None
    ops_ns = getattr(torch.ops, "_C_ascend", None)
    fn = getattr(ops_ns, "ub_rs_get_slot_tensor", None)
    if not callable(fn):
        return None
    return fn(handle.ctx_id, slot, m, n)


def ub_rs_reduce_slot_into(
    comm_group,
    slot: int,
    out: torch.Tensor,
    m_shard: int,
    n_chunk: int,
    out_col_off: int = 0,
) -> bool:
    """Zero-copy All-8-In-Flight strided Direct-UB ReduceScatter from sym_slot[slot] -> out[:, out_col_off:]."""
    handle = getattr(comm_group, "_ub_rs_handle", None)
    if handle is None or not handle.enabled:
        return False
    ops_ns = getattr(torch.ops, "_C_ascend", None)
    fn = getattr(ops_ns, "ub_reduce_scatter_slot", None)
    if not callable(fn):
        return False
    if out.ndim != 2 or not out.is_contiguous() or out.dtype != torch.bfloat16:
        return False
    if out.shape[0] != m_shard or (n_chunk % 16) != 0 or (out_col_off % 16) != 0 or (out.shape[1] % 16) != 0:
        return False
    if out_col_off < 0 or out_col_off + n_chunk > out.shape[1]:
        return False
    if handle.world_size * m_shard * n_chunk * 2 > handle.slot_data_bytes:
        return False
    fn(out, handle.ctx_id, slot, m_shard, n_chunk, out_col_off)
    return True
