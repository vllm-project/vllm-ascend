# SPDX-License-Identifier: Apache-2.0
"""Ascend 950DT 0-HBM WeightSwitch-Safe 2-Chunk N-Split O_proj GEMM || RS Pipeline.

Eliminates exposed O_proj GEMM + ReduceScatter serialization across all 93 main
layers (69 KDA + 24 DSA) and 5 DSpark layers on intra-node localTP8 with:
- 0.00 MB extra weight HBM (replaces full 21 MiB weight with two 10.5 MiB KN_NZ
  halves during process_weights_after_loading, with RL weight_loader auto-restore,
  in-place ACLGraph pointer invariance, and WeightSwitch ND reconstruction).
- 100% lossless BF16 numerics (N-split is mathematically identical to unsplit).
- ZERO record_stream calls inside ACLGraph capture (#206 leak-free: all tensors
  are allocated on main_stream and kept live until after main_stream.wait_stream).

Supported modes via ``VLLM_ASCEND_OPROJ_PIPE_MODE``:
- ``pipe2`` (default when OptC v2 zero-copy slot ops are present):
    Dual-slot zero-copy AIC || 64-AIV Direct-UB (ZERO Stage-1 copy, ZERO ConcatD,
    ZERO CCU -> works uniformly from M=128 bs=2 up to M=2340 HiSparse bs=32!).
      main (AIC): GEMM(c0) -> sym0 -> ev_g0
      comm (AIV): wait(ev_g0) -> ub_reduce_scatter_slot(sym0 -> out[:, :n0])
      main (AIC): GEMM(c1) -> sym1  [100% overlapped with RS(c0)!]
      main (AIV): wait(comm) -> ub_reduce_scatter_slot(sym1 -> out[:, n0:])
- ``hybrid`` (default fallback when only C42 copy-in ub_reduce_scatter is present):
    Dual-engine AIC + CCU(c0) + 64-AIV Direct-UB(c1) concurrently for M <= 512
    (c0 <= 3.50 MiB < 4 MiB CCU->AICPU cliff), auto-switching to ``pipe2`` above 512.
- ``zerocopy``:
    Single-chunk MatMulV3 KN_NZ -> sym0 -> All-8-In-Flight Direct-UB RS (no N-split).
- ``off``:
    Disable pipelining and run stock sequential GEMM + ReduceScatter.
"""

from __future__ import annotations

import os
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist
from vllm.logger import logger

from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_NZ,
    ensure_nd_weight,
    npu_stream_switch,
    oproj_comm_overlap_stream,
)

_VALID_PIPE_MODES = ("pipe2", "hybrid", "zerocopy", "off")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def get_oproj_pipe_mode() -> str:
    raw = os.environ.get("VLLM_ASCEND_OPROJ_PIPE_MODE")
    if raw is None or raw.strip() == "":
        _, _, get_slot, rs_slot = _get_ub_rs_ops()
        return "pipe2" if (callable(get_slot) and callable(rs_slot)) else "hybrid"
    mode = raw.strip().lower()
    if mode not in _VALID_PIPE_MODES:
        logger.warning("Invalid VLLM_ASCEND_OPROJ_PIPE_MODE=%r; falling back to 'off'", mode)
        return "off"
    return mode


def is_oproj_split_mode() -> bool:
    return get_oproj_pipe_mode() in ("pipe2", "hybrid")


def get_oproj_pipe_min_m() -> int:
    return max(16, _parse_int_env("VLLM_ASCEND_OPROJ_PIPE_MIN_M", 128))


def get_oproj_hybrid_max_m() -> int:
    return max(16, _parse_int_env("VLLM_ASCEND_OPROJ_HYBRID_MAX_M", 512))


def is_oproj_split_zero_hbm() -> bool:
    return _parse_bool_env("VLLM_ASCEND_OPROJ_SPLIT_ZERO_HBM", True)


def _compute_split_cols(total_n: int) -> tuple[int, int] | None:
    """Split N into two 16-aligned halves (e.g. 7168 -> 3584 + 3584)."""
    if total_n < 64 or (total_n % 32) != 0:
        return None
    n0 = ((total_n // 2) // 16) * 16
    n1 = total_n - n0
    if n0 < 16 or n1 < 16 or (n0 % 16) != 0 or (n1 % 16) != 0:
        return None
    return n0, n1


def _install_rl_reload_weight_loader(layer: torch.nn.Module, full_shape: tuple[int, int]) -> None:
    """Ensure RL weight reload restores layer.weight.data if freed for 0-MB HBM."""
    param = getattr(layer, "weight", None)
    if param is None:
        return
    orig_loader = getattr(param, "weight_loader", None)
    if orig_loader is None or getattr(orig_loader, "_oproj_split_restore_wrapped", False):
        return

    @wraps(orig_loader)
    def _wrapped_loader(target_param: torch.nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any):
        if target_param.data.numel() == 0:
            with torch.no_grad():
                target_param.data = torch.empty(full_shape, dtype=target_param.dtype, device=target_param.device)
        return orig_loader(target_param, loaded_weight, *args, **kwargs)

    _wrapped_loader._oproj_split_restore_wrapped = True  # type: ignore[attr-defined]
    param.weight_loader = _wrapped_loader


def _format_cast_kn_nz(w_nk_nd: torch.Tensor) -> torch.Tensor:
    w_kn = w_nk_nd.t().contiguous()
    if w_kn.device.type == "npu":
        import torch_npu

        return torch_npu.npu_format_cast(w_kn, ACL_FORMAT_FRACTAL_NZ)
    return w_kn


@torch.no_grad()
def prepare_oproj_split_kn_nz(layer: torch.nn.Module, *, force: bool = False) -> bool:
    """Convert an OProjRowParallelOp BF16 weight [N, K] into two KN FRACTAL_NZ
    halves ([K, N0], [K, N1]) with 0.00 MB extra HBM and RL-reload pointer
    stability.

    Returns True iff split weights were prepared and the caller should skip
    converting/retaining the full unsplit weight.
    """
    if not force and not is_oproj_split_mode():
        return False
    if getattr(layer, "_weight_switch_active", False):
        return False
    if getattr(layer, "bias", None) is not None:
        return False

    custom_op = getattr(layer, "custom_op", None)
    if custom_op is None or type(custom_op).__name__ != "OProjRowParallelOp":
        return False

    comm_group = getattr(custom_op, "comm_group", None)
    handle = getattr(comm_group, "_ub_rs_handle", None) if comm_group is not None else None
    if not force and (handle is None or not getattr(handle, "enabled", False)):
        return False

    param = getattr(layer, "weight", None)
    if param is None or param.is_meta:
        return False
    weight = param.data
    if weight.numel() == 0 and getattr(layer, "_bf16_kn_nz_split", None) is not None:
        return True
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        return False
    if not force and weight.device.type != "npu":
        return False

    total_n, total_k = int(weight.shape[0]), int(weight.shape[1])
    if total_k < 16:
        return False
    split_cols = _compute_split_cols(total_n)
    if split_cols is None:
        return False
    n0, n1 = split_cols

    w_nd = ensure_nd_weight(weight)
    w0_kn_nz = _format_cast_kn_nz(w_nd[:n0])
    w1_kn_nz = _format_cast_kn_nz(w_nd[n0:])

    existing = getattr(layer, "_bf16_kn_nz_split", None)
    if (
        existing is not None
        and len(existing) == 2
        and existing[0].shape == w0_kn_nz.shape
        and existing[1].shape == w1_kn_nz.shape
        and existing[0].dtype == w0_kn_nz.dtype
        and existing[0].device == w0_kn_nz.device
    ):
        # Preserve exact device pointers across RL weight reloads for ACLGraph!
        existing[0].copy_(w0_kn_nz)
        existing[1].copy_(w1_kn_nz)
    else:
        layer._bf16_kn_nz_split = (w0_kn_nz, w1_kn_nz)

    layer._bf16_kn_nz_split_cols = (n0, n1)
    layer._bf16_kn_nz_split_shape = (total_n, total_k)

    if is_oproj_split_zero_hbm():
        _install_rl_reload_weight_loader(layer, (total_n, total_k))
        if hasattr(layer, "_bf16_kn_nz_buf"):
            layer._bf16_kn_nz_buf = None
        param.data = torch.empty((0,), dtype=w_nd.dtype, device=w_nd.device)

    return True


@torch.no_grad()
def reconstruct_oproj_split_weight_nd(layer: torch.nn.Module) -> torch.Tensor | None:
    """Reconstruct contiguous ND [N, K] weight from _bf16_kn_nz_split (for WeightSwitch)."""
    split_w = getattr(layer, "_bf16_kn_nz_split", None)
    if split_w is None or len(split_w) != 2:
        return None
    w0_nd = ensure_nd_weight(split_w[0].t())
    w1_nd = ensure_nd_weight(split_w[1].t())
    return torch.cat((w0_nd, w1_nd), dim=0).contiguous()


def apply_oproj_split_fallback(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fallback linear apply for prefill/non-pipelined callers when weight is N-split."""
    split_w = getattr(layer, "_bf16_kn_nz_split", None)
    if split_w is None or bias is not None:
        return None
    w0, w1 = split_w
    return torch.cat((torch.matmul(x, w0), torch.matmul(x, w1)), dim=-1)


def _get_ub_rs_ops():
    ops_ns = getattr(torch.ops, "_C_ascend", None)
    if ops_ns is None:
        return None, None, None, None
    ub_rs = getattr(ops_ns, "ub_reduce_scatter", None)
    ub_rs_into = getattr(ops_ns, "ub_reduce_scatter_into", None)
    get_slot = getattr(ops_ns, "ub_rs_get_slot_tensor", None)
    rs_slot = getattr(ops_ns, "ub_reduce_scatter_slot", None)
    return ub_rs, ub_rs_into, get_slot, rs_slot


def _hccl_reduce_scatter_into(comm_group: Any, out: torch.Tensor, inp: torch.Tensor) -> None:
    """In-place HCCL reduce_scatter_tensor (zero allocation on aux comm_stream)."""
    dev_group = getattr(comm_group, "device_group", None)
    if dev_group is not None:
        dist.reduce_scatter_tensor(out, inp, group=dev_group)
        return
    # Unit-test fallback when comm_group is a lightweight mock without device_group
    out.copy_(comm_group.reduce_scatter(inp, dim=0))


def _resolve_out_buf(
    out: torch.Tensor | None,
    local_m: int,
    total_n: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if (
        out is not None
        and out.shape == (local_m, total_n)
        and out.dtype == dtype
        and out.device == device
        and out.is_contiguous()
    ):
        return out
    return torch.empty((local_m, total_n), dtype=dtype, device=device)


def _run_hybrid_n_split(
    op: Any,
    input_parallel: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    n0: int,
    n1: int,
    ctx_id: int,
    local_m: int,
    ub_rs: Any,
    ub_rs_into: Any,
    get_slot: Any,
    rs_slot: Any,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dual-engine 2-chunk pipeline (ZERO record_stream for #206 ACLGraph safety):
    AIC GEMM(c0) -> CCU RS(c0) || [AIC GEMM(c1) -> 64-AIV Direct-UB RS(c1)].
    """
    m = int(input_parallel.shape[0])
    main_stream = torch.npu.current_stream()
    comm_stream = oproj_comm_overlap_stream()

    # Allocate y0 and out0 on main_stream and keep alive past wait_stream (zero record_stream!).
    y0 = torch.matmul(input_parallel, w0)
    out0 = torch.empty((local_m, n0), dtype=y0.dtype, device=y0.device)
    ev_g0 = main_stream.record_event()

    # Chunk 0 ReduceScatter on comm_stream (CCU engine, zero AIC/AIV)
    with npu_stream_switch(comm_stream, enabled=True):
        comm_stream.wait_event(ev_g0)
        _hccl_reduce_scatter_into(op.comm_group, out0, y0)

    # Chunk 1 GEMM + 64-AIV Direct-UB RS on main_stream (concurrent with CCU(c0))
    if callable(get_slot) and callable(rs_slot):
        # OptC v2 zero-copy path: MatMul directly into sym_slot[0] -> strided write to output[:, n0:]!
        sym0 = get_slot(ctx_id, 0, m, n1)
        torch.matmul(input_parallel, w1, out=sym0)
        output = _resolve_out_buf(out, local_m, n0 + n1, input_parallel.dtype, input_parallel.device)
        rs_slot(output, ctx_id, 0, local_m, n1, n0)
        main_stream.wait_stream(comm_stream)
        output[:, :n0].copy_(out0)
        # Keep y0/out0 alive strictly until after main_stream joined comm_stream.
        del y0, out0, sym0
        return output

    y1 = torch.matmul(input_parallel, w1)
    if callable(ub_rs_into):
        output = _resolve_out_buf(out, local_m, n0 + n1, y1.dtype, y1.device)
        ub_rs_into(y1, ctx_id, output, n0)
        main_stream.wait_stream(comm_stream)
        output[:, :n0].copy_(out0)
        del y0, out0, y1
        return output

    out1 = ub_rs(y1, ctx_id)
    main_stream.wait_stream(comm_stream)
    output = torch.cat((out0, out1), dim=-1)
    del y0, out0, y1, out1
    return output


def _run_pipe2_n_split(
    input_parallel: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    n0: int,
    n1: int,
    ctx_id: int,
    local_m: int,
    ub_rs: Any,
    ub_rs_into: Any,
    get_slot: Any,
    rs_slot: Any,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dual-slot zero-copy 2-chunk AIC || 64-AIV Direct-UB pipeline (ZERO CCU, ZERO ConcatD,
    ZERO Stage-1 copy, ZERO record_stream!).
    """
    m = int(input_parallel.shape[0])
    main_stream = torch.npu.current_stream()
    comm_stream = oproj_comm_overlap_stream()

    if callable(get_slot) and callable(rs_slot):
        sym0 = get_slot(ctx_id, 0, m, n0)
        sym1 = get_slot(ctx_id, 1, m, n1)
        output = _resolve_out_buf(out, local_m, n0 + n1, input_parallel.dtype, input_parallel.device)

        # Chunk 0 GEMM directly into sym_slot[0] (main_stream, AIC 32/0)
        torch.matmul(input_parallel, w0, out=sym0)
        ev_g0 = main_stream.record_event()

        # Chunk 0 Direct-UB RS from sym_slot[0] -> output[:, :n0] (comm_stream, 64-AIV)
        with npu_stream_switch(comm_stream, enabled=True):
            comm_stream.wait_event(ev_g0)
            rs_slot(output, ctx_id, 0, local_m, n0, 0)

        # Chunk 1 GEMM directly into sym_slot[1] (main_stream, AIC 32/0 — overlapped with RS(c0)!)
        torch.matmul(input_parallel, w1, out=sym1)

        # Join RS(c0) before launching RS(c1) -> output[:, n0:] (ZERO ConcatD!)
        main_stream.wait_stream(comm_stream)
        rs_slot(output, ctx_id, 1, local_m, n1, n0)
        del sym0, sym1
        return output

    y0 = torch.matmul(input_parallel, w0)
    ev_g0 = main_stream.record_event()

    if callable(ub_rs_into):
        output = _resolve_out_buf(out, local_m, n0 + n1, y0.dtype, y0.device)
        with npu_stream_switch(comm_stream, enabled=True):
            comm_stream.wait_event(ev_g0)
            ub_rs_into(y0, ctx_id, output, 0)
        y1 = torch.matmul(input_parallel, w1)
        main_stream.wait_stream(comm_stream)
        ub_rs_into(y1, ctx_id, output, n0)
        del y0, y1
        return output

    with npu_stream_switch(comm_stream, enabled=True):
        comm_stream.wait_event(ev_g0)
        out0 = ub_rs(y0, ctx_id)
    y1 = torch.matmul(input_parallel, w1)
    main_stream.wait_stream(comm_stream)
    out1 = ub_rs(y1, ctx_id)
    output = torch.cat((out0, out1), dim=-1)
    del y0, y1, out0, out1
    return output


def maybe_run_oproj_pipelined(
    op: Any,
    input_parallel: torch.Tensor,
    bias_: torch.Tensor | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute pipelined O_proj GEMM + ReduceScatter when eligible; else return None."""
    mode = get_oproj_pipe_mode()
    if mode == "off" or bias_ is not None:
        return None
    if input_parallel.ndim != 2 or input_parallel.dtype != torch.bfloat16:
        return None

    comm_group = getattr(op, "comm_group", None)
    handle = getattr(comm_group, "_ub_rs_handle", None) if comm_group is not None else None
    if handle is None or not getattr(handle, "enabled", False):
        return None

    ub_rs, ub_rs_into, get_slot, rs_slot = _get_ub_rs_ops()
    m = int(input_parallel.shape[0])
    w_size = int(handle.world_size)
    if w_size < 2 or m <= 0 or (m % w_size) != 0:
        return None
    local_m = m // w_size

    # Mode: single-chunk zero-copy OptC v2 (no N-split)
    if mode == "zerocopy":
        if not (callable(get_slot) and callable(rs_slot)):
            return None
        layer = op.layer
        w_kn = getattr(layer, "_bf16_kn_nz_buf", None)
        if w_kn is None:
            w_param = layer.weight
            if w_param.numel() == 0 or w_param.ndim != 2:
                return None
            w_kn = w_param.t()
        total_n = int(w_kn.shape[1])
        if (total_n % 16) != 0 or ((local_m * total_n) % 16) != 0 or m * total_n * 2 > int(handle.slot_data_bytes):
            return None
        sym0 = get_slot(int(handle.ctx_id), 0, m, total_n)
        torch.matmul(input_parallel, w_kn, out=sym0)
        output = _resolve_out_buf(out, local_m, total_n, input_parallel.dtype, input_parallel.device)
        rs_slot(output, int(handle.ctx_id), 0, local_m, total_n, 0)
        del sym0
        return output

    if m < get_oproj_pipe_min_m():
        return None
    if not (callable(ub_rs) or callable(ub_rs_into) or (callable(get_slot) and callable(rs_slot))):
        return None

    split_w = getattr(op.layer, "_bf16_kn_nz_split", None)
    split_cols = getattr(op.layer, "_bf16_kn_nz_split_cols", None)
    if split_w is None or split_cols is None:
        return None

    w0, w1 = split_w
    n0, n1 = split_cols
    max_chunk_n = max(n0, n1)
    if ((local_m * n0) % 16) != 0 or ((local_m * n1) % 16) != 0:
        return None
    if m * max_chunk_n * 2 > int(handle.slot_data_bytes):
        return None

    # Use hybrid dual-engine only when explicitly selected and c0 stays safely below 4 MiB CCU->AICPU cliff;
    # auto-switch to pipe2 above 512 (e.g. HiSparse M=640..1024).
    use_hybrid = (mode == "hybrid") and (m <= get_oproj_hybrid_max_m()) and (m * n0 * 2 < 4 * 1024 * 1024)
    if use_hybrid:
        return _run_hybrid_n_split(
            op,
            input_parallel,
            w0,
            w1,
            n0,
            n1,
            int(handle.ctx_id),
            local_m,
            ub_rs,
            ub_rs_into,
            get_slot,
            rs_slot,
            out=out,
        )
    return _run_pipe2_n_split(
        input_parallel,
        w0,
        w1,
        n0,
        n1,
        int(handle.ctx_id),
        local_m,
        ub_rs,
        ub_rs_into,
        get_slot,
        rs_slot,
        out=out,
    )
