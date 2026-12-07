# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure AscendC Python wrappers for GDN RecoverSSM (FP32 and BF16)."""

from contextlib import contextmanager
from threading import Lock

import torch

HEAD_DIM = 128
REPLAY_RECORD_DIM = 257

_COMPACT_UB_LIMIT_BYTES = 184 * 1024
_COMPACT_METADATA_BYTES = 3 * 64 * 8 + 256 * 4
_COMPACT_TILE_CANDIDATES = (2560, 1024, 512, 256, 128)
_NORM_MODE_MAP = {None: 0, "silu": 1, "swish": 1, "sigmoid": 2}

_WS_LOCK = Lock()
_WS_CACHE: dict[tuple[int | None, int], tuple[Lock, int, tuple[torch.Tensor, ...] | None]] = {}


def has_ascendc_recoverssm_ops() -> bool:
    """Return whether the compiled _C_ascend GDN RecoverSSM AscendC ops are available."""
    ops = getattr(torch.ops, "_C_ascend", None)
    return ops is not None and hasattr(ops, "gdn_recoverssm_compact")


def select_compact_tile(channels: int, history: int, align: bool) -> int | None:
    """Choose the largest channel tile dividing ``channels`` within the A3 UB budget."""
    if channels <= 0 or history <= 0:
        return None
    buffers = 2 if align else 1
    for tile in _COMPACT_TILE_CANDIDATES:
        if channels % tile == 0 and buffers * history * tile * 2 + _COMPACT_METADATA_BYTES <= _COMPACT_UB_LIMIT_BYTES:
            return tile
    return None


def gdn_recoverssm_compact(
    conv_state_ref: torch.Tensor,
    conv_state_base_addrs: torch.Tensor,
    conv_state_block_strides: torch.Tensor,
    conv_state_dim_strides: torch.Tensor,
    conv_state_token_strides: torch.Tensor,
    state_indices: torch.Tensor,
    commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    boundary_state_indices: torch.Tensor,
    boundary_recovery_lens: torch.Tensor,
    *,
    conv_history_len: int,
    align_mode: bool,
    dim_stride: int | None,
    null_block_id: int = 0,
) -> None:
    """Dynamic multilayer BF16 conv-state Compact via pure AscendC."""
    del conv_state_dim_strides
    rows, layers = state_indices.numel(), conv_state_base_addrs.numel()
    if rows == 0 or layers == 0:
        return
    channels = conv_state_ref.shape[1]
    tile = select_compact_tile(channels, conv_history_len, align_mode)
    if tile is None or (dim_stride is not None and dim_stride != 1):
        raise ValueError(
            f"Unsupported AscendC compact geometry: channels={channels}, history={conv_history_len}, "
            f"align={align_mode}, dim_stride={dim_stride}"
        )
    torch.ops._C_ascend.gdn_recoverssm_compact(
        conv_state_base_addrs, conv_state_block_strides, conv_state_token_strides,
        state_indices, commit_lens, final_state_indices, boundary_state_indices, boundary_recovery_lens,
        rows, layers, state_indices.stride(0), null_block_id, channels, conv_history_len, tile, bool(align_mode),
    )


def gdn_recoverssm_verify_fp32(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    use_qk_l2norm_in_kernel: bool = True,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure AscendC FP32 Vector Verify preserving BF16 Q/K L2Norm boundary."""
    if q.ndim != 4 or q.shape[0] != 1 or k.shape != q.shape or v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError("Verify FP32 expects flattened [1, tokens, heads, dim] Q/K/V")
    rows, tokens, hk, dim = state_indices.numel(), q.shape[1], q.shape[2], q.shape[3]
    hv = v.shape[2]
    if dim != HEAD_DIM or v.shape[-1] != HEAD_DIM or spec_query_len != 4 or not 1 <= hv <= 32 or hv % hk:
        raise ValueError(f"Unsupported FP32 Verify geometry: hk={hk}, hv={hv}, dim={dim}, window={spec_query_len}")
    if scale not in (None, 128**-0.5) or softplus_beta != 1.0 or softplus_threshold != 20.0:
        raise ValueError("FP32 Verify requires default scale and softplus parameters")
    if use_qk_l2norm_in_kernel:
        from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

        q, k = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous())
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    a_2d, b_2d = a.view(tokens, hv), b.view(tokens, hv)
    torch.ops._C_ascend.gdn_recoverssm_verify_fp32(
        A_log, a_2d, b_2d, dt_bias, q, k, v, checkpoint_state, replay_cache, query_start_loc, state_indices, out,
        rows, hk, hv, checkpoint_state.stride(0), replay_cache.stride(0),
        state_indices.stride(0), a_2d.stride(0), b_2d.stride(0), v.stride(1),
    )
    return out


def gdn_recoverssm_commit_fp32(
    state: torch.Tensor,
    replay: torch.Tensor,
    table: torch.Tensor,
    indices: torch.Tensor,
    lens: torch.Tensor,
    final: torch.Tensor,
    boundary: torch.Tensor,
    recovery: torch.Tensor,
    *,
    spec_query_len: int,
    align_mode: bool,
) -> None:
    """Pure AscendC FP32 forward Commit."""
    layers, rows = table.shape[2], indices.numel()
    if state.dtype != torch.float32 or spec_query_len != 4 or not 1 <= state.shape[1] <= 32:
        raise ValueError("Unexpected FP32 Commit ABI")
    torch.ops._C_ascend.gdn_recoverssm_commit_fp32(
        state, replay, table, indices, lens, final, boundary, recovery,
        layers, rows, state.shape[1], indices.stride(0), bool(align_mode),
    )


def _alloc_bf16_workspace(device: torch.device, rows: int) -> tuple[torch.Tensor, ...]:
    jobs = max(rows, 1) * 8
    return (
        torch.empty((jobs, 8, 128), dtype=torch.bfloat16, device=device),
        torch.empty((jobs, 48), dtype=torch.float32, device=device),
        torch.empty((48, 16, 384), dtype=torch.float32, device=device),
        torch.empty((48, 16, 16), dtype=torch.float32, device=device),
        torch.empty(((rows + 1) * 4,), dtype=torch.int32, device=device),
    )


@contextmanager
def _bf16_workspace(device: torch.device, stream: int, rows: int, capturing: bool):
    if capturing:
        yield _alloc_bf16_workspace(device, rows)
        return
    key = (device.index, stream)
    with _WS_LOCK:
        entry = _WS_CACHE.get(key)
        if entry is None:
            entry = (Lock(), 0, None)
            _WS_CACHE[key] = entry
    lock = entry[0]
    with lock:
        _, cap_rows, bufs = _WS_CACHE[key]
        if cap_rows < rows or bufs is None:
            bufs = _alloc_bf16_workspace(device, rows)
            _WS_CACHE[key] = (lock, rows, bufs)
        yield bufs


def prepare_verify_exp_a_log(a_log: torch.Tensor) -> torch.Tensor:
    """Prepare the layer-owned exp(A_log) constant."""
    if a_log.shape != (24,) or a_log.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected 24 log decay constants")
    return torch.exp(a_log.detach().float()).contiguous()


def prepare_verify_step_meta(
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    pages: int,
    state_stride: int,
    tokens: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build compacted [2 * rows + 1, 4] step metadata shared across all GDN layers."""
    rows = state_indices.numel()
    if out is None:
        out = torch.empty((2 * rows + 1, 4), dtype=torch.int32, device=state_indices.device)
    if rows == 0 or tokens == 0:
        out[0, 0].zero_()
        if rows > 0:
            out[rows + 1 :, 0].fill_(-1)
        return out
    torch.ops._C_ascend.gdn_recoverssm_step_meta(
        query_start_loc, state_indices, out, tokens, rows, state_indices.stride(0), pages, state_stride // 128, 1
    )
    return out


def gdn_recoverssm_verify_bf16(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    out: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_activation: str = "sigmoid",
    exp_a_log: torch.Tensor | None = None,
    step_meta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure AscendC BF16 Verify (step_meta + pack + AIC/AIV cube_pipe + fused gated RMSNorm)."""
    if spec_query_len != 4 or not use_qk_l2norm_in_kernel or scale not in (None, 128**-0.5):
        raise ValueError("Unsupported BF16 Verify parameters")
    if softplus_beta != 1.0 or softplus_threshold != 20.0:
        raise ValueError("BF16 Verify requires default softplus parameters")
    rows, tokens = state_indices.numel(), q.shape[1]
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if tokens == 0 or rows == 0:
        return out

    pages = checkpoint_state.shape[0]
    a_2d, b_2d = a.view(tokens, 24), b.view(tokens, 24)
    if z is None:
        norm_mode, norm_z, norm_w, eps_val = 0, v, v, 1e-6
    else:
        if norm_activation not in _NORM_MODE_MAP or norm_weight is None or norm_eps is None:
            raise ValueError("Invalid fused gated RMSNorm arguments")
        norm_mode, norm_z, norm_w, eps_val = _NORM_MODE_MAP[norm_activation], z.contiguous(), norm_weight, float(norm_eps)

    stream = torch.npu.current_stream(q.device).npu_stream
    capturing = torch.npu.is_current_stream_capturing()
    with _bf16_workspace(q.device, stream, rows, capturing) as (packed, gates, projection, gram, owned_meta):
        if step_meta is None:
            torch.ops._C_ascend.gdn_recoverssm_step_meta(
                query_start_loc, state_indices, owned_meta, tokens, rows,
                state_indices.stride(0), pages, checkpoint_state.stride(0) // 128, 0,
            )
            meta_tensor = owned_meta
        else:
            meta_tensor = step_meta.view(-1)
        alog_tensor = exp_a_log if exp_a_log is not None else A_log
        torch.ops._C_ascend.gdn_recoverssm_pack_verify(
            q, k, a_2d, b_2d, alog_tensor, dt_bias, meta_tensor, packed, gates,
            q.stride(1), k.stride(1), a_2d.stride(0), b_2d.stride(0), exp_a_log is not None,
        )
        torch.ops._C_ascend.gdn_recoverssm_verify_bf16_cube(
            checkpoint_state, meta_tensor[: (rows + 1) * 4], packed, gates, projection, gram, v,
            replay_cache, out, norm_z, norm_w, pages, replay_cache.stride(0), v.stride(1),
            eps_val, rows > 8, norm_mode,
        )
    return out


def gdn_recoverssm_commit_bf16(
    state: torch.Tensor,
    replay: torch.Tensor,
    table: torch.Tensor,
    indices: torch.Tensor,
    lens: torch.Tensor,
    final: torch.Tensor,
    boundary: torch.Tensor,
    recovery: torch.Tensor,
    *,
    spec_query_len: int,
    align_mode: bool,
) -> None:
    """Pure AscendC BF16 backward Commit."""
    rows, layers = indices.numel(), table.shape[2]
    if state.dtype != torch.bfloat16 or spec_query_len != 4 or state.shape[1:] != (24, 128, 128):
        raise ValueError("Unexpected BF16 Commit ABI")
    if rows == 0 or layers == 0:
        return
    torch.ops._C_ascend.gdn_recoverssm_commit_bf16(
        state, replay, table, indices, lens, final, boundary, recovery,
        rows, layers, indices.stride(0), bool(align_mode),
    )


__all__ = [
    "HEAD_DIM",
    "REPLAY_RECORD_DIM",
    "gdn_recoverssm_commit_bf16",
    "gdn_recoverssm_commit_fp32",
    "gdn_recoverssm_compact",
    "gdn_recoverssm_verify_bf16",
    "gdn_recoverssm_verify_fp32",
    "has_ascendc_recoverssm_ops",
    "prepare_verify_exp_a_log",
    "prepare_verify_step_meta",
    "select_compact_tile",
]
