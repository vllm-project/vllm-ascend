# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure AscendC Python wrappers for Qwen3.8-Flash-Next BF16 GDN RecoverSSM."""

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
_WS_CACHE: dict[tuple[int | None, int, int, int], tuple[Lock, int, tuple[torch.Tensor, ...] | None]] = {}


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
    if tile is None or dim_stride != 1:
        raise ValueError(
            f"Unsupported AscendC compact geometry: channels={channels}, history={conv_history_len}, "
            f"align={align_mode}, dim_stride={dim_stride}"
        )
    torch.ops._C_ascend.gdn_recoverssm_compact(
        conv_state_ref, conv_state_base_addrs, conv_state_block_strides, conv_state_token_strides,
        state_indices, commit_lens, final_state_indices, boundary_state_indices, boundary_recovery_lens,
        rows, layers, state_indices.stride(0), null_block_id, channels, conv_history_len, tile, bool(align_mode),
    )


def _alloc_bf16_workspace(device: torch.device, rows: int, num_k_heads: int, gqa_ratio: int) -> tuple[torch.Tensor, ...]:
    jobs = max(rows, 1) * num_k_heads
    return (
        torch.empty((jobs, 8, 128), dtype=torch.bfloat16, device=device),
        torch.empty((jobs, 48), dtype=torch.float32, device=device),
        torch.empty((48, 16, gqa_ratio * 128), dtype=torch.float32, device=device),
        torch.empty((48, 16, 16), dtype=torch.float32, device=device),
        torch.empty(((rows + 1) * 4,), dtype=torch.int32, device=device),
    )


@contextmanager
def _bf16_workspace(device: torch.device, stream: int, rows: int, num_k_heads: int, gqa_ratio: int, capturing: bool):
    if capturing:
        yield _alloc_bf16_workspace(device, rows, num_k_heads, gqa_ratio)
        return
    key = (device.index, stream, num_k_heads, gqa_ratio)
    with _WS_LOCK:
        entry = _WS_CACHE.get(key)
        if entry is None:
            entry = (Lock(), 0, None)
            _WS_CACHE[key] = entry
    lock = entry[0]
    with lock:
        _, cap_rows, bufs = _WS_CACHE[key]
        if cap_rows < rows or bufs is None:
            bufs = _alloc_bf16_workspace(device, rows, num_k_heads, gqa_ratio)
            _WS_CACHE[key] = (lock, rows, bufs)
        yield bufs


def prepare_verify_exp_a_log(a_log: torch.Tensor) -> torch.Tensor:
    """Prepare the layer-owned exp(A_log) constant."""
    if a_log.ndim != 1 or not (1 <= a_log.shape[0] <= 32) or a_log.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Expected 1D log decay constants with 1..32 heads, got shape={tuple(a_log.shape)}")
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
    num_k_heads, num_v_heads = q.shape[2], v.shape[2]
    if (
        num_k_heads < 1
        or num_v_heads % num_k_heads != 0
        or num_v_heads > 32
        or (num_v_heads // num_k_heads) not in (2, 3)
        or q.shape[-1] != HEAD_DIM
        or v.shape[-1] != HEAD_DIM
    ):
        raise ValueError(
            f"Unsupported BF16 Verify head geometry: hk={num_k_heads}, hv={num_v_heads}, "
            f"dk={q.shape[-1]}, dv={v.shape[-1]}"
        )
    gqa_ratio = num_v_heads // num_k_heads
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if tokens == 0 or rows == 0:
        return out

    pages = checkpoint_state.shape[0]
    a_2d, b_2d = a.view(tokens, num_v_heads), b.view(tokens, num_v_heads)
    if z is None:
        norm_mode, norm_z, norm_w, eps_val = 0, v, v, 1e-6
    else:
        if norm_activation not in _NORM_MODE_MAP or norm_weight is None or norm_eps is None:
            raise ValueError("Invalid fused gated RMSNorm arguments")
        norm_mode, norm_z, norm_w, eps_val = _NORM_MODE_MAP[norm_activation], z.contiguous(), norm_weight, float(norm_eps)

    stream = torch.npu.current_stream(q.device).npu_stream
    capturing = torch.npu.is_current_stream_capturing()
    with _bf16_workspace(q.device, stream, rows, num_k_heads, gqa_ratio, capturing) as (
        packed, gates, projection, gram, owned_meta
    ):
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
            q.stride(1), k.stride(1), a_2d.stride(0), b_2d.stride(0),
            num_k_heads, gqa_ratio, exp_a_log is not None,
        )
        torch.ops._C_ascend.gdn_recoverssm_verify_bf16_cube(
            checkpoint_state, meta_tensor[: (rows + 1) * 4], packed, gates, projection, gram, v,
            replay_cache, out, norm_z, norm_w, pages, replay_cache.stride(0), v.stride(1),
            eps_val, num_k_heads, gqa_ratio, rows * num_k_heads > 64, norm_mode,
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
    num_v_heads = state.shape[1]
    if (
        state.dtype != torch.bfloat16
        or spec_query_len != 4
        or not (1 <= num_v_heads <= 32)
        or state.shape[2:] != (128, 128)
    ):
        raise ValueError(f"Unexpected BF16 Commit ABI: dtype={state.dtype}, shape={tuple(state.shape)}")
    if rows == 0 or layers == 0:
        return
    torch.ops._C_ascend.gdn_recoverssm_commit_bf16(
        state, replay, table, indices, lens, final, boundary, recovery,
        rows, layers, indices.stride(0), num_v_heads, bool(align_mode),
    )


__all__ = [
    "HEAD_DIM",
    "REPLAY_RECORD_DIM",
    "gdn_recoverssm_commit_bf16",
    "gdn_recoverssm_compact",
    "gdn_recoverssm_verify_bf16",
    "has_ascendc_recoverssm_ops",
    "prepare_verify_exp_a_log",
    "prepare_verify_step_meta",
    "select_compact_tile",
]
