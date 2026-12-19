# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AscendC wrappers for Atlas A3 BF16 GDN RecoverSSM."""

from contextlib import contextmanager
from threading import Lock

import torch

HEAD_DIM = 128
REPLAY_RECORD_DIM = 2 * HEAD_DIM + 1  # correction, key, decay
_MAX_WINDOW = 4
_MAX_VALUE_HEADS = 32
_META_WIDTH = 4
_PADDED_GATE_LANES = 4  # Value heads per key head, padded to match the kernel layout.
_GATE_WIDTH = _MAX_WINDOW * (2 * _PADDED_GATE_LANES + 2)  # Decay, beta and two Q/K norms.
_CUBE_TILE = 16
_A3_CUBE_CORES = 24
_WORKSPACE_SLOTS = 2 * _A3_CUBE_CORES  # Double-buffered projections and Gram matrices.
_PREFETCH_JOB_THRESHOLD = 64

_COMPACT_UB_LIMIT_BYTES = 184 * 1024
_COMPACT_CACHED_LAYERS = 64
_COMPACT_MAX_ROWS = 256
# Match Compact's three int64 layer tables and int32 active row indices in UB.
_COMPACT_METADATA_BYTES = 3 * _COMPACT_CACHED_LAYERS * 8 + _COMPACT_MAX_ROWS * 4
_COMPACT_TILE_CANDIDATES = (2560, 1024, 512, 256, 128)
_NORM_MODE_MAP = {"silu": 1, "swish": 1, "sigmoid": 2}

_WS_LOCK = Lock()
_WS_CACHE: dict[tuple[int | None, int, int, int], tuple[Lock, int, tuple[torch.Tensor, ...] | None]] = {}


def has_ascendc_recoverssm_ops() -> bool:
    """Return whether the compiled _C_ascend GDN RecoverSSM AscendC ops are available."""
    # All four ops register together. Older libraries lack this metadata entry point.
    return hasattr(torch.ops._C_ascend, "gdn_recoverssm_prepare_metadata")


def select_compact_tile(channels: int, history: int, align: bool) -> int | None:
    """Choose the largest channel tile dividing ``channels`` within the A3 UB budget."""
    if channels <= 0 or history <= 0:
        return None
    buffers = 2 if align else 1
    max_channels = (_COMPACT_UB_LIMIT_BYTES - _COMPACT_METADATA_BYTES) // (buffers * history * torch.bfloat16.itemsize)
    for tile in _COMPACT_TILE_CANDIDATES:
        if channels % tile == 0 and tile <= max_channels:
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
    """Compact convolution states in place across layers.

    Only conv_state_ref tracks mutation. Keep all storage in conv_state_base_addrs
    alive and serialize access until the kernel completes.
    """
    # The shared backend signature includes per-layer strides. A3 requires unit stride for every layer.
    if not state_indices.numel() or not conv_state_base_addrs.numel():
        return
    channels = conv_state_ref.shape[1]
    tile = select_compact_tile(channels, conv_history_len, align_mode)
    if tile is None or dim_stride != 1:
        raise ValueError(
            f"Unsupported AscendC compact geometry: channels={channels}, history={conv_history_len}, "
            f"align={align_mode}, dim_stride={dim_stride}"
        )
    torch.ops._C_ascend.gdn_recoverssm_compact(
        conv_state_ref,
        conv_state_base_addrs,
        conv_state_block_strides,
        conv_state_token_strides,
        state_indices,
        commit_lens,
        final_state_indices,
        boundary_state_indices,
        boundary_recovery_lens,
        null_block_id,
        conv_history_len,
        tile,
        align_mode,
    )


def _alloc_bf16_workspace(
    device: torch.device, rows: int, num_k_heads: int, value_heads_per_key_head: int
) -> tuple[torch.Tensor, ...]:
    jobs = rows * num_k_heads
    return (
        torch.empty((jobs, 2 * _MAX_WINDOW, HEAD_DIM), dtype=torch.bfloat16, device=device),
        torch.empty((jobs, _GATE_WIDTH), dtype=torch.float32, device=device),
        torch.empty(
            (_WORKSPACE_SLOTS, _CUBE_TILE, value_heads_per_key_head * HEAD_DIM), dtype=torch.float32, device=device
        ),
        torch.empty((_WORKSPACE_SLOTS, _CUBE_TILE, _CUBE_TILE), dtype=torch.float32, device=device),
    )


@contextmanager
def _bf16_workspace(device: torch.device, rows: int, num_k_heads: int, value_heads_per_key_head: int):
    # Captured buffers belong to the graph. Eager launches share storage only on the same stream.
    if torch.npu.is_current_stream_capturing():
        yield _alloc_bf16_workspace(device, rows, num_k_heads, value_heads_per_key_head)
        return
    key = (device.index, torch.npu.current_stream(device).npu_stream, num_k_heads, value_heads_per_key_head)
    with _WS_LOCK:
        if key not in _WS_CACHE:
            _WS_CACHE[key] = (Lock(), 0, None)
        lock = _WS_CACHE[key][0]
    with lock:
        _, cap_rows, bufs = _WS_CACHE[key]
        if cap_rows < rows or bufs is None:
            bufs = _alloc_bf16_workspace(device, rows, num_k_heads, value_heads_per_key_head)
            _WS_CACHE[key] = (lock, rows, bufs)
        yield bufs


def prepare_verify_exp_a_log(a_log: torch.Tensor) -> torch.Tensor:
    """Prepare the layer-owned exp(A_log) constant."""
    if (
        a_log.ndim != 1
        or not 1 <= a_log.numel() <= _MAX_VALUE_HEADS
        or a_log.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(f"Invalid decay constants: shape={a_log.shape}, dtype={a_log.dtype}")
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
    """Build compacted [rows + 1, 4] step metadata shared across all GDN layers."""
    rows = state_indices.numel()
    if out is None:
        out = torch.empty((rows + 1, _META_WIDTH), dtype=torch.int32, device=state_indices.device)
    if rows == 0 or tokens == 0:
        out[0, 0].zero_()
        return out
    torch.ops._C_ascend.gdn_recoverssm_prepare_metadata(
        query_start_loc, state_indices, out, tokens, pages, state_stride // HEAD_DIM
    )
    return out


def _supports_layout(key_dim: int, value_dim: int, window: int) -> bool:
    return 2 <= window <= _MAX_WINDOW and key_dim == value_dim == HEAD_DIM


def supports_recoverssm(
    dtype: torch.dtype, key_heads: int, value_heads: int, key_dim: int, value_dim: int, window: int
) -> bool:
    """Check the local checkpoint and head layout before binding the A3 backend."""
    return (
        dtype == torch.bfloat16
        and _supports_layout(key_dim, value_dim, window)
        and 1 <= value_heads <= _MAX_VALUE_HEADS
        and value_heads in (2 * key_heads, 3 * key_heads)
    )


def _gate_view(gate: torch.Tensor, tokens: int, heads: int) -> torch.Tensor:
    # DMA accepts a gap between rows, but not a gap between heads or overlapping rows.
    gate = gate.reshape(tokens, heads)
    return gate if gate.stride(1) == 1 and gate.stride(0) >= heads else gate.contiguous()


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
    """Verify up to four GDN tokens without modifying the BF16 checkpoint.

    Cube computes checkpoint projections and pairwise dot products. Vector cores
    solve the triangular recurrence in FP32 and optionally apply gated RMSNorm.
    Cache each correction, normalized key and decay for the accepted prefix.
    """
    if not use_qk_l2norm_in_kernel or scale not in (None, HEAD_DIM**-0.5):
        raise ValueError("Unsupported BF16 Verify parameters")
    if softplus_beta != 1.0 or softplus_threshold != 20.0:
        raise ValueError("BF16 Verify requires default softplus parameters")
    rows, tokens = state_indices.numel(), q.shape[1]
    num_k_heads, num_v_heads = q.shape[2], v.shape[2]
    # Bound workspace sizes before allocation. The binding checks the actual state and head ratio.
    if not (1 <= num_k_heads <= num_v_heads <= _MAX_VALUE_HEADS) or not _supports_layout(
        q.shape[-1], v.shape[-1], spec_query_len
    ):
        raise ValueError(f"Unsupported BF16 Verify geometry: q={q.shape}, v={v.shape}, window={spec_query_len}")
    value_heads_per_key_head = num_v_heads // num_k_heads
    if out is None:
        # Verify writes only active tokens. Zero padding on every graph replay.
        out = torch.zeros(v.shape, dtype=v.dtype, device=v.device)
    if tokens == 0 or rows == 0:
        return out

    if z is None:
        norm_mode, norm_z, norm_w, eps_val = 0, v, v, 1e-6
    else:
        if norm_activation not in _NORM_MODE_MAP or norm_weight is None or norm_eps is None:
            raise ValueError("Invalid fused gated RMSNorm arguments")
        norm_mode = _NORM_MODE_MAP[norm_activation]
        norm_z, norm_w, eps_val = z.contiguous(), norm_weight, float(norm_eps)

    if step_meta is None:
        step_meta = prepare_verify_step_meta(
            query_start_loc,
            state_indices,
            pages=checkpoint_state.shape[0],
            state_stride=checkpoint_state.stride(0),
            tokens=tokens,
        )
    if exp_a_log is None:
        exp_a_log = prepare_verify_exp_a_log(A_log)
    with _bf16_workspace(q.device, rows, num_k_heads, value_heads_per_key_head) as workspace:
        torch.ops._C_ascend.gdn_recoverssm_verify_bf16(
            q,
            k,
            _gate_view(a, tokens, num_v_heads),
            _gate_view(b, tokens, num_v_heads),
            exp_a_log.float(),
            dt_bias.float(),
            step_meta,
            *workspace,
            checkpoint_state,
            v,
            replay_cache,
            out,
            norm_z,
            norm_w,
            eps_val,
            rows * num_k_heads > _PREFETCH_JOB_THRESHOLD,
            norm_mode,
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
    """Commit replay updates in place to the layer states addressed by table.

    Only state tracks mutation. Keep all referenced storage alive and serialize
    access until the kernel completes.
    """
    if state.ndim != 4 or not _supports_layout(state.shape[2], state.shape[3], spec_query_len):
        raise ValueError(f"Unexpected BF16 Commit ABI: dtype={state.dtype}, shape={tuple(state.shape)}")
    if not indices.numel() or not table.shape[2]:
        return
    torch.ops._C_ascend.gdn_recoverssm_commit_bf16(
        state,
        replay,
        table,
        indices,
        lens,
        final,
        boundary,
        recovery,
        align_mode,
    )
