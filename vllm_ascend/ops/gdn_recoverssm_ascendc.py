# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 GDN RecoverSSM dispatch and workspace ownership."""

from functools import lru_cache

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

WINDOWS = range(2, 9)
_MAX_INT = 2**31 - 1
_MAX_ROW_STRIDE = 65536
_MAX_HEADS = _MAX_ROW_STRIDE // 128
_MAX_VERIFY_BLOCKS = 24
# Four projection slots per Cube. BF16 uses two additional conversion slots.
_PROJECTION = 16 * 128 + 16 * 16 + 4 * 16 * 128
_STATE_GROUP = 4 * 128 * 128


@lru_cache(maxsize=8)
def _stream_workspace(device: torch.device, stream: int, elements: int) -> torch.Tensor:
    """Keep a bounded set of workspaces alive across eager layers on the same stream."""
    return torch.empty(elements, device=device, dtype=torch.float32)


@lru_cache(maxsize=8)
def _verify_blocks(device: torch.device) -> int:
    """Avoid a second, partially occupied wave on A3 devices with fewer Cube cores."""
    if device.type != "npu":
        return _MAX_VERIFY_BLOCKS
    props = torch.npu.get_device_properties(device)
    cores = getattr(props, "cube_core_num", None)
    return cores if cores and 0 < cores < _MAX_VERIFY_BLOCKS else _MAX_VERIFY_BLOCKS


def _workspace(state: torch.Tensor, blocks: int) -> torch.Tensor:
    elements = blocks * (4 * _PROJECTION + (2 * _STATE_GROUP if state.dtype == torch.bfloat16 else 0))
    # Let the graph pool own capture addresses. An eager cache eviction must
    # never invalidate a graph, and replay can run on a different stream.
    if state.device.type == "npu":
        if torch.npu.is_current_stream_capturing():
            return torch.empty(elements, device=state.device, dtype=torch.float32)
        stream = torch.npu.current_stream(state.device).npu_stream
    else:
        stream = 0  # CPU dispatch tests mock the native launch.
    return _stream_workspace(state.device, stream, elements)


def _supports_cache(state: torch.Tensor, replay: torch.Tensor, window: int) -> bool:
    if state.ndim != 4 or window not in WINDOWS:
        return False
    pages, heads, dv, dk = state.shape
    pitch = window * 257
    return (
        0 < pages <= _MAX_INT
        and 0 < heads <= _MAX_HEADS
        and dk == dv == 128
        and state.dtype in (torch.float32, torch.bfloat16)
        and replay.dtype == torch.float32
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= heads * 16384
        and replay.shape == (pages, heads, window, 257)
        and replay.stride()[1:] == (pitch, 257, 1)
        and replay.stride(0) >= heads * pitch
        and get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_ASCENDC)
    )


def supports_packed_verify(window: int, rows: int, state: torch.Tensor, replay: torch.Tensor) -> bool:
    """Decide before splitting QKV whether Verify can consume the packed rows."""
    return (
        rows > 0
        and _supports_cache(state, replay, window)
        and rows * state.size(1) <= _MAX_INT - _MAX_VERIFY_BLOCKS
        and hasattr(torch.ops._C_ascend, "gdn_recoverssm_verify")
    )


def _valid_view(x: torch.Tensor, tokens: int, heads: int) -> bool:
    return (
        x.shape == (1, tokens, heads, 128)
        and x.dtype == torch.bfloat16
        and x.stride()[2:] == (128, 1)
        and heads * 128 <= x.stride(1) <= _MAX_ROW_STRIDE
        and x.stride(1) % 16 == 0
    )


def try_verify(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    *,
    checkpoint_state,
    replay_cache,
    query_start_loc,
    state_indices,
    spec_query_len,
    scale,
    softplus_beta,
    softplus_threshold,
    use_qk_l2norm_in_kernel,
    out,
) -> torch.Tensor | None:
    """Return None before writing anything if the native Verify contract is not met."""
    rows = state_indices.numel()
    if not supports_packed_verify(spec_query_len, rows, checkpoint_state, replay_cache):
        return None
    if q.ndim != 4:
        return None
    tokens, hk, hv = q.size(1), q.size(2), checkpoint_state.size(1)
    if not (
        0 < tokens <= min(rows * spec_query_len, _MAX_INT // _MAX_ROW_STRIDE)
        and hk > 0
        and hv % hk == 0
        and _valid_view(q, tokens, hk)
        and _valid_view(k, tokens, hk)
        and _valid_view(v, tokens, hv)
        and q.stride(1) == k.stride(1)
        and use_qk_l2norm_in_kernel
        and softplus_beta == 1.0
        and softplus_threshold == 20.0
        and (scale is None or scale == 128**-0.5)
        and query_start_loc.dtype == state_indices.dtype == torch.int32
        and query_start_loc.shape == (rows + 1,)
        and query_start_loc.is_contiguous()
        and state_indices.ndim == 1
        and state_indices.stride(0) <= _MAX_INT // rows
        and all(
            x.shape == (hv,) and x.is_contiguous() and x.dtype in (torch.float32, torch.bfloat16)
            for x in (A_log, dt_bias)
        )
        and all(
            x.dtype == torch.bfloat16
            and x.shape in ((tokens, hv), (1, tokens, hv))
            and x.stride(-1) == 1
            and hv <= x.stride(-2) <= _MAX_ROW_STRIDE
            for x in (a, b)
        )
    ):
        return None
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    elif not _valid_view(out, tokens, hv):
        return None
    blocks = _verify_blocks(checkpoint_state.device)
    torch.ops._C_ascend.gdn_recoverssm_verify(
        q,
        k,
        v,
        a.view(tokens, hv),
        b.view(tokens, hv),
        A_log,
        dt_bias,
        checkpoint_state,
        state_indices,
        query_start_loc,
        out,
        replay_cache,
        blocks,
        _workspace(checkpoint_state, blocks),
    )
    return out


def try_commit(state, replay, table, state_indices, plan, window) -> bool:
    """Apply the adapter's plan, independently of the Verify backend."""
    batch = state_indices.numel()
    fields = (plan.commit_lens, plan.final_state_indices, plan.boundary_state_indices, plan.boundary_recovery_lens)
    if not (
        batch > 0
        and _supports_cache(state, replay, window)
        and table.dtype == torch.int64
        and table.ndim == 3
        and table.shape[:2] == (2, 2)
        and 0 < table.size(2) <= 1024
        and table.is_contiguous()
        and batch * table.size(2) * state.size(1) * 2 <= _MAX_INT - 40
        and state_indices.ndim == 1
        and state_indices.dtype == torch.int32
        and state_indices.stride(0) <= _MAX_INT // batch
        and all(t.ndim == 1 and t.numel() >= batch and t.dtype == torch.int32 and t.is_contiguous() for t in fields)
        and hasattr(torch.ops._C_ascend, "gdn_recoverssm_commit")
    ):
        return False
    torch.ops._C_ascend.gdn_recoverssm_commit(state, replay, table, state_indices, *fields)
    return True
