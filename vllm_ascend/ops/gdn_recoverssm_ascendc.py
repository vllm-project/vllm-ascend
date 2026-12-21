# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eligibility and launches for A3 six-position RecoverSSM."""

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

WINDOW = 6
PACKED_STRIDE = (2 * 8 + 32) * 128
_MAX_INDEX_STRIDE = (2**31 - 1) // 64


def _supports_cache(state: torch.Tensor, replay: torch.Tensor) -> bool:
    """The A3 kernels index dense heads within a possibly padded page."""
    return (
        get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_ASCENDC)
        and state.dtype == replay.dtype == torch.float32
        and 0 < state.size(0) < 2**31
        and state.shape[1:] == (32, 128, 128)
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= 32 * 16384
        and replay.shape == (state.size(0), 32, WINDOW, 257)
        and replay.stride()[1:] == (1542, 257, 1)
        and replay.stride(0) >= 32 * 1542
    )


def supports_packed_verify(window: int, rows: int, state: torch.Tensor, replay: torch.Tensor) -> bool:
    """Decide before splitting QKV whether Verify can consume the packed rows."""
    return (
        window == WINDOW
        and 4 <= rows <= 64
        and _supports_cache(state, replay)
        and hasattr(torch.ops._C_ascend, "gdn_recoverssm_verify6")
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
    tokens = q.size(1)
    if not (
        0 < tokens <= rows * WINDOW
        and q.shape == k.shape == (1, tokens, 8, 128)
        and v.shape == (1, tokens, 32, 128)
        and use_qk_l2norm_in_kernel
        and softplus_beta == 1.0
        and softplus_threshold == 20.0
        and (scale is None or scale == 128**-0.5)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and all(x.stride()[1:] == (PACKED_STRIDE, 128, 1) for x in (q, k, v))
        and query_start_loc.dtype == state_indices.dtype == torch.int32
        and query_start_loc.shape == (rows + 1,)
        and query_start_loc.is_contiguous()
        and state_indices.ndim == 1
        and state_indices.stride(0) <= _MAX_INDEX_STRIDE
        and all(
            x.shape == (32,) and x.is_contiguous() and x.dtype in (torch.float32, torch.bfloat16)
            for x in (A_log, dt_bias)
        )
        and all(
            x.dtype == torch.bfloat16
            and x.shape in ((tokens, 32), (1, tokens, 32))
            and x.stride(-1) == 1
            and 32 <= x.stride(-2) <= 65536
            and x.stride(-2) % 16 == 0
            for x in (a, b)
        )
    ):
        return None
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    elif not (
        out.shape == v.shape
        and out.dtype == v.dtype
        and out.stride()[2:] == (128, 1)
        and 4096 <= out.stride(1) <= 65536
        and out.stride(1) % 16 == 0
    ):
        return None
    torch.ops._C_ascend.gdn_recoverssm_verify6(
        q,
        k,
        v,
        a.view(tokens, 32),
        b.view(tokens, 32),
        A_log,
        dt_bias,
        checkpoint_state,
        state_indices,
        query_start_loc,
        out,
        replay_cache,
    )
    return out


def try_commit(state, replay, table, state_indices, plan) -> bool:
    """Apply the adapter's aligned plan, independently of the Verify backend."""
    batch = state_indices.numel()
    fields = (plan.commit_lens, plan.final_state_indices, plan.boundary_state_indices, plan.boundary_recovery_lens)
    if not (
        2 <= batch <= 64
        and _supports_cache(state, replay)
        and table.dtype == torch.int64
        and table.ndim == 3
        and table.shape[:2] == (2, 2)
        and 0 < table.size(2) <= 1024
        and table.is_contiguous()
        and state_indices.ndim == 1
        and state_indices.dtype == torch.int32
        and state_indices.stride(0) <= _MAX_INDEX_STRIDE
        and all(t.ndim == 1 and t.numel() >= batch and t.dtype == torch.int32 and t.is_contiguous() for t in fields)
        and hasattr(torch.ops._C_ascend, "gdn_recoverssm_commit6")
    ):
        return False
    torch.ops._C_ascend.gdn_recoverssm_commit6(state, replay, table, state_indices, *fields)
    return True
