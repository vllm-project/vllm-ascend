# SPDX-License-Identifier: Apache-2.0
"""Batched Householder updates for Mistral 5 Nano verification on A2."""

import torch
import torch.nn.functional as F

from .fused_recurrent_kda import fused_recurrent_gated_delta_rule_fwd_kernel


def gdp_window_states(
    keys: torch.Tensor,
    values: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Return one FP32 snapshot per token, leaving the initial state untouched.

    Each request owns a window of width tokens, padded by the caller for
    ragged batches. Each token contains three Householder updates. Keys are
    normalized in FP32 before the call. Only the first update has decay.
    """
    n, heads, steps, key_dim = keys.shape
    batch = initial_state.size(0)
    value_dim = values.size(-1)
    if n != batch * width or (steps, key_dim, value_dim) != (3, 128, 64):
        raise ValueError("Invalid Nano GDP window geometry")
    keys = keys.transpose(1, 2).contiguous()
    values = values.transpose(1, 2).contiguous()
    beta = beta.transpose(1, 2).contiguous()
    decay = F.pad(log_decay.unsqueeze(1), (0, 0, 0, steps - 1))

    # A zero slot suppresses writeback. Slot [steps - 1] is both the
    # initial state and the first complete token snapshot in each row.
    ids = torch.arange(1, n + 1, device=keys.device, dtype=torch.int32).view(batch, width, 1)
    slots = F.pad(ids, (steps - 1, 0)).view(batch, width * steps)
    first = torch.full((batch,), steps, device=keys.device, dtype=torch.int32)
    snapshots = initial_state.new_empty((n + 1, heads, value_dim, key_dim))
    snapshots[1::width].copy_(initial_state)
    # The kernel also computes a query readout. Reuse keys as dummy
    # queries and discard that output. Nano scales after the reduction.
    # Packed offsets keep the constexpr batch dimension fixed across the
    # different numbers of verifiers in mixed prefill and decode batches.
    offsets = torch.arange(batch + 1, device=keys.device, dtype=torch.int32) * (width * steps)
    scratch = torch.empty_like(values)
    tile = 16
    fused_recurrent_gated_delta_rule_fwd_kernel[(1, value_dim // tile, batch * heads)](
        q=keys,
        k=keys,
        v=values,
        g=decay,
        beta=beta,
        o=scratch,
        h0=snapshots,
        ht=snapshots,
        cu_seqlens=offsets,
        ssm_state_indices=slots,
        num_accepted_tokens=first,
        scale=key_dim**-0.5,
        N=batch,
        T=n * steps,
        B=1,
        H=heads,
        HV=heads,
        K=key_dim,
        V=value_dim,
        BK=key_dim,
        BV=tile,
        stride_init_state_token=snapshots.stride(0),
        stride_final_state_token=snapshots.stride(0),
        stride_indices_seq=slots.stride(0),
        stride_indices_tok=1,
        IS_BETA_HEADWISE=False,
        USE_QK_L2NORM_IN_KERNEL=False,
        INPLACE_FINAL_STATE=True,
        IS_KDA=False,
        num_warps=1,
        num_stages=1,
    )
    return snapshots[1:]
