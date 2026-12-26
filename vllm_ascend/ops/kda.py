# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fla_npu KDA execution; callers own projections and cache updates."""

from collections.abc import Sequence

import torch

# KDA operators from the flashserve/flash-linear-attention-npu ecosystem repository.
# https://github.com/flashserve/flash-linear-attention-npu
from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda

KDA_CHUNK_SIZE = 64


def run_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None,
    beta_is_preprocessed: bool = True,
    num_accepted_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    # Recurrent KDA consumes independent Q/K/V token/head strides directly.
    output, _ = recurrent_kda(
        q,
        k,
        v,
        raw_gate.contiguous(),
        beta.contiguous(),
        state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.contiguous(),
        num_accepted_tokens=num_accepted_tokens,
        layout="BSND",
        scale=q.shape[-1] ** -0.5,
        output_final_state=False,
        inplace_final_state=True,
        state_v_first=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=not beta_is_preprocessed,
        allow_neg_eigval=False,
        safe_gate=lower_bound is not None,
        lower_bound=lower_bound if lower_bound is not None else -5.0,
    )
    return output


def run_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: Sequence[int],
    chunk_indices: Sequence[int],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume preprocessed beta and return output plus the final VK state."""
    # FLA's import-time capability queries can create an unwanted NPU context
    # during operator discovery, before the worker selects its device.
    # TODO: Restore the top-level import once supported vLLM FLA or Triton
    # Ascend versions make these queries safe before device selection.
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

    if use_qk_l2norm_in_kernel:
        q = q.contiguous()
        k = k.contiguous()
    else:
        q = l2norm_fwd(q.contiguous())
        k = l2norm_fwd(k.contiguous())

    output, final_state, *_ = chunk_kda_fwd(
        q,
        k,
        v.contiguous(),
        raw_gate.contiguous(),
        beta.contiguous(),
        q.shape[-1] ** -0.5,
        KDA_CHUNK_SIZE,
        layout="BSND",
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        safe_gate=lower_bound is not None,
        lower_bound=lower_bound if lower_bound is not None else -5.0,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=True,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.contiguous(),
        disable_recompute=False,
        return_intermediate_states=False,
        state_v_first=True,
    )
    return output, final_state


def run_flashinfer_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the FlashInfer AscendC KDA prefill operator.

    The caller passes raw (un-sigmoided) beta and, when more than one
    sequence is present, a device int64 ``cu_seqlens`` tensor. The operator
    applies the gate, beta sigmoid and Q/K L2 normalization in the kernel.
    """
    from flashinfer.glm import flash_kda

    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128:
        raise ValueError(f"FlashInfer KDA requires q/k/v shaped [1, T, H, 128]; got {tuple(q.shape)}.")
    if q.shape[2] not in (4, 8):
        raise ValueError(f"FlashInfer KDA supports H=4 or H=8; got H={q.shape[2]}.")
    if q.shape[1] > 131072:
        raise ValueError(f"FlashInfer KDA supports at most 131072 tokens; got {q.shape[1]}.")
    if cu_seqlens is not None and (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.dtype != torch.int64
        or cu_seqlens.device != q.device
    ):
        raise TypeError("FlashInfer KDA cu_seqlens must be an int64 tensor on the input device.")

    import torch_npu

    def _as_nd(tensor: torch.Tensor) -> torch.Tensor:
        # FlashInfer requires ACL_FORMAT_ND for every input. Four-dimensional
        # NPU tensors default to NCHW (for example a state gathered from a
        # plain torch buffer), and A_log is a 4-D NCHW parameter whose
        # reshape(-1) view reports NCHW even though it is rank one. Make the
        # format explicit after contiguity for every fixed tensor.
        return torch_npu.npu_format_cast(tensor.contiguous(), 2)

    output, final_state = flash_kda(
        _as_nd(q),
        _as_nd(k),
        _as_nd(v),
        _as_nd(raw_gate.float()),
        _as_nd(raw_beta.float()),
        _as_nd(a_log.reshape(-1)),
        _as_nd(dt_bias),
        initial_state=_as_nd(initial_state),
        cu_seqlens=cu_seqlens,
        scale=q.shape[-1] ** -0.5,
        lower_bound=lower_bound if lower_bound is not None else -5.0,
        epsilon=1e-6,
        state_v_first=True,
        output_final_state=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        safe_gate=lower_bound is not None,
        allow_neg_eigval=False,
    )
    return output, final_state
