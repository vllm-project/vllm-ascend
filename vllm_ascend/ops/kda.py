# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared dense and paged KDA execution on Ascend."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch

# KDA operators from the flashserve/flash-linear-attention-npu ecosystem repository.
# https://github.com/flashserve/flash-linear-attention-npu
from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda
from vllm.logger import logger

from vllm_ascend.ops.kda_state import gather_initial_states, scatter_states
from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.kda.prefill_policy import KdaPrefillOffsets, has_kda_prefill_state_layout

if TYPE_CHECKING:
    from vllm_ascend.attention.kda_prefill import KdaPrefillMetadata

KDA_CHUNK_SIZE = 64
_MAX_QUEUED_CHUNKS = 64
_MAX_QUEUED_HEAD_CHUNKS = 1024


class KdaPrefillKernels(NamedTuple):
    """Optional prefill stages for one bound cache. Neither retains cache tensors."""

    conv: Callable | None = None
    recurrence: Callable | None = None

    @classmethod
    def bind(
        cls,
        conv_state: torch.Tensor | None,
        state: torch.Tensor | None,
        *,
        heads: int,
        head_dim: int,
        kernel_size: int,
        dtype: torch.dtype,
    ) -> "KdaPrefillKernels":
        if dtype != torch.bfloat16 or not is_ascend_tilelang_available():
            return cls()

        conv = recurrence = None
        if conv_state is not None and conv_state.dtype == dtype:
            try:
                from vllm_ascend.ops.tilelang.kda.causal_conv1d import register_kda_conv_warmup

                conv = register_kda_conv_warmup(conv_state.device, heads * head_dim, kernel_size)
            except (ImportError, OSError) as exc:
                logger.warning_once("Using CANN for KDA convolution because TileLang could not load (%s).", str(exc))

        if state is not None and has_kda_prefill_state_layout(state, heads, head_dim):
            try:
                from vllm_ascend.ops.tilelang.kda.prefill import register_kda_prefill_warmup

                recurrence = register_kda_prefill_warmup(
                    state.device, heads, head_dim, state.stride(0), dtype, state.dtype
                )
            except (ImportError, OSError) as exc:
                logger.warning_once(
                    "Using CANN for KDA recurrence because Prepare or TileLang could not load (%s).", str(exc)
                )
        return cls(conv, recurrence)

    def for_batch(self, offsets: KdaPrefillOffsets | None, tokens: int) -> "KdaPrefillKernels":
        return self if offsets is not None and offsets.starts[-1] == tokens else KdaPrefillKernels()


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
    use_beta_sigmoid_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use preprocessed beta unless CANN applies sigmoid to the raw projection."""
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
        **({"use_beta_sigmoid_in_kernel": True} if use_beta_sigmoid_in_kernel else {}),
    )
    return output, final_state


def _prefer_queued_kda_prefill(q, k, v, raw_gate, raw_beta, lower_bound, chunk_indices) -> bool:
    # A direct TileLang launch drains the CANN queue. Keep small batches on that queue.
    chunks = len(chunk_indices) // 2
    return (
        0 < chunks <= _MAX_QUEUED_CHUNKS
        and chunks * q.shape[2] <= _MAX_QUEUED_HEAD_CHUNKS
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and raw_beta.is_contiguous()
        and lower_bound is not None
        and raw_beta.dtype == raw_gate.dtype == q.dtype == torch.bfloat16
        and not torch.npu.is_current_stream_capturing()
    )


def paged_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    state: torch.Tensor,
    metadata: "KdaPrefillMetadata",
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    *,
    tilelang_prefill: Callable | None = None,
    output_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply raw beta and in-kernel Q/K normalization, updating selected VK pages exactly once."""
    state_indices = metadata.state_indices
    has_initial_state = metadata.has_initial_state
    chunk_indices_host = metadata.chunk.chunk_indices_chunk64_host
    cu_seqlens_host = metadata.cu_seqlens_host
    cu_tokens = metadata.query_start_loc
    use_queued = tilelang_prefill is not None and _prefer_queued_kda_prefill(
        q, k, v, raw_gate, raw_beta, lower_bound, chunk_indices_host
    )
    if tilelang_prefill is not None and not use_queued:
        output = tilelang_prefill(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            state,
            state_indices,
            has_initial_state,
            a_log,
            dt_bias,
            lower_bound,
            output_buffer,
            cu_seqlens_host=metadata.offsets or cu_seqlens_host,
            chunk_indices_host=chunk_indices_host,
            cu_tokens=cu_tokens,
        )
        if output is not None:
            return output

    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    output, final_state = run_chunk_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta if use_queued else raw_beta.float().sigmoid(),
        initial_state,
        cu_seqlens_host,
        chunk_indices_host,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=use_queued,
    )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
