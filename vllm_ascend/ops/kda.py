# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fla_npu KDA execution; callers own projections and cache updates."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING

import torch
import torch_npu

# KDA operators from the flashserve/flash-linear-attention-npu ecosystem repository.
# https://github.com/flashserve/flash-linear-attention-npu
from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda
from vllm.utils.torch_utils import async_tensor_h2d

if TYPE_CHECKING:
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata

    from vllm_ascend.attention.gdn_attn_builder import GDNChunkedPrefillMetadata

KDA_CHUNK_SIZE = 64
KDA_FUSED_CHUNK_SIZE = 32
KDA_CHECKPOINT_ALIGNMENT = 32
FLASH_KDA_MAX_TOKENS = 131072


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
    chunk_indices: Sequence[int] | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: float | None,
    use_qk_l2norm_in_kernel: bool = False,
    chunk_size: int = KDA_CHUNK_SIZE,
    beta_is_preprocessed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return chunk prefill output plus the final VK state."""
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
        chunk_size,
        layout="BSND",
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        safe_gate=lower_bound is not None,
        lower_bound=lower_bound if lower_bound is not None else -5.0,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=not beta_is_preprocessed,
        allow_neg_eigval=False,
        use_exp2=True,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.contiguous(),
        disable_recompute=False,
        return_intermediate_states=False,
        state_v_first=True,
    )
    return output, final_state


def can_use_flash_kda(local_heads: int, num_tokens: int) -> bool:
    return local_heads in (4, 8) and 1 <= num_tokens <= FLASH_KDA_MAX_TOKENS and load_flashinfer_kda() is not None


@dataclass(frozen=True)
class FlashKDAPrefillPlan:
    cu_seqlens: torch.Tensor
    keep_meta: torch.Tensor | None  # Indices of nonempty prefill rows.
    checkpoint: "MambaPrefillCheckpointMetadata | None" = None


def build_flash_kda_prefill_plan(
    local_heads: int,
    chunk: "GDNChunkedPrefillMetadata",
    starts: torch.Tensor,
    checkpoint: "MambaPrefillCheckpointMetadata | None" = None,
    num_decodes: int = 0,
) -> FlashKDAPrefillPlan | None:
    """Select FlashInfer by actual prefill tokens, independently of checkpoint eligibility."""
    cu = chunk.cu_seqlens_host
    if not can_use_flash_kda(local_heads, cu[-1]):
        return None

    # FlashInfer requires strictly increasing INT64 boundaries.
    rows = None
    if chunk.keep_meta is not None:
        live = [i for i, (start, end) in enumerate(zip(cu, cu[1:])) if end > start]
        boundaries = async_tensor_h2d(live + [len(cu) - 1], dtype=torch.int64, device=starts.device)
        rows = boundaries[:-1]
        starts = starts.index_select(0, boundaries)
    if checkpoint is not None:
        # The exporter and FlashInfer must use the same compact prefill rows.
        slots = checkpoint.state_indices[num_decodes:]
        offsets = checkpoint.checkpoint_offsets[num_decodes:]
        if rows is not None:
            slots = slots.index_select(0, rows)
            offsets = offsets.index_select(0, rows)
        offsets = offsets.masked_fill(slots <= 0, 0).long()
        checkpoint = replace(checkpoint, checkpoint_offsets=offsets, state_indices=slots, offsets=None, query_lens=None)
    return FlashKDAPrefillPlan(starts.long() if starts.numel() > 2 else starts, rows, checkpoint)


@cache
def load_flashinfer_kda():
    """Return flash_kda if the installed kernel supports this device."""
    try:
        import flashinfer
    except ModuleNotFoundError as exc:
        if exc.name != "flashinfer":
            raise
        return None

    op = getattr(getattr(flashinfer, "glm", None), "flash_kda", None)
    if not callable(op):
        return None
    hardware = flashinfer.current_hardware()
    if not hardware.is_npu_available:
        return None
    for kernel in flashinfer.get_global_registry().descriptors("glm.flash_kda"):
        supported = kernel.capability.soc_models
        if supported and hardware.soc_model not in supported:
            continue
        if not kernel.unsupported_target_reasons(hardware.soc_model):
            return op
    return None


def _as_nd(tensor: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(tensor.contiguous(), 2)


def run_flash_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    initial_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    plan: FlashKDAPrefillPlan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run FlashInfer prefill, optionally exporting selected prefix states."""
    flash_kda = load_flashinfer_kda()
    assert flash_kda is not None
    initial = _as_nd(initial_state.float())
    checkpoint_output = _as_nd(torch.empty_like(initial)) if plan.checkpoint is not None else None
    # FlashInfer fuses Q/K normalization, beta sigmoid and safe-gate activation.
    output, final_state = flash_kda(
        _as_nd(q),
        _as_nd(k),
        _as_nd(v),
        _as_nd(raw_gate.float()),
        _as_nd(raw_beta.float()),
        _as_nd(a_log.reshape(-1).float()),
        _as_nd(dt_bias.reshape(-1).float()),
        initial_state=initial,
        cu_seqlens=plan.cu_seqlens if plan.cu_seqlens.numel() > 2 else None,
        state_v_first=True,
        output_final_state=True,
        lower_bound=lower_bound,
        checkpoint_offsets=plan.checkpoint.checkpoint_offsets if plan.checkpoint is not None else None,
        checkpoint_output=checkpoint_output,
    )
    return output, final_state, checkpoint_output
