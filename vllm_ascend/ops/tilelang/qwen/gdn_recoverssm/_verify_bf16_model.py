# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shape-generic BF16 Verify for the four-token Qwen RecoverSSM layout."""

import torch

from ._launch import is_npu_device
from ._verify_bf16_pack import prepare_step_meta, run_model_verify


def supports_model_verify(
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
):
    rows = state_indices.numel()
    if (
        spec_query_len != 4
        or q.ndim != 4
        or not use_qk_l2norm_in_kernel
        or softplus_beta != 1.0
        or softplus_threshold != 20.0
        or scale not in (None, 128**-0.5)
    ):
        return False

    tokens = q.shape[1]
    if not 0 <= tokens <= rows * 4 or state_indices.ndim != 1:
        return False

    if any(
        t.device != q.device
        for t in (k, v, a, b, A_log, dt_bias, checkpoint_state, replay_cache, query_start_loc, state_indices)
    ):
        return False
    if any(
        t.shape != (1, tokens, 8, 128)
        or t.stride()[-2:] != (128, 1)
        or (tokens > 1 and t.stride(1) < 8 * 128)
        or t.dtype != torch.bfloat16
        for t in (q, k)
    ):
        return False
    if (
        v.shape != (1, tokens, 24, 128)
        or v.stride()[-2:] != (128, 1)
        or (tokens > 1 and v.stride(1) < 24 * 128)
        or v.dtype != torch.bfloat16
    ):
        return False
    if any(
        t.shape not in ((tokens, 24), (1, tokens, 24))
        or t.stride(-1) != 1
        or (tokens > 1 and t.stride(-2) < 24)
        or t.dtype != torch.bfloat16
        for t in (a, b)
    ):
        return False
    if any(
        t.shape != (24,) or t.stride(0) != 1 or t.dtype not in (torch.bfloat16, torch.float32) for t in (A_log, dt_bias)
    ):
        return False
    if (
        checkpoint_state.ndim != 4
        or checkpoint_state.shape[1:] != (24, 128, 128)
        or checkpoint_state.stride()[1:] != (16384, 128, 1)
        or checkpoint_state.stride(0) < 24 * 128 * 128
        or checkpoint_state.stride(0) % 128
        or checkpoint_state.dtype != torch.bfloat16
    ):
        return False
    pages = checkpoint_state.shape[0]
    if (
        not pages
        or replay_cache.shape != (pages, 24, 4, 257)
        or replay_cache.stride(0) < 24 * 4 * 257
        or replay_cache.stride()[1:] != (1028, 257, 1)
        or replay_cache.dtype != torch.float32
    ):
        return False
    if (
        query_start_loc.shape != (rows + 1,)
        or query_start_loc.stride(0) != 1
        or query_start_loc.dtype != torch.int32
        or state_indices.dtype != torch.int32
        or state_indices.stride(0) < 1
    ):
        return False
    return out is None or (
        out.shape == v.shape and out.is_contiguous() and out.dtype == v.dtype and out.device == v.device
    )


def _run_model_verify(**kwargs):
    return run_model_verify(**kwargs)


def prepare_verify_exp_a_log(a_log: torch.Tensor) -> torch.Tensor:
    """Prepare the layer-owned exp(A_log) constant on the worker stream."""
    if not is_npu_device(a_log.device) or a_log.shape != (24,) or a_log.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected 24 NPU log decay constants")
    return torch.exp(a_log.detach().float()).contiguous()


def prepare_verify_step_meta(
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    pages: int,
    state_stride: int,
    tokens: int,
    out: torch.Tensor | None = None,
    platform: str = "A3",
) -> torch.Tensor:
    """Build compacted [2 * rows + 1, 4] step metadata shared across all GDN layers."""
    rows = state_indices.numel()
    if (
        not is_npu_device(state_indices.device)
        or state_indices.ndim != 1
        or state_indices.dtype != torch.int32
        or state_indices.stride(0) < 1
        or query_start_loc.device != state_indices.device
        or query_start_loc.shape != (rows + 1,)
        or query_start_loc.stride(0) != 1
        or query_start_loc.dtype != torch.int32
        or pages < 1
        or state_stride < 24 * 128 * 128
        or state_stride % 128
        or pages * (state_stride // 128) >= 2**31
        or not 0 <= tokens <= rows * 4
    ):
        raise ValueError("Inputs do not match BF16 Verify step metadata requirements")
    if out is not None and (
        out.shape != (2 * rows + 1, 4)
        or out.dtype != torch.int32
        or out.device != state_indices.device
        or not out.is_contiguous()
    ):
        raise ValueError("Expected a contiguous int32 [2 * rows + 1, 4] step_meta tensor")
    return prepare_step_meta(
        query_start_loc,
        state_indices,
        pages=pages,
        state_stride=state_stride,
        tokens=tokens,
        out=out,
        platform=platform,
    )


def verify_model(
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
    page_table: torch.Tensor | None = None,
    step_meta: torch.Tensor | None = None,
    platform: str = "A3",
) -> torch.Tensor:
    """Run the BF16 model ABI with 8 Q/K heads, 24 V heads and head size 128.

    Materialize strided normalization gates before handing them to TileLang.
    """
    args = dict(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        checkpoint_state=checkpoint_state,
        replay_cache=replay_cache,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        out=out,
    )
    if not is_npu_device(q.device) or not supports_model_verify(
        **args,
        spec_query_len=spec_query_len,
        scale=scale,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    ):
        raise ValueError("Inputs do not match the BF16 TileLang RecoverSSM Verify layout")

    if any(value is not None for value in (z, norm_weight, norm_eps)) and (
        z is None
        or z.shape != v.shape
        or z.stride()[-2:] != (128, 1)
        or z.dtype != torch.bfloat16
        or z.device != v.device
        or norm_weight is None
        or norm_weight.shape != (128,)
        or not norm_weight.is_contiguous()
        or norm_weight.dtype not in (torch.bfloat16, torch.float32)
        or norm_weight.device != v.device
        or norm_eps is None
        or norm_eps <= 0
        or norm_activation not in ("sigmoid", "silu", "swish")
    ):
        raise ValueError("Fused gated RMSNorm requires BF16 z, BF16/FP32 weight, valid activation and positive epsilon")

    if exp_a_log is not None and (
        exp_a_log.shape != (24,)
        or exp_a_log.dtype != torch.float32
        or exp_a_log.device != q.device
        or not exp_a_log.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 exp(A_log) on the Verify device")
    rows = state_indices.numel()
    if page_table is not None and (
        page_table.shape != (rows, 2)
        or page_table.dtype != torch.int32
        or page_table.device != q.device
        or not page_table.is_contiguous()
    ):
        raise ValueError("Expected a contiguous int32 [rows, 2] page table on the Verify device")
    if step_meta is not None and (
        step_meta.shape != (2 * rows + 1, 4)
        or step_meta.dtype != torch.int32
        or step_meta.device != q.device
        or not step_meta.is_contiguous()
    ):
        raise ValueError("Expected a contiguous int32 [2 * rows + 1, 4] step_meta on the Verify device")

    if q.shape[1] == 0:
        return out if out is not None else torch.empty_like(v, memory_format=torch.contiguous_format)
    if checkpoint_state.shape[0] * (checkpoint_state.stride(0) // 128) >= 2**31:
        raise ValueError("Checkpoint row offsets exceed int32")

    # The fused epilogue can produce incorrect outputs on ACLGraph replay
    # when the gate is a strided view into a packed projection.
    if z is not None:
        z = z.contiguous()

    return _run_model_verify(
        **args,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_activation=norm_activation,
        exp_a_log=exp_a_log,
        page_table=page_table,
        step_meta=step_meta,
        platform=platform,
    )
