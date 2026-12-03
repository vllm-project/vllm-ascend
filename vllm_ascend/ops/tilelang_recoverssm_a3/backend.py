# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 FP32 providers. Unsupported layouts fail, never silently fall back."""

import logging
from functools import lru_cache

import torch

from vllm_ascend.ops.tilelang_recoverssm.constraints import validate_geometry

LOG = logging.getLogger(__name__)


def _launch(kernel, *args):
    kernel(*args, stream=torch.npu.current_stream(args[0].device).npu_stream)


@lru_cache(maxsize=256)
def _verify(*signature):
    from .window_verify import build_window

    LOG.warning("A3_TILELANG_FP32_VERIFY signature=%s", signature)
    return build_window(*signature)


def verify_step(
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
    use_qk_l2norm_in_kernel=True,
    scale=None,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    out=None,
):
    h, replay = checkpoint_state, replay_cache
    if q.ndim != 4 or q.shape[0] != 1 or k.shape != q.shape or v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError("A3 Verify expects flattened [1, tokens, heads, dim] Q/K/V")
    rows, tokens, hk, dim = state_indices.numel(), q.shape[1], q.shape[2], q.shape[3]
    hv = v.shape[2]
    validate_geometry("a3", hk, hv, dim, v.shape[-1], spec_query_len, str(h.dtype).removeprefix("torch."))
    if scale not in (None, 128**-0.5) or softplus_beta != 1.0 or softplus_threshold != 20.0:
        raise ValueError("A3 FP32 Verify requires the default scale and softplus parameters")
    if h.dtype != torch.float32 or replay.dtype != torch.float32:
        raise ValueError("A3 checkpoint and replay must stay FP32")
    if any(t.dtype != torch.bfloat16 for t in (a, b, dt_bias, q, k, v)) or A_log.dtype != torch.float32:
        raise ValueError("Unexpected gate/activation dtype")
    if h.shape[1:] != (hv, 128, 128) or h.stride()[1:] != (16384, 128, 1):
        raise ValueError("Checkpoint inner layout mismatch")
    if replay.shape != (h.shape[0], hv, 4, 257) or replay.stride()[1:] != (1028, 257, 1):
        raise ValueError("Replay ABI mismatch")
    if (
        state_indices.ndim != 1
        or query_start_loc.dtype != torch.int32
        or state_indices.dtype != torch.int32
        or query_start_loc.shape != (rows + 1,)
        or not query_start_loc.is_contiguous()
    ):
        raise ValueError("Request metadata ABI mismatch")
    if any(t.device != q.device for t in (A_log, a, b, dt_bias, k, v, h, replay, query_start_loc, state_indices)):
        raise ValueError("A3 Verify tensors must share one device")
    if A_log.shape != (hv,) or dt_bias.shape != (hv,) or not A_log.is_contiguous() or not dt_bias.is_contiguous():
        raise ValueError("A3 Verify requires contiguous per-head gate parameters")
    a, b = a.view(tokens, hv), b.view(tokens, hv)
    if a.stride(-1) != 1 or b.stride(-1) != 1:
        raise ValueError("A3 Verify gate heads must be contiguous")
    if use_qk_l2norm_in_kernel:
        # Match Off's BF16 normalization boundary; do not retain higher precision only on On.
        from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

        q, k = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous())
    if not q.is_contiguous() or not k.is_contiguous() or v.stride()[2:] != (128, 1):
        raise ValueError("Q/K/V inner stride mismatch")
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if out.shape != v.shape or out.dtype != v.dtype or out.device != v.device or not out.is_contiguous():
        raise ValueError("Output must be contiguous")
    if not rows or not tokens:
        return out
    kernel = _verify(
        rows,
        h.shape[0],
        tokens,
        h.stride(0),
        replay.stride(0),
        state_indices.stride(0),
        a.stride(0),
        b.stride(0),
        v.stride(1),
        hv,
        hk,
    )
    _launch(kernel, A_log, a, b, dt_bias, q, k, v, h, replay, query_start_loc, state_indices, out)
    return out


@lru_cache(maxsize=128)
def _commit(layers, rows, heads, stride, align):
    from .commit import build

    LOG.warning("A3_TILELANG_FP32_COMMIT L=%d B=%d HV=%d align=%s", layers, rows, heads, align)
    return build(layers, rows, heads, 1, tile=128, align=align, index_stride=stride, packed=True, wide=True)


def commit(state, replay, table, indices, lens, final, boundary, recovery, *, spec_query_len, align_mode):
    layers, rows = table.shape[2], indices.numel()
    if state.dtype != torch.float32 or spec_query_len != 4 or not 1 <= state.shape[1] <= 32:
        raise ValueError("Unexpected A3 Commit ABI")
    _launch(
        _commit(layers, rows, state.shape[1], indices.stride(0), align_mode),
        state,
        replay,
        table,
        indices,
        lens,
        final,
        boundary,
        recovery,
    )


@lru_cache(maxsize=128)
def _compact(layers, rows, channels, history, stride, align):
    from .compact import build

    LOG.warning("A3_TILELANG_COMPACT L=%d B=%d C=%d H=%d", layers, rows, channels, history)
    tile = next(width for width in (1024, 512, 256, 128) if channels % width == 0)
    return build(layers, rows, channels, history, stride, align, tile)


def compact(
    conv,
    bases,
    page_strides,
    dim_strides,
    token_strides,
    indices,
    lens,
    final,
    boundary,
    recovery,
    *,
    conv_history_len,
    align_mode,
    dim_stride,
    null_block_id,
):
    if conv.dtype != torch.bfloat16 or dim_stride != 1 or null_block_id != 0:
        raise ValueError("A3 Compact requires BF16 channel-contiguous convolution pages")
    _launch(
        _compact(bases.numel(), indices.numel(), conv.shape[1], conv_history_len, indices.stride(0), align_mode),
        conv,
        bases,
        page_strides,
        token_strides,
        indices,
        lens,
        final,
        boundary,
        recovery,
    )
