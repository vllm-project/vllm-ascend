# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch interface for A5 RecoverSSM Verify. Offsets and page IDs are device-side."""

import math
from functools import lru_cache

import torch

from .constraints import validate_geometry

SIMT_VALUE_TILE = 8
A5_VECTOR_CORE_LIMIT = 64


@lru_cache(maxsize=512)
def _layout_from_metadata(shape, strides, dtype):
    if any(s < 0 for s in strides):
        raise ValueError("negative strides are unsupported")
    span = 0 if 0 in shape else 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    return span, strides, str(dtype).removeprefix("torch.")


def layout(t):
    # Cache immutable metadata only. Base address and storage offset remain per-call.
    return _layout_from_metadata(t.shape, t.stride(), t.dtype)


def prepare(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    checkpoint_state,
    replay_cache,
    query_start_loc,
    state_indices,
    spec_query_len,
    scale=None,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    use_qk_l2norm_in_kernel=True,
    out=None,
    shaped_qk=False,
):
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128 or k.shape != q.shape:
        raise ValueError("Q/K must have shape [1,T,HK,128]")
    if v.ndim != 4 or v.shape[:2] != q.shape[:2] or v.shape[-1] != 128:
        raise ValueError("V must have shape [1,T,HV,128]")
    _, tokens, hk, _ = q.shape
    hv = v.shape[2]
    pages = checkpoint_state.shape[0]
    validate_geometry(
        "a5", hk, hv, q.shape[-1], v.shape[-1], spec_query_len, str(checkpoint_state.dtype).removeprefix("torch.")
    )
    if checkpoint_state.shape != (pages, hv, 128, 128) or replay_cache.shape != (
        pages,
        hv,
        spec_query_len,
        257,
    ):
        raise ValueError("invalid checkpoint or replay shape")
    if query_start_loc.shape != (state_indices.numel() + 1,) or state_indices.ndim != 1:
        raise ValueError("expected one page ID per request and B+1 offsets")
    if tokens > state_indices.numel() * spec_query_len:
        raise ValueError("invalid window capacity")
    if a.shape not in ((tokens, hv), (1, tokens, hv)) or b.shape not in ((tokens, hv), (1, tokens, hv)):
        raise ValueError("invalid gate shape")
    if A_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError("invalid gate parameter shape")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, a, b)):
        raise TypeError("BF16 Q/K/V and gate activations required")
    if (
        checkpoint_state.dtype not in (torch.bfloat16, torch.float32)
        or replay_cache.dtype != torch.float32
        or any(t.dtype not in (torch.bfloat16, torch.float32) for t in (A_log, dt_bias))
    ):
        raise TypeError("invalid checkpoint, replay or gate parameter dtype")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (query_start_loc, state_indices)):
        raise TypeError("metadata must use INT32 or INT64")
    scale = 128**-0.5 if scale is None else float(scale)
    if softplus_beta <= 0 or not all(map(math.isfinite, (softplus_beta, softplus_threshold, scale))):
        raise ValueError("invalid softplus or scale")
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    if out.shape != v.shape or out.dtype != v.dtype:
        raise ValueError("invalid output buffer")
    args = (
        A_log,
        a.view(tokens, hv),
        b.view(tokens, hv),
        dt_bias,
        q[0],
        k[0],
        v[0],
        checkpoint_state,
        replay_cache,
        query_start_loc,
        state_indices,
        out[0],
    )
    if any(t.device != q.device for t in args):
        raise ValueError("all inputs must share a device")
    desc = tuple(layout(t) for t in args)
    config = (
        desc,
        state_indices.numel(),
        hk,
        hv,
        pages,
        spec_query_len,
        SIMT_VALUE_TILE,
        A5_VECTOR_CORE_LIMIT,
        bool(use_qk_l2norm_in_kernel),
        scale,
        float(softplus_beta),
        float(softplus_threshold),
    )
    flat = tuple(
        t if ((shaped_qk and i in (4, 5)) or (t.ndim == 1 and s[1] == (1,))) else t.as_strided((s[0],), (1,))
        for i, (t, s) in enumerate(zip(args, desc))
    )
    return out, config, flat


def _use_mixed_verify(q, k, checkpoint, spec_query_len):
    """The Cube projection keeps BF16 inputs; FP32 checkpoints stay on SIMT."""
    return (
        spec_query_len == 4
        and checkpoint.dtype == torch.bfloat16
        and checkpoint.shape[1] // q.shape[2] <= 4
        and checkpoint.stride()[-2:] == (128, 1)
        and checkpoint.stride(0) % 128 == 0
        and checkpoint.stride(1) == 16384
        and checkpoint.storage_offset() % 16 == 0
        and all(
            t.stride(-1) == 1 and t.storage_offset() % 16 == 0 and t.stride(1) % 16 == 0 and t.stride(2) % 16 == 0
            for t in (q, k)
        )
    )


def gdn_recoverssm_verify(A_log, a, b, dt_bias, q, k, v, **kwargs):
    # Validate before dispatch; both kernels use the same prepared views.
    out, config, inputs = prepare(A_log, a, b, dt_bias, q, k, v, shaped_qk=True, **kwargs)
    if out.device.type != "npu":
        raise ValueError("TileLang Verify requires Ascend NPU tensors")
    if not out.numel():
        return out
    if _use_mixed_verify(q, k, kwargs["checkpoint_state"], kwargs["spec_query_len"]):
        from .verify_bf16 import compile_fused

        tasks = kwargs["state_indices"].numel() * q.shape[2]
        blocks = next(b for b in range(min(32, tasks), 0, -1) if tasks % b == 0)
        compile_fused(config, q.shape[1], blocks)(
            *inputs[:4],
            inputs[4],
            inputs[5],
            inputs[6],
            inputs[7].view(-1, 128),
            inputs[8],
            inputs[9],
            inputs[10],
            inputs[11],
        )
    else:
        from .verify_simt import compiled

        flat = (
            *inputs[:4],
            inputs[4].as_strided((config[0][4][0],), (1,)),
            inputs[5].as_strided((config[0][5][0],), (1,)),
            *inputs[6:],
        )
        compiled(*config)(*flat)
    return out
