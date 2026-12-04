# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend A3 FP32 Vector Verify dispatch."""

import logging
from functools import lru_cache

import torch

from .. import validate_geometry
from . import launch_a3

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=256)
def _fp32_verify_kernel(*signature):
    from ._verify_fp32_vec import build_window

    LOG.warning("A3_TILELANG_FP32_VERIFY signature=%s", signature)
    return build_window(*signature)


def verify_fp32(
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
    """Strict A3 FP32 checkpoint Verify entry (preserving BF16 Q/K L2Norm boundary)."""
    h, replay = checkpoint_state, replay_cache
    if q.ndim != 4 or q.shape[0] != 1 or k.shape != q.shape or v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError("A3 Verify expects flattened [1, tokens, heads, dim] Q/K/V")
    rows, tokens, hk, dim = state_indices.numel(), q.shape[1], q.shape[2], q.shape[3]
    hv = v.shape[2]
    validate_geometry("a3", hk, hv, dim, v.shape[-1], spec_query_len, str(h.dtype).removeprefix("torch."))
    if scale not in (None, 128**-0.5) or softplus_beta != 1.0 or softplus_threshold != 20.0:
        raise ValueError("A3 FP32 Verify requires default scale and softplus parameters")
    if h.dtype != torch.float32 or replay.dtype != torch.float32:
        raise ValueError("A3 FP32 checkpoint and replay must stay FP32")
    if any(t.dtype != torch.bfloat16 for t in (a, b, dt_bias, q, k, v)) or A_log.dtype != torch.float32:
        raise ValueError("Unexpected gate/activation dtype")
    if h.shape[1:] != (hv, 128, 128) or h.stride()[1:] != (16384, 128, 1):
        raise ValueError("Checkpoint inner layout mismatch")
    if replay.shape != (h.shape[0], hv, 4, 257) or replay.stride()[1:] != (1028, 257, 1):
        raise ValueError("Replay ABI mismatch")
    if (
        query_start_loc.dtype != torch.int32
        or state_indices.dtype != torch.int32
        or query_start_loc.shape != (rows + 1,)
    ):
        raise ValueError("Request metadata ABI mismatch")
    if use_qk_l2norm_in_kernel:
        # Match Off's BF16 normalization boundary; do not retain higher precision only on On.
        from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

        q, k = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous())
    if not q.is_contiguous() or not k.is_contiguous() or v.stride()[2:] != (128, 1):
        raise ValueError("Q/K/V inner stride mismatch")
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if out.shape != v.shape or not out.is_contiguous():
        raise ValueError("Output must be contiguous")
    a, b = a.view(tokens, hv), b.view(tokens, hv)
    kernel = _fp32_verify_kernel(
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
    launch_a3(kernel, A_log, a, b, dt_bias, q, k, v, h, replay, query_start_loc, state_indices, out)
    return out


__all__ = ["verify_fp32"]
