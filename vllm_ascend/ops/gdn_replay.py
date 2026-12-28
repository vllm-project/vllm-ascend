# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.ops.triton.gdn.replay import prepare_replay


def ascendc_decode(q, k, v, state, *, g, beta, ssm_state_indices, history, reset_indices=None, **kwargs):
    """Apply one normalized GDN step per live page and update the paged replay buffer in place."""
    fused = (
        kwargs.get("use_gate_in_kernel", False)
        and v.shape[1] == 8
        and q.dtype == k.dtype == g.dtype == beta.dtype == torch.bfloat16
        and g.ndim == beta.ndim == 2
        and g.stride(1) == beta.stride(1) == 1
        and kwargs["A_log"].dtype == kwargs["dt_bias"].dtype == torch.float32
        and kwargs["A_log"].is_contiguous()
        and kwargs["dt_bias"].is_contiguous()
    )
    if not fused:
        q, k, g, beta = prepare_replay(q, k, g, beta, kwargs)
    return torch.ops._C_ascend.gdn_replay(
        q if q.stride()[1:] == (128, 1) else q.contiguous(),
        k if k.stride()[1:] == (128, 1) else k.contiguous(),
        v if v.stride()[1:] == (128, 1) else v.contiguous(),
        g if fused else g.contiguous(),
        beta if fused else beta.float().contiguous(),
        ssm_state_indices.to(torch.int32).contiguous(),
        state,
        history,
        kwargs["A_log"] if fused else None,
        kwargs["dt_bias"] if fused else None,
        reset_indices.to(torch.int32).contiguous() if reset_indices is not None else None,
    )
