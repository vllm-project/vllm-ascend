# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor-only A3 recovery chain, retaining the measured Triton plan kernel."""

from functools import partial

import torch


def commit(
    accepted,
    indices,
    offsets,
    *,
    conv,
    checkpoint,
    replay,
    plan_rows,
    conv_table,
    state_table,
    spec_query_len,
    history_len,
    conv_dim_stride,
    mapping=None,
    table=None,
    computed=None,
    block_size=None,
    commit_conv=True,
):
    from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan

    from .backend import commit as commit_state
    from .backend import compact

    if not indices.numel():
        return
    lengths, _, _, final, boundary, recovery = plan_rows
    align = table is not None
    prepare_commit_plan(
        accepted,
        indices,
        offsets,
        *plan_rows,
        spec_query_len=spec_query_len,
        null_block_id=0,
        request_indices=mapping,
        block_table=table,
        num_computed_tokens=computed,
        mamba_block_size=block_size,
    )
    if commit_conv:
        compact(
            conv,
            *conv_table,
            indices,
            lengths,
            final,
            boundary,
            recovery,
            conv_history_len=history_len,
            align_mode=align,
            dim_stride=conv_dim_stride,
            null_block_id=0,
        )
    commit_state(
        checkpoint,
        replay,
        state_table,
        indices,
        lengths,
        final,
        boundary,
        recovery,
        spec_query_len=spec_query_len,
        align_mode=align,
    )


def bind_commit(*, plan, state_table, conv_table, checkpoint, replay, conv, window, history):
    """Same binding contract as A5; preserve pooled page pitches and FP32 state."""
    if checkpoint.dtype != torch.float32 or replay.dtype != torch.float32 or window != 4:
        raise ValueError("A3 recovery requires FP32 state/replay and window=4")
    if conv.dtype != torch.bfloat16 or conv.stride(1) != 1:
        raise ValueError("A3 recovery requires BF16 channel-contiguous convolution")
    if checkpoint.stride()[1:] != (16384, 128, 1) or replay.stride()[1:] != (1028, 257, 1):
        raise ValueError("A3 recovery requires dense checkpoint/replay page contents")
    return partial(
        commit,
        conv=conv,
        checkpoint=checkpoint,
        replay=replay,
        plan_rows=tuple(plan.unbind(0)),
        conv_table=tuple(conv_table.unbind(0)),
        state_table=state_table,
        spec_query_len=window,
        history_len=history,
        conv_dim_stride=conv.stride(1),
    )
