# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor-only A3 recovery chain, retaining the measured Triton plan kernel."""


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
