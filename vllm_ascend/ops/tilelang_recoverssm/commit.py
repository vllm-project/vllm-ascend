# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor-only Plan, Compact and Commit dispatch on the caller's stream."""

from .verify import layout


def commit(
    accepted,
    indices,
    offsets,
    *,
    plan,
    state_table,
    conv_table,
    capacity,
    pages,
    hv,
    num_layers,
    spec_query_len,
    channels,
    history_len,
    state_layout,
    conv_dim_stride,
    mapping=None,
    table=None,
    computed=None,
    block_size=None,
    commit_conv=True,
):
    batch = indices.numel()
    if not batch:
        return
    from .commit_kernel import compiled_commit, compiled_plan

    align = table is not None
    # Placeholder inputs are never read when their specialization is off.
    args = (
        accepted,
        indices,
        offsets,
        mapping if mapping is not None else indices,
        table if align else indices,
        computed if align else indices,
    )
    desc = tuple(layout(t) for t in args)
    plan_cfg = (
        desc,
        batch,
        capacity,
        table.shape[1] if align else 1,
        spec_query_len,
        block_size if align else 1,
        mapping is not None,
        align,
    )
    plan_args = tuple(t.as_strided((d[0],), (1,)) for t, d in zip(args, desc)) + (plan,)
    commit_cfg = (
        batch,
        num_layers,
        pages,
        hv,
        spec_query_len,
        channels,
        history_len,
        capacity,
        layout(indices),
        *state_layout,
        align,
        commit_conv,
    )
    compiled_plan(*plan_cfg)(*plan_args)
    compiled_commit(*commit_cfg, conv_dim_stride=conv_dim_stride)(state_table, conv_table, plan_args[1], plan)
