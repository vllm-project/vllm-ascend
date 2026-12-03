# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Resolve the optional TileLang implementation (Ascend A5 / A3) at layer init."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch


@dataclass(frozen=True)
class GDNRecoverSSMOps:
    verify: Callable[..., torch.Tensor]
    bind_commit: Callable[..., Callable[..., None]] | None = None


def _contiguous_plan_slab(commit_plan: Any) -> torch.Tensor:
    """Return the flat 6*capacity plan buffer, validating contiguous layout."""
    capacity = commit_plan.capacity
    rows = (
        commit_plan.commit_lens,
        getattr(commit_plan, "state_commit_lens", None),
        getattr(commit_plan, "boundary_commit_lens", None),
        getattr(commit_plan, "final_state_indices", None),
        getattr(commit_plan, "boundary_state_indices", None),
        getattr(commit_plan, "boundary_recovery_lens", None),
    )
    base = rows[0]
    if base.ndim != 1 or base.stride(0) != 1:
        raise ValueError("TileLang GDN commit plan requires a contiguous 1-D commit_lens buffer")
    row_bytes = capacity * base.element_size()
    for idx, row in enumerate(rows[1:], start=1):
        if row is not None and (
            row.ndim != 1
            or row.stride(0) != 1
            or row.shape[0] != capacity
            or row.data_ptr() != base.data_ptr() + idx * row_bytes
        ):
            raise ValueError("TileLang GDN commit plan requires one contiguous [6, capacity] slab")
    return base.as_strided((6 * capacity,), (1,))


def bind_commit(ctx: Any) -> Callable[..., None]:
    """Bind group-owned cache descriptors to the A5 tensor-only TileLang commit."""
    cache = ctx.layer_caches[0]
    pages, hv, v, k = cache.checkpoint.shape
    if (v, k) != (128, 128):
        raise ValueError("TileLang GDN expects K=V=128")
    plan = _contiguous_plan_slab(ctx.commit_plan)
    from vllm_ascend.ops.tilelang_recoverssm.commit import commit

    state_table = ctx._state_commit_cache_address_stride_table.view(-1)
    conv_table = ctx._conv_cache_address_stride_table.view(-1)
    state_layout = (
        str(cache.checkpoint.dtype).removeprefix("torch."),
        str(cache.conv.dtype).removeprefix("torch."),
        tuple(cache.checkpoint.stride()[1:]),
        tuple(cache.replay.stride()[1:]),
    )
    bound = partial(
        commit,
        plan=plan,
        state_table=state_table,
        conv_table=conv_table,
        capacity=ctx.commit_plan.capacity,
        pages=pages,
        hv=hv,
        num_layers=len(ctx.layer_caches),
        spec_query_len=ctx.spec_query_len,
        channels=cache.conv.shape[1],
        history_len=ctx.conv_history_len,
        state_layout=state_layout,
        conv_dim_stride=ctx.conv_shared_dim_stride,
    )

    def commit_step(
        accepted,
        indices,
        offsets,
        mapping=None,
        table=None,
        computed=None,
        block_size=None,
        commit_conv=True,
    ) -> None:
        bound(
            accepted,
            indices,
            offsets,
            mapping=mapping,
            table=table,
            computed=computed,
            block_size=block_size,
            commit_conv=commit_conv,
        )

    return commit_step


def bind_commit_a3(ctx: Any) -> Callable[..., None]:
    """Bind group-owned cache descriptors to the A3 FP32 TileLang commit."""
    from vllm_ascend.ops.tilelang_recoverssm_a3.backend import commit as a3_commit
    from vllm_ascend.ops.tilelang_recoverssm_a3.backend import compact as a3_compact
    from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan

    reference = ctx.layer_caches[0]
    plan = ctx.commit_plan
    conv_table = ctx._conv_cache_address_stride_table
    state_table = ctx._state_commit_cache_address_stride_table

    def commit_step(
        accepted,
        indices,
        offsets,
        mapping=None,
        table=None,
        computed=None,
        block_size=None,
        commit_conv=True,
    ) -> None:
        align_mode = table is not None
        prepare_commit_plan(
            accepted,
            indices,
            offsets,
            plan.commit_lens,
            plan.state_commit_lens,
            plan.boundary_commit_lens,
            plan.final_state_indices,
            plan.boundary_state_indices,
            plan.boundary_recovery_lens,
            spec_query_len=ctx.spec_query_len,
            null_block_id=0,
            request_indices=mapping,
            block_table=table,
            num_computed_tokens=computed,
            mamba_block_size=block_size,
        )
        if commit_conv:
            a3_compact(
                reference.conv,
                conv_table[0],
                conv_table[1],
                conv_table[2],
                conv_table[3],
                indices,
                plan.commit_lens,
                plan.final_state_indices,
                plan.boundary_state_indices,
                plan.boundary_recovery_lens,
                conv_history_len=ctx.conv_history_len,
                align_mode=align_mode,
                dim_stride=ctx.conv_shared_dim_stride,
                null_block_id=0,
            )
        a3_commit(
            reference.checkpoint,
            reference.replay,
            state_table,
            indices,
            plan.commit_lens,
            plan.final_state_indices,
            plan.boundary_state_indices,
            plan.boundary_recovery_lens,
            spec_query_len=ctx.spec_query_len,
            align_mode=align_mode,
        )

    return commit_step


def load_gdn_recoverssm_backend(name: str) -> GDNRecoverSSMOps:
    if name == "triton":
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

        return GDNRecoverSSMOps(gdn_recoverssm_verify)
    if name != "tilelang":
        raise ValueError(f"Unknown GDN RecoverSSM backend: {name}")
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    device_type = get_ascend_device_type()
    if device_type == AscendDeviceType.A5:
        try:
            import tilelang.ascend.language  # noqa: F401 - validate optional dependency at initialization

            from vllm_ascend.ops.tilelang_recoverssm.verify import gdn_recoverssm_verify
        except ImportError as exc:
            raise ImportError("TileLang GDN RecoverSSM requires TileLang with Ascend support") from exc
        return GDNRecoverSSMOps(gdn_recoverssm_verify, bind_commit)
    if device_type == AscendDeviceType.A3:
        try:
            from vllm_ascend.ops.tilelang_recoverssm_a3.backend import verify_step
        except ImportError as exc:
            raise ImportError("A3 TileLang GDN RecoverSSM requires TileLang with Ascend A3 support") from exc
        return GDNRecoverSSMOps(verify_step, bind_commit_a3)
    raise ValueError("TileLang GDN RecoverSSM requires Ascend A3 or A5")


def initialize_gdn_recoverssm_backend(layer: Any) -> None:
    if not layer.use_gdn_recoverssm:
        return
    from vllm_ascend.ascend_config import get_ascend_config

    name = get_ascend_config().gdn_recoverssm_backend
    if name == "tilelang" and (layer.head_k_dim, layer.head_v_dim) != (128, 128):
        raise ValueError("TileLang GDN RecoverSSM requires K=V=128")
    ops = load_gdn_recoverssm_backend(name)
    layer._gdn_recoverssm_verify = ops.verify
    layer._gdn_recoverssm_bind_commit = ops.bind_commit
