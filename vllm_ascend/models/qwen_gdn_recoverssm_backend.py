# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve optional TileLang RecoverSSM kernels and capability flags at layer init."""

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch


@dataclass(frozen=True)
class GDNRecoverSSMOps:
    verify: Callable[..., torch.Tensor]
    bind_commit: Callable[..., Callable[..., None]] | None = None
    supports_fused_norm: bool = False
    needs_exp_a_log: bool = False
    needs_step_meta: bool = False
    prepare_exp_a_log: Callable[[torch.Tensor], torch.Tensor] | None = None
    prepare_step_meta: Callable[..., Any] | None = None


def bind_commit(ctx: Any, binder: Callable[..., Callable[..., None]]) -> Callable[..., None]:
    """Bind group-owned cache descriptors to a tensor-only TileLang commit chain (A5)."""
    cache = ctx.layer_caches[0]
    return binder(
        plan=ctx.commit_plan.storage,
        state_table=ctx._state_commit_cache_address_stride_table,
        conv_table=ctx._conv_cache_address_stride_table,
        checkpoint=cache.checkpoint,
        replay=cache.replay,
        conv=cache.conv,
        window=ctx.spec_query_len,
        history=ctx.conv_history_len,
    )


def bind_commit_with_plan(
    ctx: Any, *, compact: Callable[..., None], commit: Callable[..., None]
) -> Callable[..., None]:
    """Bind A3 Compact + Commit onto the shared Triton Plan orchestration."""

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
        ctx._commit_with_plan(
            accepted,
            indices,
            offsets,
            mapping,
            table,
            computed,
            block_size,
            commit_conv,
            compact=compact,
            commit=commit,
        )

    return commit_step


def load_gdn_recoverssm_backend(contract: Any, *, fallback_to_triton: bool = False) -> GDNRecoverSSMOps:
    """Resolve Triton or TileLang RecoverSSM ops from a model-agnostic contract."""
    if contract is None or contract == "triton":
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

        return GDNRecoverSSMOps(gdn_recoverssm_verify)

    try:
        from vllm_ascend.ops.tilelang.qwen.gdn_recoverssm import resolve_tilelang_ops

        kernels = resolve_tilelang_ops(contract)
    except ImportError:
        if not fallback_to_triton:
            raise
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

        return GDNRecoverSSMOps(gdn_recoverssm_verify)

    if kernels.bind_commit is not None:
        commit_binder: Callable[..., Callable[..., None]] = partial(bind_commit, binder=kernels.bind_commit)
    elif kernels.wrap_compact is not None and kernels.wrap_commit is not None:
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import gdn_recoverssm_commit
        from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state

        commit_binder = partial(
            bind_commit_with_plan,
            compact=kernels.wrap_compact(compact_conv_state),
            commit=kernels.wrap_commit(gdn_recoverssm_commit, backward=True),
        )
    elif kernels.compact is not None and kernels.commit is not None:
        commit_binder = partial(bind_commit_with_plan, compact=kernels.compact, commit=kernels.commit)
    else:
        raise ValueError(f"TileLang kernel set missing commit binder for {contract}")
    return GDNRecoverSSMOps(
        verify=kernels.verify,
        bind_commit=commit_binder,
        supports_fused_norm=kernels.supports_fused_norm,
        needs_exp_a_log=kernels.needs_exp_a_log,
        needs_step_meta=kernels.needs_step_meta,
        prepare_exp_a_log=kernels.prepare_exp_a_log,
        prepare_step_meta=kernels.prepare_step_meta,
    )


def initialize_gdn_recoverssm_layers(layers: Sequence[Any], vllm_config: Any = None) -> GDNRecoverSSMOps | None:
    """Resolve RecoverSSM ops once and bind them onto all uninitialized GDN layers."""
    pending = [
        layer
        for layer in layers
        if getattr(layer, "use_gdn_recoverssm", False) and getattr(layer, "_gdn_recoverssm_ops", None) is None
    ]
    if not pending:
        return getattr(layers[0], "_gdn_recoverssm_ops", None) if layers else None

    from vllm.logger import logger

    from vllm_ascend.models.qwen_gdn_recoverssm import resolve_recovery_contract

    config = vllm_config if vllm_config is not None else getattr(pending[0], "vllm_config", None)
    strict = os.getenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", "auto").strip().lower() == "tilelang"
    contract = resolve_recovery_contract(config, strict=strict)
    ops = load_gdn_recoverssm_backend(contract, fallback_to_triton=not strict)
    if contract is not None and ops.bind_commit is not None:
        logger.info_once(
            "GDN RecoverSSM using TileLang backend (family=%s, state_dtype=%s, hk/hv=%d/%d, order=%s)",
            contract.family.name,
            contract.state_dtype,
            contract.local_num_k_heads,
            contract.local_num_v_heads,
            contract.commit_order,
        )
    else:
        logger.info_once("GDN RecoverSSM using Triton backend")
    for layer in pending:
        layer._gdn_recoverssm_ops = ops
        layer._gdn_recoverssm_verify = ops.verify
        layer._gdn_recoverssm_bind_commit = ops.bind_commit
        if ops.needs_exp_a_log:
            from vllm_ascend.attention.gdn import _refresh_recurrent_gate_bias

            _refresh_recurrent_gate_bias(layer)
    return ops


def initialize_gdn_recoverssm_backend(layer: Any) -> None:
    initialize_gdn_recoverssm_layers((layer,), getattr(layer, "vllm_config", None))
