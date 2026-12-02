# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Resolve the optional TileLang implementation once during cache binding."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class GDNRecoverSSMOps:
    verify: Callable[..., torch.Tensor]
    bind_commit: Callable[..., Callable[..., None]] | None = None


def load_gdn_recoverssm_backend(name: str) -> GDNRecoverSSMOps:
    if name == "triton":
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

        return GDNRecoverSSMOps(gdn_recoverssm_verify)
    if name != "tilelang":
        raise ValueError(f"Unknown GDN RecoverSSM backend: {name}")
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        raise ValueError("TileLang GDN RecoverSSM requires Ascend A5")
    try:
        import tilelang.ascend.language  # noqa: F401 - validate optional dependency at initialization

        from vllm_ascend.ops.tilelang_recoverssm.verify import gdn_recoverssm_verify
    except ImportError as exc:
        raise ImportError("TileLang GDN RecoverSSM requires TileLang with Ascend support") from exc
    return GDNRecoverSSMOps(gdn_recoverssm_verify, bind_commit)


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


def bind_commit(ctx):
    # The context owns these tensors until its cache binding is discarded.
    # No global tensor cache, stream, event or CPU read of accepted counts.
    from vllm_ascend.ops.tilelang_recoverssm.commit import commit

    cache = ctx.layer_caches[0]
    pages, hv, v, k = cache.checkpoint.shape
    if (v, k) != (128, 128):
        raise ValueError("TileLang GDN expects K=V=128")
    capacity = ctx.commit_plan.capacity
    plan = ctx.commit_plan.commit_lens.as_strided((6 * capacity,), (1,))
    state_table = ctx._state_commit_cache_address_stride_table.view(-1)
    conv_table = ctx._conv_cache_address_stride_table.view(-1)
    state_layout = (
        str(cache.checkpoint.dtype).removeprefix("torch."),
        str(cache.conv.dtype).removeprefix("torch."),
        tuple(cache.checkpoint.stride()[1:]),
        tuple(cache.replay.stride()[1:]),
    )

    from functools import partial

    bound = partial(
        commit,
        plan=plan,
        state_table=state_table,
        conv_table=conv_table,
        capacity=capacity,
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
        accepted, indices, offsets, mapping=None, table=None, computed=None, block_size=None, commit_conv=True
    ):
        return bound(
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


def initialize_next_recoverssm(model, vllm_config) -> None:
    if not vllm_config.cache_config.use_replayssm:
        return
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    for layer in model.modules():
        if isinstance(layer, QwenGatedDeltaNetAttention):
            initialize_gdn_recoverssm_backend(layer)
