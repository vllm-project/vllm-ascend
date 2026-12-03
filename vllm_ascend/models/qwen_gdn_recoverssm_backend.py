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


def bind_commit(ctx: Any, binder: Callable[..., Callable[..., None]]) -> Callable[..., None]:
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

            from vllm_ascend.ops.tilelang_recoverssm.commit import bind_commit as bind
            from vllm_ascend.ops.tilelang_recoverssm.verify import gdn_recoverssm_verify
        except ImportError as exc:
            raise ImportError("TileLang GDN RecoverSSM requires TileLang with Ascend support") from exc
        return GDNRecoverSSMOps(gdn_recoverssm_verify, partial(bind_commit, binder=bind))
    if device_type == AscendDeviceType.A3:
        try:
            from tilelang import language  # noqa: F401 - A3 uses this API, not tilelang.ascend.language

            from vllm_ascend.ops.tilelang_recoverssm_a3.backend import verify_step
            from vllm_ascend.ops.tilelang_recoverssm_a3.recovery import bind_commit as bind
        except ImportError as exc:
            raise ImportError("A3 TileLang GDN RecoverSSM requires TileLang with Ascend A3 support") from exc
        return GDNRecoverSSMOps(verify_step, partial(bind_commit, binder=bind))
    raise ValueError("TileLang GDN RecoverSSM requires Ascend A3 or A5")


def initialize_gdn_recoverssm_backend(layer: Any) -> None:
    if not layer.use_gdn_recoverssm:
        return
    from vllm_ascend.ascend_config import get_ascend_config

    config = get_ascend_config()

    name = config.gdn_recoverssm_backend
    ops = load_gdn_recoverssm_backend(name)
    layer._gdn_recoverssm_verify = ops.verify
    layer._gdn_recoverssm_bind_commit = ops.bind_commit
