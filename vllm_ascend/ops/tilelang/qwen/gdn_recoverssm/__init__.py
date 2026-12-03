# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified, model-agnostic TileLang GDN RecoverSSM operators for Ascend A3 and A5."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily

HEAD_DIM = 128
REPLAY_RECORD_DIM = 257

CommitOrder = Literal["forward", "backward"]
StateDtypeName = Literal["bfloat16", "float32"]


def _coerce_family(family: GDNRecoverSSMTileLangFamily | str) -> GDNRecoverSSMTileLangFamily:
    if isinstance(family, GDNRecoverSSMTileLangFamily):
        return family
    return {"a3": GDNRecoverSSMTileLangFamily.A3, "a5": GDNRecoverSSMTileLangFamily.A5}.get(
        family.lower(), GDNRecoverSSMTileLangFamily.NONE
    )


def validate_geometry(
    family: GDNRecoverSSMTileLangFamily | str,
    hk: int,
    hv: int,
    key_dim: int,
    value_dim: int,
    window: int,
    state_dtype: str,
) -> GDNRecoverSSMTileLangFamily:
    """Validate compile-time tensor capabilities; no model names or TP configuration."""
    resolved = _coerce_family(family)
    if resolved not in (GDNRecoverSSMTileLangFamily.A3, GDNRecoverSSMTileLangFamily.A5):
        raise ValueError("TileLang GDN requires Ascend A3 or A5")
    if (key_dim, value_dim) != (HEAD_DIM, HEAD_DIM):
        raise ValueError("TileLang GDN requires K=V=128")
    if hk < 1 or hv < 1 or hv % hk or hv // hk > 16:
        raise ValueError("TileLang GDN requires integral GQA in [1, 16]")
    if state_dtype not in ("float32", "bfloat16") or not 1 <= window <= 32:
        raise ValueError("Unsupported GDN state precision or replay window")
    if resolved is GDNRecoverSSMTileLangFamily.A3:
        if window != 4 or state_dtype != "bfloat16" or (hk, hv) != (8, 24):
            raise ValueError("A3 TileLang GDN requires window=4, BF16 state and local HK/HV=8/24")
    return resolved


@dataclass(frozen=True)
class GDNRecoverSSMContract:
    """Hardware-family and tensor contract used to select TileLang kernels."""

    family: GDNRecoverSSMTileLangFamily
    local_num_k_heads: int
    local_num_v_heads: int
    state_dtype: StateDtypeName
    spec_query_len: int = 4
    head_k_dim: int = HEAD_DIM
    head_v_dim: int = HEAD_DIM
    conv_dtype: StateDtypeName = "bfloat16"
    commit_order: CommitOrder = "forward"


@dataclass(frozen=True)
class GDNRecoverSSMKernelSet:
    """Resolved TileLang operator entry points and optional verify capabilities."""

    verify: Callable[..., torch.Tensor]
    bind_commit: Callable[..., Callable[..., None]] | None = None
    commit: Callable[..., None] | None = None
    compact: Callable[..., None] | None = None
    wrap_commit: Callable[..., Callable[..., None]] | None = None
    wrap_compact: Callable[..., Callable[..., None]] | None = None
    supports_fused_norm: bool = False
    needs_exp_a_log: bool = False
    needs_step_meta: bool = False
    prepare_exp_a_log: Callable[[torch.Tensor], torch.Tensor] | None = None
    prepare_step_meta: Callable[..., object] | None = None


def resolve_tilelang_ops(contract: GDNRecoverSSMContract) -> GDNRecoverSSMKernelSet:
    """Validate optional TileLang dependencies and return the matching kernel set."""
    family = validate_geometry(
        contract.family,
        contract.local_num_k_heads,
        contract.local_num_v_heads,
        contract.head_k_dim,
        contract.head_v_dim,
        contract.spec_query_len,
        contract.state_dtype,
    )
    if family is GDNRecoverSSMTileLangFamily.A5:
        try:
            import tilelang.ascend.language  # noqa: F401 - validate A5 dialect at init
        except ImportError as exc:
            raise ImportError("A5 TileLang GDN RecoverSSM requires tilelang.ascend.language") from exc
        from .a5.commit import bind_commit as a5_bind_commit
        from .a5.commit import commit as a5_commit
        from .a5.verify import gdn_recoverssm_verify as a5_verify

        return GDNRecoverSSMKernelSet(verify=a5_verify, bind_commit=a5_bind_commit, commit=a5_commit)

    try:
        from tilelang import language  # noqa: F401 - validate A3 dialect at init
    except ImportError as exc:
        raise ImportError("A3 TileLang GDN RecoverSSM requires tilelang.language") from exc

    from .a3 import (
        prepare_verify_exp_a_log,
        prepare_verify_step_meta,
        verify_bf16,
        wrap_bf16_commit,
        wrap_compact,
    )

    return GDNRecoverSSMKernelSet(
        verify=verify_bf16,
        wrap_commit=wrap_bf16_commit,
        wrap_compact=wrap_compact,
        supports_fused_norm=True,
        needs_exp_a_log=True,
        needs_step_meta=True,
        prepare_exp_a_log=prepare_verify_exp_a_log,
        prepare_step_meta=prepare_verify_step_meta,
    )


__all__ = [
    "HEAD_DIM",
    "REPLAY_RECORD_DIM",
    "CommitOrder",
    "GDNRecoverSSMContract",
    "GDNRecoverSSMKernelSet",
    "StateDtypeName",
    "resolve_tilelang_ops",
    "validate_geometry",
]
