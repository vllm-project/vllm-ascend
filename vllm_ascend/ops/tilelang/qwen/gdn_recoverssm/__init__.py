# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified, model-agnostic TileLang GDN RecoverSSM operators for Qwen models on Ascend."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch

from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily

HEAD_DIM = 128
REPLAY_RECORD_DIM = 257

CommitOrder = Literal["forward", "backward"]
StateDtypeName = Literal["bfloat16", "float32"]


def validate_geometry(
    hk: int,
    hv: int,
    key_dim: int,
    value_dim: int,
    window: int,
    state_dtype: str,
) -> None:
    """Validate operator tensor geometry and dtype inputs."""
    if (key_dim, value_dim) != (HEAD_DIM, HEAD_DIM):
        raise ValueError("TileLang GDN requires K=V=128")
    if hk < 1 or hv < 1 or hv % hk or hv // hk > 16:
        raise ValueError("TileLang GDN requires integral GQA in [1, 16]")
    if state_dtype == "float32":
        if window != 4 or hv > 32:
            raise ValueError("FP32 TileLang GDN requires float32 state, window=4 and at most 32 value heads")
        return
    if state_dtype == "bfloat16":
        if window != 4 or (hk, hv) != (8, 24):
            raise ValueError("BF16 TileLang GDN requires bfloat16 state, window=4 and local HK/HV=8/24")
        return
    raise ValueError(f"Unsupported TileLang GDN state dtype: {state_dtype}")


@dataclass(frozen=True)
class GDNRecoverSSMContract:
    """Hardware-family and tensor contract passed from the framework."""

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
    """Validate operator contract and optional TileLang dependencies, binding compilation target."""
    if contract.family is not GDNRecoverSSMTileLangFamily.A3:
        raise ValueError(f"Unsupported TileLang GDN RecoverSSM family: {contract.family.name}")
    validate_geometry(
        contract.local_num_k_heads,
        contract.local_num_v_heads,
        contract.head_k_dim,
        contract.head_v_dim,
        contract.spec_query_len,
        contract.state_dtype,
    )
    try:
        from tilelang import language  # noqa: F401 - validate TileLang dialect at init
    except ImportError as exc:
        raise ImportError("TileLang GDN RecoverSSM requires tilelang.language") from exc

    from ._verify_bf16_model import prepare_verify_exp_a_log, prepare_verify_step_meta, verify_model
    from .commit import commit_fp32, wrap_bf16_commit
    from .compact import compact_conv, wrap_compact
    from .verify import verify_fp32

    platform = contract.family.name
    if contract.state_dtype == "bfloat16":
        return GDNRecoverSSMKernelSet(
            verify=partial(verify_model, platform=platform),
            wrap_commit=partial(wrap_bf16_commit, platform=platform),
            wrap_compact=partial(wrap_compact, platform=platform),
            supports_fused_norm=True,
            needs_exp_a_log=True,
            needs_step_meta=True,
            prepare_exp_a_log=prepare_verify_exp_a_log,
            prepare_step_meta=partial(prepare_verify_step_meta, platform=platform),
        )
    return GDNRecoverSSMKernelSet(
        verify=partial(verify_fp32, platform=platform),
        commit=partial(commit_fp32, platform=platform),
        compact=partial(compact_conv, platform=platform),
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
