# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor contracts and optional upstream TileLang dispatch for GDN RecoverSSM."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch

HEAD_DIM = 128
DEFAULT_CUBE_BLOCKS = 32
DEFAULT_VECTOR_BLOCKS = 64
StateDtypeName = Literal["bfloat16", "float32"]


def validate_geometry(
    hk: int,
    hv: int,
    key_dim: int,
    value_dim: int,
    window: int,
    state_dtype: str,
) -> None:
    if (key_dim, value_dim) != (HEAD_DIM, HEAD_DIM):
        raise ValueError("TileLang GDN requires K=V=128")
    if hk < 1 or hv < 1 or hv % hk or hv // hk > 16:
        raise ValueError("TileLang GDN requires integral GQA in [1, 16]")
    if state_dtype not in ("bfloat16", "float32") or not 1 <= window <= 32:
        raise ValueError("TileLang GDN requires BF16/FP32 state and window in [1, 32]")


@dataclass(frozen=True)
class GDNRecoverSSMContract:
    local_num_k_heads: int
    local_num_v_heads: int
    state_dtype: StateDtypeName
    spec_query_len: int = 4
    head_k_dim: int = HEAD_DIM
    head_v_dim: int = HEAD_DIM
    max_cube_blocks: int = DEFAULT_CUBE_BLOCKS
    max_vector_blocks: int = DEFAULT_VECTOR_BLOCKS


@dataclass(frozen=True)
class GDNRecoverSSMKernelSet:
    verify: Callable[..., torch.Tensor]
    bind_commit: Callable[..., Callable[..., None]]


def resolve_tilelang_ops(contract: GDNRecoverSSMContract) -> GDNRecoverSSMKernelSet:
    validate_geometry(
        contract.local_num_k_heads,
        contract.local_num_v_heads,
        contract.head_k_dim,
        contract.head_v_dim,
        contract.spec_query_len,
        contract.state_dtype,
    )
    if contract.max_cube_blocks < 1 or contract.max_vector_blocks < 1:
        raise ValueError("TileLang GDN requires positive AIC/AIV block caps")
    from tilelang.ascend import language  # noqa: F401 - optional upstream Ascend runtime

    from .commit import bind_commit
    from .verify import verify

    verify_kwargs: dict[str, Any] = {}
    commit_kwargs: dict[str, Any] = {}
    if contract.max_cube_blocks != DEFAULT_CUBE_BLOCKS:
        verify_kwargs["cube_block_cap"] = contract.max_cube_blocks
    if contract.max_vector_blocks != DEFAULT_VECTOR_BLOCKS:
        verify_kwargs["block_cap"] = contract.max_vector_blocks
        commit_kwargs["block_cap"] = contract.max_vector_blocks

    bound_verify: Callable[..., Any] = verify
    if verify_kwargs:
        bound_verify = partial(verify, **verify_kwargs)
    bound_commit: Callable[..., Callable[..., None]] = bind_commit
    if commit_kwargs:
        bound_commit = partial(bind_commit, **commit_kwargs)
    return GDNRecoverSSMKernelSet(verify=bound_verify, bind_commit=bound_commit)
