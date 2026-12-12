# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor contracts and optional upstream TileLang dispatch for GDN RecoverSSM."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch

from vllm_ascend.ops.tilelang import HAS_TILELANG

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
    contract: GDNRecoverSSMContract
    verify: Callable[..., torch.Tensor]
    bind_commit: Callable[..., Callable[..., None]]
    register_warmup: Callable[..., None]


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
    if not HAS_TILELANG:
        raise ImportError("TileLang package is not installed")

    from ._jit import dtype_name
    from .commit import (
        GenericCommitJitKernel,
        GenericCommitKey,
        PlanJitKernel,
        PlanKey,
        StateCommitJitKernel,
        StateCommitKey,
        bind_commit,
        static_state_parts_per_task,
    )
    from .compact import CompactJitKernel, CompactKey
    from .verify import FusedVerifyJitKernel, FusedVerifyKey, SimtVerifyJitKernel, SimtVerifyKey, verify

    fused_kernel = FusedVerifyJitKernel()
    simt_kernel = SimtVerifyJitKernel()
    plan_kernel = PlanJitKernel()
    state_kernel = StateCommitJitKernel()
    compact_kernel = CompactJitKernel()
    generic_kernel = GenericCommitJitKernel()

    verify_kwargs: dict[str, Any] = {
        "fused_kernel": fused_kernel,
        "simt_kernel": simt_kernel,
    }
    commit_kwargs: dict[str, Any] = {
        "plan_jit": plan_kernel,
        "state_jit": state_kernel,
        "compact_jit": compact_kernel,
        "generic_jit": generic_kernel,
    }
    if contract.max_cube_blocks != DEFAULT_CUBE_BLOCKS:
        verify_kwargs["cube_block_cap"] = contract.max_cube_blocks
    if contract.max_vector_blocks != DEFAULT_VECTOR_BLOCKS:
        verify_kwargs["block_cap"] = contract.max_vector_blocks
        commit_kwargs["block_cap"] = contract.max_vector_blocks

    bound_verify: Callable[..., torch.Tensor] = partial(verify, **verify_kwargs)
    bound_commit: Callable[..., Callable[..., None]] = partial(bind_commit, **commit_kwargs)

    def register_warmup(
        *,
        a_log_dtype: torch.dtype,
        dt_bias_dtype: torch.dtype,
        checkpoint_stride: tuple[int, int, int, int],
        replay_stride: tuple[int, int, int, int],
        conv_dtype: torch.dtype,
        conv_channels: int,
        conv_history_len: int,
        conv_shared_dim_stride: int | None,
        num_layers: int,
        capacity: int,
        align: bool,
        block_table_widths: Sequence[int] = (),
        block_sizes: Sequence[int] = (),
        index_dtype: torch.dtype = torch.int32,
        scale: float | None = None,
        softplus_beta: float = 1.0,
        softplus_threshold: float = 20.0,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> None:
        hk = contract.local_num_k_heads
        hv = contract.local_num_v_heads
        window = contract.spec_query_len
        state_dt = contract.state_dtype
        al_dt = dtype_name(a_log_dtype)
        bias_dt = dtype_name(dt_bias_dtype)
        idx_dt = dtype_name(index_dtype)
        conv_dt = dtype_name(conv_dtype)
        scale_val = HEAD_DIM**-0.5 if scale is None else float(scale)
        block_cap = contract.max_vector_blocks
        cube_block_cap = contract.max_cube_blocks

        # Verify warmup: cover both strided packed-conv QKV views and contiguous QKV views.
        packed_row_stride = (2 * hk + hv) * HEAD_DIM
        qkv_layouts = (
            ((packed_row_stride, HEAD_DIM, 1), (packed_row_stride, HEAD_DIM, 1), (packed_row_stride, HEAD_DIM, 1)),
            ((hk * HEAD_DIM, HEAD_DIM, 1), (hk * HEAD_DIM, HEAD_DIM, 1), (hv * HEAD_DIM, HEAD_DIM, 1)),
        )
        use_fused = (
            window == 4
            and state_dt == "bfloat16"
            and hv // hk <= 4
            and checkpoint_stride[-2:] == (HEAD_DIM, 1)
            and checkpoint_stride[0] % HEAD_DIM == 0
            and checkpoint_stride[1] == HEAD_DIM * HEAD_DIM
        )
        if use_fused:
            fused_kernel.register_warmup(
                [
                    FusedVerifyKey(
                        al_dt,
                        bias_dt,
                        "int32",
                        idx_dt,
                        (1,),
                        (hv, 1),
                        (hv, 1),
                        (1,),
                        qs,
                        ks,
                        vs,
                        tuple(checkpoint_stride),
                        tuple(replay_stride),
                        (1,),
                        (1,),
                        (hv * HEAD_DIM, HEAD_DIM, 1),
                        hk,
                        hv,
                        window,
                        cube_block_cap,
                        bool(use_qk_l2norm_in_kernel),
                        scale_val,
                        float(softplus_beta),
                        float(softplus_threshold),
                    )
                    for qs, ks, vs in qkv_layouts
                ]
            )
        else:
            simt_dtypes = (
                al_dt,
                "bfloat16",
                "bfloat16",
                bias_dt,
                "bfloat16",
                "bfloat16",
                "bfloat16",
                state_dt,
                "float32",
                "int32",
                idx_dt,
                "bfloat16",
            )
            simt_kernel.register_warmup(
                [
                    SimtVerifyKey(
                        simt_dtypes,
                        (
                            (1,),
                            (hv, 1),
                            (hv, 1),
                            (1,),
                            qs,
                            ks,
                            vs,
                            tuple(checkpoint_stride),
                            tuple(replay_stride),
                            (1,),
                            (1,),
                            (hv * HEAD_DIM, HEAD_DIM, 1),
                        ),
                        hk,
                        hv,
                        window,
                        8,
                        block_cap,
                        bool(use_qk_l2norm_in_kernel),
                        scale_val,
                        float(softplus_beta),
                        float(softplus_threshold),
                    )
                    for qs, ks, vs in qkv_layouts
                ]
            )

        # Plan warmup across unique block sizes and mapping modes.
        # Table width and row stride are runtime T.int32 scalars so sliced
        # block_table views share one compiled Plan kernel without misses.
        grid_blocks = max(1, min((capacity + 31) // 32, block_cap))
        unique_block_sizes = list(dict.fromkeys(block_sizes)) if align else [1]
        tbl_dt = "int32" if align else idx_dt
        plan_kernel.register_warmup(
            [
                PlanKey(
                    ("int32", idx_dt, "int32", "int32" if mapped else idx_dt, tbl_dt, tbl_dt),
                    ((1,), (1,), (1,), (1,), (1,)),
                    1,
                    capacity,
                    window,
                    block_size,
                    mapped,
                    align,
                    grid_blocks,
                )
                for block_size in unique_block_sizes
                for mapped in (False, True)
            ]
        )

        # Commit / Compact warmup.
        ss_inner = (checkpoint_stride[1], checkpoint_stride[2], checkpoint_stride[3])
        rs_inner = (replay_stride[1], replay_stride[2], replay_stride[3])
        if window > 4 or state_dt != "bfloat16" or ss_inner[-2:] != (HEAD_DIM, 1) or rs_inner[-1] != 1:
            value_tile = 64 if window <= 4 else 32
            effective_cap = block_cap if window <= 4 else max(block_cap, 128)
            generic_kernel.register_warmup(
                [
                    GenericCommitKey(
                        num_layers,
                        hv,
                        window,
                        conv_channels,
                        conv_history_len,
                        capacity,
                        (1,),
                        idx_dt,
                        state_dt,
                        conv_dt,
                        ss_inner,
                        rs_inner,
                        align,
                        conv_flag,
                        effective_cap,
                        value_tile,
                    )
                    for conv_flag in (False, True)
                ]
            )
        else:
            compact_kernel.register_warmup(
                [
                    CompactKey(
                        num_layers,
                        hv,
                        window,
                        conv_channels,
                        conv_history_len,
                        capacity,
                        (1,),
                        idx_dt,
                        conv_dt,
                        align,
                        block_cap,
                        conv_shared_dim_stride,
                    )
                ]
            )
            parts_per_task = static_state_parts_per_task(num_layers, hv, 128, block_cap)
            state_kernel.register_warmup(
                [
                    StateCommitKey(
                        num_layers,
                        hv,
                        window,
                        capacity,
                        (1,),
                        idx_dt,
                        state_dt,
                        ss_inner,
                        rs_inner,
                        align,
                        block_cap,
                        128,
                        parts_per_task,
                    )
                ]
            )

    return GDNRecoverSSMKernelSet(
        contract=contract,
        verify=bound_verify,
        bind_commit=bound_commit,
        register_warmup=register_warmup,
    )
